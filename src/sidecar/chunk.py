"""The markdown chunker — a byte-for-byte port of ``shared/engine/chunk.mjs``.

DESIGN 6.4 says the *plugins* chunk and the sidecar is a dumb embed-and-store,
so at runtime the sidecar never calls this. It exists for three reasons, all of
which are worth more than the ~250 lines:

  1. It is the executable statement of the cross-language contract. The plugins
     and the sidecar share ONE index keyed by ``fnv1a64(normalize(text))``. If the
     TS chunker and this one ever diverge, nothing errors — the index just
     silently rots, with the same prose stored twice under two different ids.
     ``tests/test_chunk_parity.py`` runs the REAL ``chunk.mjs`` under node and
     asserts identical ids, so drift is caught in CI rather than in a user's vault.
  2. It lets the engine be exercised end to end (chunk -> upsert -> query) with no
     Obsidian renderer in the loop.
  3. It is the fallback if a non-Obsidian client ever needs to index text.

PORTING NOTES — the places where Python's regex engine is NOT JavaScript's, and
where a naive translation would have silently produced different chunk ids:

  * ``$`` in Python matches before a trailing newline; JS ``$`` (no ``/m``) does not.
    Every ``$`` from the JS source is ``\\Z`` here.
  * ``^`` in Python's ``re.M`` only knows ``\\n``; JS also treats ``\\r``, ``\\u2028``
    and ``\\u2029`` as line terminators. The one multiline search is written as an
    explicit lookbehind over all four.
  * JS ``.`` excludes ``\\n \\r \\u2028 \\u2029``; Python's excludes only ``\\n``.
  * JS ``\\s`` and ``String.trim()`` cover a specific set (Zs + tab/VT/FF + the four
    line terminators + U+FEFF) that is NOT Python's ``\\s``, which also matches
    U+001C-U+001F and U+0085. ``SPACE`` and ``js_trim`` below are the JS set.
  * JS ``/[^\\p{L}\\p{N}\\s]+/u`` has no Python ``re`` equivalent, so
    ``normalize_chunk_text`` walks code points against ``unicodedata.category``.
    (The ``regex`` package would express it, but a third-party regex engine is not
    worth a PyInstaller hidden-import risk for one substitution.)
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Iterable, NamedTuple

from .hash import fnv1a64

DEFAULT_TARGET_CHARS = 900
DEFAULT_MAX_CHARS = 1400
DEFAULT_MIN_CHARS = 120
DEFAULT_OVERLAP_CHARS = 150

#: A fenced block longer than this is not worth embedding; it becomes the literal ``[code]``.
CODE_INLINE_MAX_CHARS = 400

#: The two index namespaces the sidecar knows (DESIGN 6.2).
NS_NOTES = "notes"
NS_QUESTIONS = "questions"
CHUNK_NAMESPACES = (NS_NOTES, NS_QUESTIONS)

# ---------------------------------------------------------------- JS whitespace

#: Exactly ECMA-262 WhiteSpace + LineTerminator.
_JS_SPACE_SET = frozenset(
    "\t\n\x0b\x0c\r       　﻿"
) | frozenset(chr(cp) for cp in range(0x2000, 0x200B))

#: The same set, as the body of a character class.
_WS = "\\t\\n\\x0b\\f\\r \\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000\\ufeff"
SPACE = "[" + _WS + "]"
NONSPACE = "[^" + _WS + "]"

#: ECMA-262 LineTerminator — what JS's ``.`` excludes and what its ``/m`` ``^`` follows.
_EOL = "\\n\\r\\u2028\\u2029"


def js_trim(text: str) -> str:
    """``String.prototype.trim()`` — the JS whitespace set, not Python's."""
    start = 0
    end = len(text)
    while start < end and text[start] in _JS_SPACE_SET:
        start += 1
    while end > start and text[end - 1] in _JS_SPACE_SET:
        end -= 1
    return text[start:end]


# ------------------------------------------------------------------- the regexes

_BOM = re.compile("\\A﻿")
_FRONTMATTER = re.compile(r"\A---[ \t]*\r?\n[\s\S]*?\r?\n---[ \t]*(?:\r?\n|\Z)")
_FENCE = re.compile(
    r"\A([ \t]{0,3})(`{3,}|~{3,})([^\n]*)\r?\n([\s\S]*?)"
    r"(?:\r?\n\1?\2`*~*[ \t]*(?=\r?\n|\Z)|\Z)"
)
# JS: /^[ \t]{0,3}(`{3,}|~{3,})/m — an ECMA-262 multiline ``^``, spelled out.
_FENCE_SEARCH = re.compile("(?:\\A|(?<=[" + _EOL + "]))[ \\t]{0,3}(?:`{3,}|~{3,})")
_FENCE_MARKER = re.compile(r"\A[ \t]{0,3}(`{3,}|~{3,})")
_MATH_BLOCK = re.compile(r"\$\$[\s\S]*?\$\$")
_ATX_HEADING = re.compile("\\A[ \\t]{0,3}(#{1,6})[ \\t]+([^" + _EOL + "]*)\\Z")
_TRAILING_HASHES = re.compile(r"[ \t]+#+[ \t]*\Z")
_PARAGRAPH_BREAK = re.compile(r"\n{2,}")
_SENTENCE_END = re.compile("[.!?…][)\"'\\]»]?(?=" + SPACE + "|\\Z)")
_LAST_WORD_BREAK = re.compile(SPACE + "(?=" + NONSPACE + "*\\Z)")
_ANY_SPACE = re.compile(SPACE)
_SPACE_RUN = re.compile(SPACE + "+")


class Chunk(NamedTuple):
    """One embeddable unit of a note. ``key`` is the id the shared index is keyed by."""

    key: str
    ord: int
    text: str
    heading: str

    def as_dict(self) -> dict[str, Any]:
        return {"key": self.key, "ord": self.ord, "text": self.text, "heading": self.heading}


# ------------------------------------------------------------------- normalize

def _is_letter_or_number(ch: str) -> bool:
    return unicodedata.category(ch)[0] in ("L", "N")


def normalize_chunk_text(value: object) -> str:
    """The text a chunk key is computed over.

    Lowercased; every run of characters that is neither a letter, a number, nor
    whitespace collapses to one space; whitespace runs collapse; trimmed. Two
    chunks that differ only in trailing punctuation, heading markers or line
    wrapping are the SAME chunk and must not be embedded twice.
    """
    text = "" if value is None else str(value)
    out: list[str] = []
    in_punct_run = False
    for ch in text.lower():
        if ch in _JS_SPACE_SET or _is_letter_or_number(ch):
            out.append(ch)
            in_punct_run = False
        elif not in_punct_run:
            out.append(" ")
            in_punct_run = True
    return js_trim(_SPACE_RUN.sub(" ", "".join(out)))


def chunk_key(text: object) -> str:
    """The 16-hex-char id of a chunk's text."""
    return fnv1a64(normalize_chunk_text(text))


# --------------------------------------------------------------------- options

class _Options(NamedTuple):
    target_chars: int
    max_chars: int
    min_chars: int
    overlap_chars: int
    unit_limit: int


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _positive(value: Any, fallback: int) -> int:
    return math.floor(value) if _finite(value) and value > 0 else fallback


def _integer(value: Any, fallback: int) -> int:
    return math.floor(value) if _finite(value) else fallback


def _normalize_options(opts: dict[str, Any] | None) -> _Options:
    o = opts or {}
    target = _positive(o.get("targetChars"), DEFAULT_TARGET_CHARS)
    overlap = max(0, _integer(o.get("overlapChars"), DEFAULT_OVERLAP_CHARS))
    max_chars = max(target, _positive(o.get("maxChars"), DEFAULT_MAX_CHARS))
    min_chars = max(0, _integer(o.get("minChars"), DEFAULT_MIN_CHARS))
    # A unit plus its overlap prefix plus the "\n\n" joiner must still fit under
    # maxChars, so that no emitted chunk can ever exceed the hard cap.
    unit_limit = max(1, max_chars - overlap - 2)
    return _Options(target, max_chars, min_chars, overlap, unit_limit)


# ------------------------------------------------------------ steps 1-2: prepare

def _prepare(markdown: object) -> str:
    """Strip frontmatter, fold long code fences to ``[code]``, drop math blocks."""
    text = "" if markdown is None else str(markdown)
    # A BOM would otherwise sit in front of the `---` and defeat the frontmatter strip.
    text = _BOM.sub("", text).replace("\r\n", "\n")
    text = _FRONTMATTER.sub("", text, count=1)

    # Walk the fences rather than regex-replacing globally: a fence's body may
    # itself contain `#` lines that must NOT be read as headings.
    out: list[str] = []
    rest = text
    while True:
        found = _FENCE_SEARCH.search(rest)
        if found is None:
            break
        at = found.start()
        match = _FENCE.match(rest[at:])
        if match is None:
            break
        out.append(rest[:at])
        body = match.group(4) or ""
        out.append("[code]" if len(body) > CODE_INLINE_MAX_CHARS else match.group(0))
        rest = rest[at + len(match.group(0)):]
    out.append(rest)

    return _MATH_BLOCK.sub(" ", "".join(out))


# ---------------------------------------------------------------- step 3: sections

class _Section(NamedTuple):
    heading: str
    text: str


def _split_sections(text: str) -> list[_Section]:
    sections: list[_Section] = []
    trail: list[str] = []
    heading = ""
    body: list[str] = []

    def flush() -> None:
        nonlocal body
        joined = js_trim("\n".join(body))
        if joined:
            sections.append(_Section(heading, joined))
        body = []

    # Short fenced blocks survive step 2 verbatim, so a `# comment` inside one
    # would otherwise open a section. Track the fence and never read a heading
    # inside it.
    fence: str | None = None

    for line in text.split("\n"):
        marker = _FENCE_MARKER.match(line)
        if fence is not None:
            if marker and marker.group(1)[0] == fence[0] and len(marker.group(1)) >= len(fence):
                fence = None
            body.append(line)
            continue
        if marker:
            fence = marker.group(1)
            body.append(line)
            continue

        m = _ATX_HEADING.match(line)
        if not m:
            body.append(line)
            continue

        flush()
        level = len(m.group(1))
        title = js_trim(_TRAILING_HASHES.sub("", m.group(2), count=1))
        # JS `trail.length = level - 1` truncates, or extends with holes that the
        # next loop fills with "". These three lines are that, exactly.
        del trail[level - 1:]
        while len(trail) < level - 1:
            trail.append("")
        trail.append(title)
        heading = " > ".join(t for t in trail if t != "")

    flush()
    return sections


# ---------------------------------------------------------------- step 4: packing

def _sentence_cut(text: str, limit: int) -> int:
    """The nearest sentence boundary at or before ``limit``; then a word break; then a hard cut."""
    window = text[:limit]
    cut = -1
    for m in _SENTENCE_END.finditer(window):
        cut = m.start() + len(m.group(0))
    if cut > 0:
        return cut
    space = _LAST_WORD_BREAK.search(window)
    if space is not None and space.start() > 0:
        return space.start()
    return limit


def _split_long_unit(text: str, limit: int) -> list[str]:
    """Split one over-long paragraph into sentence-bounded units, each <= ``limit``."""
    out: list[str] = []
    rest = text
    while len(rest) > limit:
        cut = max(1, _sentence_cut(rest, limit))
        head = js_trim(rest[:cut])
        if head:
            out.append(head)
        rest = js_trim(rest[cut:])
    if rest:
        out.append(rest)
    return out


def _overlap_prefix(text: str, overlap_chars: int) -> str:
    """The last <= ``overlap_chars`` of ``text``, snapped forward to a word boundary."""
    if overlap_chars <= 0 or not text:
        return ""
    tail = text[-overlap_chars:]
    space = _ANY_SPACE.search(tail)
    snapped = tail if space is None else tail[space.start() + 1:]
    return js_trim(snapped)


def _pack_section(section_text: str, opts: _Options) -> list[str]:
    units: list[str] = []
    for para in _PARAGRAPH_BREAK.split(section_text):
        trimmed = js_trim(para)
        if not trimmed:
            continue
        if len(trimmed) > opts.unit_limit:
            units.extend(_split_long_unit(trimmed, opts.unit_limit))
        else:
            units.append(trimmed)

    chunks: list[str] = []
    cur = ""

    def begin(unit: str) -> str:
        carry = _overlap_prefix(chunks[-1], opts.overlap_chars) if chunks else ""
        return carry + "\n\n" + unit if carry else unit

    for unit in units:
        if not cur:
            cur = begin(unit)
            continue
        merged = cur + "\n\n" + unit
        # Merge past the target only to rescue a chunk that would otherwise be
        # dropped for being under minChars — and never past the hard cap.
        rescue = len(cur) < opts.min_chars and len(merged) <= opts.max_chars
        if len(merged) <= opts.target_chars or rescue:
            cur = merged
            continue
        chunks.append(cur)
        cur = begin(unit)

    if cur:
        chunks.append(cur)
    return chunks


# ----------------------------------------------------------------------- public

def chunk_note(markdown: object, options: dict[str, Any] | None = None) -> list[Chunk]:
    """Chunk a markdown note.

    Deterministic: the same string always yields the same chunks with the same
    keys, on every platform, in every locale, forever.
    """
    opts = _normalize_options(options)
    prepared = _prepare(markdown)

    raw: list[tuple[str, str]] = []  # (text, heading)
    for section in _split_sections(prepared):
        for text in _pack_section(section.text, opts):
            trimmed = js_trim(text)
            if trimmed:
                raw.append((trimmed, section.heading))

    if not raw:
        return []

    # Step 5. The note's ONLY chunk survives however short it is — otherwise a
    # 40-word note would be invisible to every semantic feature in the suite.
    kept: Iterable[tuple[str, str]] = raw if len(raw) == 1 else [
        c for c in raw if len(c[0]) >= opts.min_chars
    ]
    kept = list(kept)
    if not kept:
        # Every section was short. Rather than index nothing (which the letter of
        # the rule would do), keep the single longest — deterministic, and still
        # one chunk per note.
        best = raw[0]
        for c in raw:
            if len(c[0]) > len(best[0]):
                best = c
        kept = [best]

    return [
        Chunk(key=chunk_key(text), ord=i, text=text, heading=heading)
        for i, (text, heading) in enumerate(kept)
    ]
