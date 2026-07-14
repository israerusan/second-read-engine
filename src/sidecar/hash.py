"""FNV-1a, 64-bit — the chunk-id function.

A byte-for-byte port of ``shared/hash.mjs`` in ``obsidian-plugin-core``. The
plugins compute chunk ids in TypeScript and send them to us; we look them up in
SQLite to decide "have I already embedded this chunk?". If the two
implementations ever disagreed by a single bit, the sidecar would re-embed prose
it already holds, or (worse) hand back a hit keyed to a chunk the plugin does not
believe exists. So this is not a utility — it is half of a cross-language
contract, and ``tests/test_chunk_parity.py`` proves it against the real JS.

It is NOT a security primitive. It is a content fingerprint; its only
requirements are determinism, speed, and a collision rate that rounds to zero at
vault scale (~2.7e-10 at 1e5 chunks).
"""

from __future__ import annotations

OFFSET_BASIS = 0xCBF29CE484222325
PRIME = 0x100000001B3
MASK = 0xFFFFFFFFFFFFFFFF


def _utf8(text: str) -> bytes:
    """UTF-8 bytes, the way ``TextEncoder`` produces them.

    ``TextEncoder`` replaces a lone surrogate with U+FFFD; Python's ``encode``
    raises. A lone surrogate cannot survive a round trip through JSON, so this
    can only be reached by a direct call — but if it is, we must not differ from
    JS and we must not crash the process over one bad character.
    """
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError:
        cleaned = "".join(
            "�" if 0xD800 <= ord(ch) <= 0xDFFF else ch for ch in text
        )
        return cleaned.encode("utf-8")


def fnv1a64(value: object) -> str:
    """The 64-bit FNV-1a hash of a string's UTF-8 bytes, as 16 lowercase hex chars.

    Stable across platforms forever. Changing it invalidates every stored chunk
    id on earth and forces a full re-embed of every vault.
    """
    text = "" if value is None else str(value)
    hash_ = OFFSET_BASIS
    for byte in _utf8(text):
        hash_ ^= byte
        hash_ = (hash_ * PRIME) & MASK
    return format(hash_, "016x")
