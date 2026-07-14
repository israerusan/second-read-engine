"""The chunk-id contract: Python must agree with the real TypeScript chunker.

This is the most important test in the repo. The plugins chunk; the sidecar embeds
and stores; the two sides meet at a 16-hex-char FNV-1a id computed over normalized
chunk text. If the Python port and ``chunk.mjs`` ever disagreed, *nothing would error*.
The index would just quietly rot: the same prose stored twice under two ids, upserts
re-embedding text the index already holds, and queries returning hits keyed to chunks
the plugin does not believe exist.

So there are two layers here on purpose:

  * ``test_matches_golden_fixture`` — fast, offline, no node. Guards the Python side.
  * ``test_matches_live_typescript_chunker`` — actually runs ``parity/chunk.mjs`` under
    node. This is the one that matters. A golden fixture alone would keep passing
    forever after the TS chunker changed, which is precisely the drift we are afraid of,
    since it is the plugins that chunk in production.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from sidecar.chunk import chunk_key, chunk_note, normalize_chunk_text
from sidecar.hash import fnv1a64

from .conftest import REPO


def test_matches_golden_fixture(documents, golden_chunks):
    assert len(documents) == len(golden_chunks)
    for i, markdown in enumerate(documents):
        produced = [c.as_dict() for c in chunk_note(markdown)]
        assert produced == golden_chunks[i], f"document {i} chunks differently in Python"


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not on PATH")
def test_matches_live_typescript_chunker(documents):
    """Run the actual chunk.mjs and diff. Bytes in, bytes out — no fixture in between."""
    result = subprocess.run(
        ["node", str(REPO / "parity" / "dump-chunks.mjs")],
        input=json.dumps(documents, ensure_ascii=False).encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    from_js = json.loads(result.stdout.decode("utf-8"))

    assert len(from_js) == len(documents)
    for i, markdown in enumerate(documents):
        from_py = [c.as_dict() for c in chunk_note(markdown)]
        assert from_py == from_js[i], f"document {i}: the Python chunker has drifted from chunk.mjs"

    # A corpus that produced nothing would pass the loop above vacuously.
    assert sum(len(doc) for doc in from_js) >= 15


def test_fnv1a64_known_vectors():
    # The canonical FNV-1a-64 test vectors. If these move, every stored chunk id on
    # earth is invalidated.
    assert fnv1a64("") == "cbf29ce484222325"
    assert fnv1a64("a") == "af63dc4c8601ec8c"
    assert fnv1a64("foobar") == "85944171f73967e8"


def test_normalize_collapses_punctuation_and_case():
    assert normalize_chunk_text("Hello,   WORLD!!!") == "hello world"
    assert normalize_chunk_text("  a---b;;;c  ") == "a b c"
    # Whitespace-only and punctuation-only normalize to nothing, and must not blow up.
    assert normalize_chunk_text("!!!") == ""
    assert normalize_chunk_text(None) == ""


def test_key_is_stable_under_cosmetic_edits():
    """The whole point of the content hash: re-wrapping a paragraph must not re-embed it."""
    wrapped = "The storage layer must survive\nan unclean shutdown."
    flowed = "The storage layer must survive an unclean shutdown!"
    assert chunk_key(wrapped) == chunk_key(flowed)
    assert chunk_key("something else") != chunk_key(wrapped)


def test_key_is_16_hex_chars(documents):
    for markdown in documents:
        for chunk in chunk_note(markdown):
            assert len(chunk.key) == 16
            assert all(ch in "0123456789abcdef" for ch in chunk.key)
