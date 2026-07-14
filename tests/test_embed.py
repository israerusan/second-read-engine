"""The real model. Determinism, normalization, and that similarity means something.

These are the only tests that load the 22 MB ONNX session, and they are skipped if
``assets/`` has not been populated (``python tools/fetch_model.py <target>``). CI always
fetches, so CI always runs them.

The determinism assertions are not ceremony. The index stores a vector once and
compares it against vectors produced weeks later; if ``encode`` were sensitive to batch
composition — which is exactly what happens if you mean-pool over padding instead of
over the attention mask — then a chunk's stored vector would depend on which other
chunks happened to be in its batch, and search quality would degrade in a way that is
almost impossible to diagnose from a bug report.
"""

from __future__ import annotations

import numpy as np
import pytest

from sidecar.embedder import MINILM_NAME, load_embedder

from .conftest import requires_model

pytestmark = requires_model


@pytest.fixture(scope="module")
def model():
    return load_embedder()


def test_it_is_the_model_the_client_expects(model):
    assert model.engine == "onnx"
    assert model.model == MINILM_NAME
    assert model.dim == 384


def test_embeddings_are_deterministic_across_calls(model):
    first = model.encode(["the storage layer must survive an unclean shutdown"])
    second = model.encode(["the storage layer must survive an unclean shutdown"])
    assert np.array_equal(first, second), "the same text must always produce the same bytes"


def test_a_vector_does_not_depend_on_its_batch(model):
    """The regression guard for the padding bug. Read embedder.encode's docstring first.

    A padded batch does not merely blur a short text's vector — under *dynamic* int8
    quantization it moves it, because the activation scale is derived from the whole
    tensor including the padding. Before this was fixed, the same string embedded alone
    versus alongside a long neighbour came out at cosine 0.980. Nothing errored; the
    index just silently stored a different point for the same prose depending on what
    was indexed next to it.

    This asserts bit-equality, not closeness, because the fix (one text per inference
    call) makes it exactly true — and "close enough" is precisely the assertion that
    let the bug through.
    """
    alone = model.encode(["short"])[0]
    with_a_long_neighbour = model.encode(
        ["short", "a considerably longer sentence that will pad the batch out to many more tokens"]
    )[0]
    assert np.array_equal(alone, with_a_long_neighbour)

    # And the position in the batch is irrelevant too.
    last = model.encode(["a completely unrelated first element", "short"])[1]
    assert np.array_equal(alone, last)


def test_vectors_are_unit_length(model):
    vectors = model.encode(["one", "two words", "a slightly longer third example sentence"])
    assert vectors.shape == (3, 384)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)


def test_cosine_similarity_tracks_meaning(model):
    """The thresholds in DESIGN 6.5 are only meaningful if the geometry is."""
    vectors = model.encode(
        [
            "we dropped the CRDT plan because merging was unbounded",
            "the CRDT approach was abandoned — the merge cost grew without limit",
            "sourdough needs a stiff starter and a long cold proof",
        ]
    )
    related = float(vectors[0] @ vectors[1])
    unrelated = float(vectors[0] @ vectors[2])

    assert related > 0.6, f"paraphrases should be clearly related, got {related:.3f}"
    assert unrelated < 0.3, f"unrelated notes should be clearly unrelated, got {unrelated:.3f}"
    assert related > unrelated + 0.3


def test_empty_and_whitespace_text_do_not_produce_nan(model):
    """A NaN written into the index would make every future query return NaN scores."""
    vectors = model.encode(["", "   ", "real text"])
    assert np.isfinite(vectors).all()


def test_a_long_text_is_truncated_not_rejected(model):
    vectors = model.encode(["word " * 5000])
    assert vectors.shape == (1, 384)
    assert np.isfinite(vectors).all()
