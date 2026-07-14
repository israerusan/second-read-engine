"""Shared fixtures.

The important one is :class:`FakeEmbedder`. Most of what needs testing here — the
RPC framing, the cancel path, upsert/delete/rename bookkeeping, compaction, top-k
ranking — has nothing to do with the model, and loading a 23 MB ONNX session for each
of those tests would make the suite slow enough that nobody runs it. So the index and
the server take their embedder by injection, and only ``test_embed.py`` loads the real
one.

FakeEmbedder is still a *real* embedder in the ways that matter: deterministic, unit
length, and it puts semantically-identical strings at the same point. That is exactly
the contract :mod:`sidecar.index` relies on.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

FIXTURES = REPO / "tests" / "fixtures"


class FakeEmbedder:
    """Deterministic, L2-normalized, model-free. Hash the text, seed a PRNG, normalize."""

    engine = "fake"
    model = "fake-test-model"
    dim = 8

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def encode(self, texts):  # noqa: ANN001, ANN201
        self.calls.append(list(texts))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")
            rng = np.random.default_rng(seed)
            vector = rng.standard_normal(self.dim).astype(np.float32)
            out[i] = vector / max(float(np.linalg.norm(vector)), 1e-12)
        return out


@pytest.fixture()
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture()
def documents() -> list[str]:
    """The parity corpus: frontmatter, fences, math, CJK/Greek/Turkish, CRLF+BOM, overlap."""
    return json.loads((FIXTURES / "documents.json").read_text(encoding="utf-8"))


@pytest.fixture()
def golden_chunks() -> list[list[dict]]:
    """What the REAL TypeScript chunker produced for ``documents``."""
    return json.loads((FIXTURES / "chunks.golden.json").read_text(encoding="utf-8"))


def has_model() -> bool:
    from sidecar import assets

    root = assets.asset_dir()
    return (root / assets.MODEL_ONNX).is_file() and (root / assets.TOKENIZER_JSON).is_file()


requires_model = pytest.mark.skipif(
    not has_model(),
    reason="assets/model.onnx is absent — run: python tools/fetch_model.py <target>",
)
