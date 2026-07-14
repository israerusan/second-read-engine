"""The static fallback: :class:`PotionEmbedder`, ``_read_safetensors``, and ``load_embedder``.

None of this had a single test, and it was worse than untested — it was **unreachable**.
CI ran ``fetch_model.py <target>`` and never ``--potion``, so ``assets/potion.safetensors``
never existed, so ``sidecar.spec``'s optional-bundle loop never fired, so ``PotionEmbedder``
could not load in any artifact that has ever shipped. The escape hatch for "onnxruntime
will not start on this machine" (a no-AVX CPU, an old VM) had never once been able to open.

And when ORT genuinely failed, ``load_embedder`` fell through to a ``MODEL_ERROR`` reading
"This is a packaging bug — the engine never downloads weights at runtime." The weights were
right there. ORT had failed. The message sent whoever read it after the wrong bug.

These tests build their own weights and their own tokenizer, so they need no assets and no
network — which is also the point: the fallback must be exercisable, not merely shipped.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from sidecar import assets, embedder as embedder_module
from sidecar.embedder import POTION_NAME, PotionEmbedder, _read_safetensors, load_embedder
from sidecar.jsonrpc import MODEL_ERROR, RpcError

VOCAB = {"[UNK]": 0, "alpha": 1, "beta": 2, "gamma": 3, "delta": 4}
DIM = 6


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """The real format: 8-byte LE header length, a JSON header, then packed tensor bytes."""
    header: dict[str, dict] = {}
    blob = b""
    for name, tensor in tensors.items():
        raw = np.ascontiguousarray(tensor).tobytes()
        header[name] = {
            "dtype": {"float32": "F32", "float16": "F16", "int64": "I64"}[str(tensor.dtype)],
            "shape": list(tensor.shape),
            "data_offsets": [len(blob), len(blob) + len(raw)],
        }
        blob += raw
    encoded = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + blob)


def write_tokenizer(path: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(models.WordLevel(VOCAB, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path))


@pytest.fixture()
def table() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.standard_normal((len(VOCAB), DIM)).astype(np.float32)


@pytest.fixture()
def potion(tmp_path, table) -> PotionEmbedder:
    weights = tmp_path / "potion.safetensors"
    tokenizer = tmp_path / "potion-tokenizer.json"
    write_safetensors(weights, {"embeddings.weight": table})
    write_tokenizer(tokenizer)
    return PotionEmbedder(weights, tokenizer)


# ------------------------------------------------------------------ safetensors


def test_read_safetensors_round_trips_a_real_header(tmp_path, table):
    path = tmp_path / "w.safetensors"
    write_safetensors(path, {"__ignored__": np.arange(3, dtype=np.int64), "embeddings.weight": table})

    tensors = _read_safetensors(path)

    assert set(tensors) == {"__ignored__", "embeddings.weight"}
    assert np.array_equal(tensors["embeddings.weight"], table)
    assert tensors["embeddings.weight"].dtype == np.float32


# ------------------------------------------------------------------- the model


def test_the_potion_embedder_is_a_mean_of_token_vectors(potion, table):
    """It is a lookup and a mean. If that is not what it computes, it is not this model."""
    assert potion.engine == "potion"
    assert potion.model == POTION_NAME
    assert potion.dim == DIM

    vectors = potion.encode(["alpha beta"])

    expected = table[[VOCAB["alpha"], VOCAB["beta"]]].mean(axis=0)
    expected = expected / np.linalg.norm(expected)
    assert vectors.shape == (1, DIM)
    assert np.allclose(vectors[0], expected, atol=1e-6)


def test_potion_vectors_are_unit_length_and_deterministic(potion):
    vectors = potion.encode(["alpha", "beta gamma delta", "alpha alpha beta"])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(vectors, potion.encode(["alpha", "beta gamma delta", "alpha alpha beta"]))


def test_potion_survives_empty_and_out_of_vocabulary_text(potion):
    """A NaN written into the index makes every future query return NaN scores."""
    vectors = potion.encode(["", "   ", "zzzz-not-a-token"])
    assert np.isfinite(vectors).all()
    assert vectors.shape == (3, DIM)


def test_potion_of_nothing_is_an_empty_matrix(potion):
    assert potion.encode([]).shape == (0, DIM)


# ------------------------------------------------------------- load_embedder


class OrtRefusesToStart(RuntimeError):
    """What a no-AVX CPU actually produces: onnxruntime#25193."""


def _bundle(root: Path, *, potion: bool) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / assets.MODEL_ONNX).write_bytes(b"not really an onnx graph")
    (root / assets.TOKENIZER_JSON).write_bytes(b"{}")
    if potion:
        rng = np.random.default_rng(3)
        write_safetensors(
            root / assets.POTION_WEIGHTS,
            {"embeddings.weight": rng.standard_normal((len(VOCAB), DIM)).astype(np.float32)},
        )
        write_tokenizer(root / assets.POTION_TOKENIZER)


@pytest.fixture()
def ort_refuses(monkeypatch):
    def boom(*_args, **_kwargs):
        raise OrtRefusesToStart(
            "DLL load failed while importing onnxruntime_pybind11_state: "
            "The specified module could not be found."
        )

    monkeypatch.setattr(embedder_module, "OnnxEmbedder", boom)


def test_load_embedder_falls_back_to_potion_when_ort_will_not_start(tmp_path, monkeypatch, ort_refuses):
    """The whole reason the fallback exists. It has never been able to run in a release."""
    root = tmp_path / "assets"
    _bundle(root, potion=True)
    monkeypatch.setattr(embedder_module.assets, "asset_dir", lambda: root)

    model = load_embedder()

    assert model.engine == "potion", "ORT refused; the static fallback must take over"
    assert model.dim == DIM
    assert np.allclose(np.linalg.norm(model.encode(["alpha beta"]), axis=1), 1.0, atol=1e-5)


def test_a_failed_ort_init_is_not_reported_as_a_packaging_bug(tmp_path, monkeypatch, ort_refuses):
    """The message a user and the next engineer will read must not be a lie.

    The weights are bundled. ORT failed. Saying "packaging bug — the engine never downloads
    weights at runtime" sends whoever reads it hunting for a missing file that is sitting
    right there, while the real cause is one buried stderr line.
    """
    root = tmp_path / "assets"
    _bundle(root, potion=False)
    monkeypatch.setattr(embedder_module.assets, "asset_dir", lambda: root)

    with pytest.raises(RpcError) as caught:
        load_embedder()

    message = caught.value.message
    assert caught.value.code == MODEL_ERROR
    assert "packaging bug" not in message.lower(), f"the weights ARE bundled: {message}"
    assert "DLL load failed while importing onnxruntime_pybind11_state" in message, message
    assert "OrtRefusesToStart" in message, "the real exception must reach the top-line message"


def test_genuinely_missing_weights_still_say_packaging_bug(tmp_path, monkeypatch):
    """The other branch, which the old message was right about — keep it right."""
    root = tmp_path / "assets"
    root.mkdir()
    monkeypatch.setattr(embedder_module.assets, "asset_dir", lambda: root)

    with pytest.raises(RpcError) as caught:
        load_embedder()

    assert caught.value.code == MODEL_ERROR
    assert "packaging bug" in caught.value.message
