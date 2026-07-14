"""Embeddings. onnxruntime + tokenizers + numpy. No torch, no transformers, ever.

DESIGN 6.5:

  * Default: ``sentence-transformers/all-MiniLM-L6-v2``, arch-matched int8 ONNX,
    384-dim, Apache-2.0, ~23 MB. Mean-pool over the attention mask, then L2
    normalize — the reference sentence-transformers pipeline for this model,
    reproduced in ~30 lines because pulling ``sentence_transformers`` in would drag
    ``torch`` (>2 GB) into a PyInstaller bundle.
  * Fallback: ``minishlab/potion-base-8M``, MIT, static, 256-dim. No ONNX runtime at
    all — a token-vector lookup plus mean pooling. It is the escape hatch when ORT
    fails to init, and the only viable macOS-x64 path once the ``macos-13`` runners
    are retired (onnxruntime ships no macOS x86_64 wheel after 1.23.2).

Vectors are **L2-normalized at write time**, which is what makes cosine similarity a
plain dot product and lets the index be one BLAS ``matmul`` (DESIGN 6.3).

``health.engine`` reports which backend loaded. A potion vector and a MiniLM vector
are not comparable, so the index refuses to ``open`` on a mismatch and the client
must reindex — see :mod:`sidecar.index`.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from . import assets
from .jsonrpc import MODEL_ERROR, RpcError

#: Sentence-transformers' configured sequence limit for MiniLM-L6-v2. Longer input is
#: truncated, which is fine: the plugins chunk to ~900 chars before we ever see it.
MAX_SEQ_LEN = 256

MINILM_NAME = "all-MiniLM-L6-v2"
POTION_NAME = "potion-base-8M"


class Embedder(Protocol):
    """What the server needs from a backend, and nothing more."""

    engine: str
    model: str
    dim: int

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """(n, dim) float32, L2-normalized, row-major."""


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    # A zero vector (empty text, or a text of nothing but unknown tokens) would divide
    # by zero and poison the whole batch with NaN — which would then be written to the
    # index and make every future query return NaN scores. Leave it as zeros: it simply
    # never matches anything.
    np.maximum(norms, 1e-12, out=norms)
    return (matrix / norms).astype(np.float32, copy=False)


class OnnxEmbedder:
    """MiniLM via onnxruntime. The default backend."""

    engine = "onnx"
    model = MINILM_NAME

    def __init__(self, model_path: Path, tokenizer_path: Path) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        # One process, one request at a time (the worker thread is serial), and the
        # parent is an Electron app the user is typing into. Do not let ORT grab every
        # core and make Obsidian stutter while we index in the background.
        options.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 2) // 2))
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # ORT logs to stdout at some severity levels. stdout is the RPC channel; a
        # single stray line would desynchronize the protocol permanently.
        options.log_severity_level = 3

        self._session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._inputs = [i.name for i in self._session.get_inputs()]

        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(max_length=MAX_SEQ_LEN)
        # NO PADDING. See encode() — this is the whole ballgame.
        self._tokenizer.no_padding()

        output = self._session.get_outputs()[0]
        dim = output.shape[-1] if output.shape else None
        self.dim = int(dim) if isinstance(dim, int) else 384

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """One text per inference call. Deliberately, and it is also the fast path.

        The obvious implementation pads a batch to its longest member and runs one
        session call. Do not do that here. This model is *dynamically* quantized: its
        MatMulInteger ops derive the int8 activation scale and zero-point from the
        min/max of the whole activation tensor at run time — and that tensor includes
        the padded positions. So a long text in the batch shifts the quantization of
        every short text beside it. Measured on the shipped int8 MiniLM: the same
        string embedded alone versus next to a long neighbour comes out at **cosine
        0.980**, not 1.0. A chunk's stored vector would depend on which other chunks
        happened to be indexed with it, the same note re-indexed later would land
        somewhere else in the space, and nothing anywhere would raise an error. The
        attention mask does not save you — it correctly zeroes the *attention*, but
        quantization happens before attention gets a say.

        Running each text on its own removes the padding entirely, so the result
        depends on nothing but the text. It is also **2.2x faster** (measured: 125 vs
        57 chunks/s), because padding every row out to the longest member of its batch
        wastes more compute than batching recovers on variable-length chunks — and
        note chunks are always variable-length, since the last chunk of every note is
        short.

        Tokenization still goes through the batched Rust path; only inference is
        per-row.
        """
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        encodings = self._tokenizer.encode_batch([t if t else " " for t in texts])
        out = np.zeros((len(texts), self.dim), dtype=np.float32)

        for row, encoding in enumerate(encodings):
            ids = np.array([encoding.ids], dtype=np.int64)  # (1, seq) — no padding
            feed: dict[str, np.ndarray] = {}
            if "input_ids" in self._inputs:
                feed["input_ids"] = ids
            if "attention_mask" in self._inputs:
                feed["attention_mask"] = np.ones_like(ids)
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = np.zeros_like(ids)

            hidden = self._session.run(None, feed)[0]  # (1, seq, dim)
            out[row] = hidden[0].mean(axis=0)  # every token is a real token

        return _l2_normalize(out)


def _read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Read a .safetensors file with numpy alone.

    The format is: 8-byte little-endian header length, a JSON header, then the raw
    tensor bytes. Reimplementing it costs 15 lines and saves a runtime dependency
    (and a PyInstaller hook) for the fallback path.
    """
    dtypes = {
        "F32": np.float32,
        "F16": np.float16,
        "F64": np.float64,
        "I64": np.int64,
        "I32": np.int32,
        "I16": np.int16,
        "I8": np.int8,
        "U8": np.uint8,
        "BOOL": np.bool_,
    }
    with open(path, "rb") as handle:
        (header_len,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(header_len).decode("utf-8"))
        blob = handle.read()

    out: dict[str, np.ndarray] = {}
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        start, end = spec["data_offsets"]
        dtype = dtypes[spec["dtype"]]
        out[name] = np.frombuffer(blob[start:end], dtype=dtype).reshape(spec["shape"])
    return out


class PotionEmbedder:
    """Static (context-free) embeddings: a token-vector lookup plus a mean.

    Genuinely worse than MiniLM — "bank" in a river note and "bank" in a finance
    note get the identical vector, and MTEB retrieval drops 42.9 -> 35.1. It is a
    fallback, not a choice.
    """

    engine = "potion"
    model = POTION_NAME

    def __init__(self, weights_path: Path, tokenizer_path: Path) -> None:
        from tokenizers import Tokenizer

        tensors = _read_safetensors(weights_path)
        embeddings = next(
            (t for name, t in tensors.items() if "embedding" in name.lower() and t.ndim == 2),
            None,
        )
        if embeddings is None:
            embeddings = next((t for t in tensors.values() if t.ndim == 2), None)
        if embeddings is None:
            raise RpcError(MODEL_ERROR, "The fallback weights contain no 2-D embedding table.")

        self._table = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.dim = int(self._table.shape[1])

        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        vocab = self._table.shape[0]
        batch = self._tokenizer.encode_batch([t if t else " " for t in texts])
        for row, encoding in enumerate(batch):
            ids = [token for token in encoding.ids if 0 <= token < vocab]
            if ids:
                out[row] = self._table[ids].mean(axis=0)
        return _l2_normalize(out)


def load_embedder() -> Embedder:
    """Load the default backend; fall back to potion; fail loudly if neither can load.

    Order matters: ORT is tried first and its failure is *logged, not raised*, because
    a machine with an unsupported CPU (no AVX, an ancient VM) is exactly the case the
    fallback exists for.

    If neither backend loads, the message must say **which** thing went wrong, and the
    two are not the same thing at all:

      * The weights are absent → the artifact was assembled wrong. A packaging bug.
      * The weights are there and onnxruntime refused to start → the user's machine.

    The old code printed the packaging-bug text for both, which meant that the one case
    the fallback exists for — ORT failing to init — told the user and the next engineer a
    flat lie, and sent them looking for a missing file that was sitting right there. The
    real ORT exception is now carried into the message rather than left in a stderr line
    nobody reads.
    """
    from .jsonrpc import log

    root = assets.asset_dir()
    onnx_model = root / assets.MODEL_ONNX
    onnx_tokenizer = root / assets.TOKENIZER_JSON
    potion_weights = root / assets.POTION_WEIGHTS
    potion_tokenizer = root / assets.POTION_TOKENIZER

    onnx_failure: Exception | None = None
    if onnx_model.is_file() and onnx_tokenizer.is_file():
        try:
            return OnnxEmbedder(onnx_model, onnx_tokenizer)
        except Exception as exc:  # noqa: BLE001 — any ORT init failure is a fallback trigger
            onnx_failure = exc
            log(f"onnxruntime failed to initialize ({exc!r}); trying the static fallback.")

    if potion_weights.is_file() and potion_tokenizer.is_file():
        if onnx_failure is not None:
            log(f"Falling back to the static {POTION_NAME} embedder.")
        return PotionEmbedder(potion_weights, potion_tokenizer)

    if onnx_failure is not None:
        raise RpcError(
            MODEL_ERROR,
            f"onnxruntime would not start on this machine: {onnx_failure!r}. "
            "The model weights are present; this is not a packaging problem. "
            f"The static fallback ({assets.POTION_WEIGHTS}) is not bundled in this build, "
            "so there is no other backend to try.",
        )

    raise RpcError(
        MODEL_ERROR,
        f"No model weights are bundled in this build (looked in {root}). "
        "This is a packaging bug — the engine never downloads weights at runtime.",
    )
