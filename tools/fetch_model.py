#!/usr/bin/env python3
"""Fetch the model weights. BUILD TIME ONLY — never shipped, never run by the engine.

The engine has no network code at all. The weights are ``--add-data``'d into the
bundle by ``sidecar.spec``, so the shipped artifact is complete on disk and a user's
first search does not go to Hugging Face. ``huggingface_hub`` is a *build* dependency
and is in ``requirements-build.txt``, not ``requirements.txt``.

**The revision is pinned to a commit SHA, not to ``main``.** HF repos are mutable. A
silent re-upload that changed the embedding space would not error anywhere: it would
just make every vector in every user's index incomparable with every new one, and
search quality would rot with no signal. The two SHAs below are the exact commits the
measurements and the parity fixtures were taken against.

Usage:
    python tools/fetch_model.py onnx/model_quint8_avx2.onnx      # win-x64, linux-x64, macos-x64
    python tools/fetch_model.py onnx/model_qint8_arm64.onnx      # macos-arm64
    python tools/fetch_model.py --potion                         # also fetch the static fallback
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

MINILM_REPO = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"  # Apache-2.0

POTION_REPO = "minishlab/potion-base-8M"
POTION_REVISION = "bf8b056651a2c21b8d2565580b8569da283cab23"  # MIT

#: Ship the arch-matched quantized file. QUInt8 activations are meaningfully faster on
#: AVX2 machines without VNNI; QInt8 is the right form on ARM.
QUANTIZED = {
    "win-x64": "onnx/model_quint8_avx2.onnx",
    "linux-x64": "onnx/model_quint8_avx2.onnx",
    "macos-x64": "onnx/model_quint8_avx2.onnx",
    "macos-arm64": "onnx/model_qint8_arm64.onnx",
}

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(repo: str, revision: str, filename: str, destination: Path) -> None:
    from huggingface_hub import hf_hub_download

    cached = hf_hub_download(repo_id=repo, filename=filename, revision=revision)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(cached, destination)
    size_mb = destination.stat().st_size / (1024 * 1024)
    print(f"{destination.name}  {size_mb:6.2f} MB  sha256={sha256(destination)}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "model",
        nargs="?",
        default=QUANTIZED["win-x64"],
        help="The ONNX file to fetch, or a target id like macos-arm64.",
    )
    parser.add_argument(
        "--potion",
        action="store_true",
        help="Also fetch the static fallback (adds ~31 MB to the bundle).",
    )
    args = parser.parse_args(argv)

    model_file = QUANTIZED.get(args.model, args.model)

    fetch(MINILM_REPO, MINILM_REVISION, model_file, ASSETS / "model.onnx")
    fetch(MINILM_REPO, MINILM_REVISION, "tokenizer.json", ASSETS / "tokenizer.json")

    if args.potion:
        fetch(POTION_REPO, POTION_REVISION, "model.safetensors", ASSETS / "potion.safetensors")
        fetch(POTION_REPO, POTION_REVISION, "tokenizer.json", ASSETS / "potion-tokenizer.json")

    return 0


if __name__ == "__main__":
    sys.exit(main())
