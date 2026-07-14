"""Drive the FROZEN binary, not the source. Skipped unless ``dist/embed-sidecar`` exists.

Everything else in this suite imports ``sidecar`` and would keep passing if the shipped
artifact were broken in any of the ways frozen Python is uniquely good at breaking:

  * ``onnxruntime_pybind11_state`` failing to find its sibling DLLs (onnxruntime#25193),
  * the model not actually being in the bundle, so the engine tries to work with no weights,
  * ``sys._MEIPASS`` not being where ``assets.asset_dir()`` thinks it is,
  * Windows translating the ``\\n`` frame terminator to ``\\r\\n`` and corrupting every frame.

None of those are reachable from an ``import sidecar`` test. This is the only test that
can see them, and it is the same thing CI runs as its smoke step.
"""

from __future__ import annotations

import json
import os
import subprocess

import time
from pathlib import Path

import pytest

from .conftest import REPO

EXE = REPO / "dist" / "embed-sidecar" / ("embed-sidecar.exe" if os.name == "nt" else "embed-sidecar")

pytestmark = pytest.mark.skipif(
    not EXE.is_file(), reason=f"no frozen build at {EXE} — run: pyinstaller sidecar.spec --noconfirm"
)


def run_frames(
    requests: list[dict], data_dir: Path | None = None, timeout: float = 120.0
) -> tuple[list[dict], float, str]:
    """Spawn the binary, write frames to its stdin, read frames from its stdout.

    ``data_dir`` redirects the index away from the real per-user app-data directory. A
    test must never write into the place a user's actual vault index lives.
    """
    payload = b"".join(json.dumps(r).encode("utf-8") + b"\n" for r in requests)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    if data_dir is not None:
        env["SECOND_READ_ENGINE_DATA"] = str(data_dir)
    started = time.perf_counter()
    proc = subprocess.run(
        [str(EXE), "--stdio"],
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        env=env,
    )
    elapsed = time.perf_counter() - started
    frames = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    return frames, elapsed, proc.stderr.decode("utf-8", "replace")


def test_the_frozen_binary_answers_health_and_embeds(tmp_path):
    frames, elapsed, stderr = run_frames(
        [
            {"id": 1, "method": "health"},
            {"id": 2, "method": "embed", "params": {"texts": ["hello world"]}},
        ]
    )
    responses = {f["id"]: f for f in frames if "id" in f}

    assert 1 in responses, f"no health response. stderr:\n{stderr}"
    health = responses[1]["result"]
    assert health["ok"] is True
    assert health["engine"] == "onnx", "the bundled ONNX model must load in the frozen build"
    assert health["model"] == "all-MiniLM-L6-v2"
    assert health["dim"] == 384

    embed = responses[2]["result"]
    assert embed["dim"] == 384
    assert embed["n"] == 1
    assert len(embed["vectors"]) > 0

    # A frozen build that takes 10 s to answer health blows the 15 s spawn handshake.
    assert elapsed < 15.0, f"cold start + 2 RPCs took {elapsed:.1f}s"


def test_no_stray_output_corrupts_the_frame_stream():
    """Every stdout line must be a frame. One library ``print()`` desynchronizes the client."""
    frames, _elapsed, _stderr = run_frames([{"id": 1, "method": "health"}])
    assert len(frames) >= 1
    for frame in frames:
        assert isinstance(frame, dict)
        assert "id" in frame or "method" in frame


def test_the_frozen_binary_indexes_and_queries(tmp_path):
    """The full path through the real artifact: open, upsert, query, shutdown."""
    chunks = [
        {"key": "1111111111111111", "ord": 0, "text": "we dropped the CRDT plan because merging was unbounded", "heading": "Storage"},
        {"key": "2222222222222222", "ord": 1, "text": "sourdough needs a stiff starter and a long cold proof", "heading": "Baking"},
    ]
    vault_key = "aaaabbbbccccdddd"
    frames, _elapsed, stderr = run_frames(
        [
            {"id": 1, "method": "health"},
            {"id": 2, "method": "open", "params": {"vaultKey": vault_key, "dim": 384}},
            {"id": 3, "method": "upsert", "params": {"ns": "notes", "note": "Decisions.md", "mtime": 1, "chunks": chunks}},
            {"id": 4, "method": "query", "params": {"ns": "notes", "texts": ["why was the CRDT approach abandoned?"], "k": 2, "minScore": 0.3}},
            {"id": 5, "method": "shutdown"},
        ],
        data_dir=tmp_path,
    )
    responses = {f["id"]: f for f in frames if "id" in f}
    assert "error" not in responses.get(2, {}), f"open failed: {responses.get(2)} / {stderr}"

    hits = responses[4]["result"]["results"][0]["hits"]
    assert hits, "a real query against a real model returned nothing"
    assert hits[0]["note"] == "Decisions.md"
    assert hits[0]["key"] == "1111111111111111", "the CRDT chunk must outrank the sourdough one"
    assert hits[0]["score"] > 0.5

    assert responses[5]["result"] == {"ok": True}
