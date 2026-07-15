"""The RPC surface: framing, every method in DESIGN 6.2, and the cancel path.

The server is driven the way the plugin drives it — bytes into stdin, frames out of
stdout — with a fake embedder so the model is not in the loop. The one thing this
cannot exercise is the frozen binary; ``test_frozen_binary.py`` does that.
"""

from __future__ import annotations

import base64
import io
import json
import threading
import time

import numpy as np
import pytest

from sidecar import server as server_module
from sidecar.jsonrpc import (
    BAD_REQUEST,
    NOT_OPEN,
    UNSUPPORTED,
    FrameWriter,
    parse_request,
)
from sidecar.server import Server, decode_vectors

from .conftest import FakeEmbedder

VAULT = "a3f19c0011223344"


class Pipe(io.RawIOBase):
    """A stdout stand-in that records the frames written to it."""

    def __init__(self) -> None:
        self.frames: list[dict] = []
        self._buffer = b""
        self._lock = threading.Lock()

    def write(self, data) -> int:  # noqa: ANN001
        with self._lock:
            self._buffer += bytes(data)
            while b"\n" in self._buffer:
                line, self._buffer = self._buffer.split(b"\n", 1)
                if line.strip():
                    self.frames.append(json.loads(line))
        return len(data)

    def flush(self) -> None:
        return None

    def responses(self) -> list[dict]:
        with self._lock:
            return [f for f in self.frames if "id" in f]

    def by_id(self, request_id: int) -> dict:
        for frame in self.responses():
            if frame["id"] == request_id:
                return frame
        raise AssertionError(f"no response for id {request_id}; got {self.frames}")

    def notifications(self) -> list[dict]:
        with self._lock:
            return [f for f in self.frames if "id" not in f]


def drive(tmp_path, requests: list[dict], embedder=None) -> Pipe:
    """Feed a batch of frames through a real Server and collect what comes back."""
    pipe = Pipe()
    lines = b"".join(json.dumps(r).encode("utf-8") + b"\n" for r in requests)
    server = Server(
        version="1.0.0",
        data_root=tmp_path,
        stdin=io.BytesIO(lines),
        writer=FrameWriter(pipe),
        embedder_factory=lambda: embedder or FakeEmbedder(),
        exit_process=lambda: None,  # `shutdown` must not take pytest down with it
    )
    server.run()
    return pipe


# ------------------------------------------------------------------- framing


def test_parse_request_rejects_malformed_frames():
    for bad in [b"not json", b"[1,2,3]", b'{"method":"health"}', b'{"id":"x","method":"health"}', b'{"id":1}']:
        with pytest.raises(Exception) as caught:
            parse_request(bad)
        assert caught.value.code == BAD_REQUEST  # type: ignore[attr-defined]


def test_parse_request_defaults_params_to_an_empty_object():
    assert parse_request(b'{"id":1,"method":"health"}') == (1, "health", {})


def test_frames_are_single_line_even_with_newlines_in_the_payload():
    """One stray literal newline in a frame desynchronizes the client permanently."""
    pipe = Pipe()
    FrameWriter(pipe).result(1, {"text": "line one\nline two", "unicode": "日本語"})
    assert pipe.frames == [{"id": 1, "result": {"text": "line one\nline two", "unicode": "日本語"}}]


def test_a_bad_frame_does_not_kill_the_session(tmp_path):
    pipe = Pipe()
    lines = b'{"id":1,"method":"health"}\n' + b"garbage not json\n" + b'{"id":2,"method":"health"}\n'
    server = Server(
        version="1.0.0",
        data_root=tmp_path,
        stdin=io.BytesIO(lines),
        writer=FrameWriter(pipe),
        embedder_factory=FakeEmbedder,
        exit_process=lambda: None,
    )
    server.run()

    assert pipe.by_id(1)["result"]["ok"] is True
    assert pipe.by_id(2)["result"]["ok"] is True, "one malformed line must cost one frame, not the session"
    assert any(f["id"] == 0 and f["error"]["code"] == BAD_REQUEST for f in pipe.responses())


# ------------------------------------------------------------------- methods


def test_health_is_the_spawn_handshake(tmp_path):
    pipe = drive(tmp_path, [{"id": 1, "method": "health"}])
    result = pipe.by_id(1)["result"]

    assert result["ok"] is True
    assert result["version"] == "1.0.0"
    assert result["engine"] == "fake"
    assert result["dim"] == 8
    assert result["vault"] is None
    assert result["chunks"] == 0
    assert isinstance(result["pid"], int)


def test_index_methods_are_not_open_before_open(tmp_path):
    requests = [
        {"id": 1, "method": "upsert", "params": {"ns": "notes", "note": "a.md", "mtime": 1, "chunks": []}},
        {"id": 2, "method": "query", "params": {"ns": "notes", "texts": ["x"]}},
        {"id": 3, "method": "stats", "params": {}},
        {"id": 4, "method": "delete", "params": {"ns": "notes", "notes": ["a.md"]}},
        {"id": 5, "method": "rename", "params": {"ns": "notes", "from": "a.md", "to": "b.md"}},
    ]
    pipe = drive(tmp_path, requests)
    for i in range(1, 6):
        assert pipe.by_id(i)["error"]["code"] == NOT_OPEN


def test_open_reports_created_then_reuses(tmp_path):
    pipe = drive(
        tmp_path,
        [
            {"id": 1, "method": "open", "params": {"vaultKey": VAULT, "dim": 8}},
            {"id": 2, "method": "open", "params": {"vaultKey": VAULT, "dim": 8}},
        ],
    )
    assert pipe.by_id(1)["result"] == {"chunks": 0, "notes": 0, "created": True}
    assert pipe.by_id(2)["result"]["created"] is False


def test_open_refuses_a_dim_the_engine_cannot_produce(tmp_path):
    pipe = drive(tmp_path, [{"id": 1, "method": "open", "params": {"vaultKey": VAULT, "dim": 384}}])
    error = pipe.by_id(1)["error"]
    assert error["code"] == UNSUPPORTED
    assert "Rebuild the index" in error["message"]


def test_open_rejects_a_vault_key_that_is_not_hex(tmp_path):
    """A path separator in the key would write the index outside the data directory."""
    pipe = drive(tmp_path, [{"id": 1, "method": "open", "params": {"vaultKey": "../../etc/passwd"}}])
    assert pipe.by_id(1)["error"]["code"] == BAD_REQUEST


def test_the_full_upsert_query_stats_round_trip(tmp_path):
    body = [
        {"key": "1111111111111111", "ord": 0, "text": "we dropped CRDTs because the merge was unbounded", "heading": "Storage > Rejected"},
        {"key": "2222222222222222", "ord": 1, "text": "the roadmap for the third quarter", "heading": "Roadmap"},
    ]
    pipe = drive(
        tmp_path,
        [
            {"id": 1, "method": "open", "params": {"vaultKey": VAULT}},
            {"id": 2, "method": "upsert", "params": {"ns": "notes", "note": "Decisions/Storage.md", "mtime": 1752451391000, "chunks": body}},
            {"id": 3, "method": "query", "params": {"ns": "notes", "texts": ["we dropped CRDTs because the merge was unbounded"], "k": 5, "minScore": 0.5}},
            {"id": 4, "method": "stats", "params": {}},
            {"id": 5, "method": "health"},
        ],
    )

    assert pipe.by_id(2)["result"] == {"embedded": 2, "skipped": 0, "removed": 0}

    results = pipe.by_id(3)["result"]["results"]
    assert len(results) == 1
    assert results[0]["i"] == 0
    top = results[0]["hits"][0]
    assert top["note"] == "Decisions/Storage.md"
    assert top["key"] == "1111111111111111"
    assert top["ord"] == 0
    assert top["heading"] == "Storage > Rejected"
    assert top["score"] == pytest.approx(1.0, abs=1e-4)
    assert top["preview"].startswith("we dropped CRDTs")

    stats = pipe.by_id(4)["result"]
    assert stats["ns"]["notes"] == {"chunks": 2, "notes": 1}
    assert stats["deadRows"] == 0
    assert stats["bytes"] > 0

    health = pipe.by_id(5)["result"]
    assert health["vault"] == VAULT
    assert health["chunks"] == 2


def test_query_exclude_omits_the_note_itself(tmp_path):
    """Prior Art queries with the open note in `exclude`, or every hit is the note itself."""
    chunk = [{"key": "aaaaaaaaaaaaaaaa", "ord": 0, "text": "the same idea, written twice", "heading": ""}]
    pipe = drive(
        tmp_path,
        [
            {"id": 1, "method": "open", "params": {"vaultKey": VAULT}},
            {"id": 2, "method": "upsert", "params": {"ns": "notes", "note": "self.md", "mtime": 1, "chunks": chunk}},
            {"id": 3, "method": "upsert", "params": {"ns": "notes", "note": "other.md", "mtime": 1, "chunks": [dict(chunk[0], key="bbbbbbbbbbbbbbbb")]}},
            {"id": 4, "method": "query", "params": {"ns": "notes", "texts": ["the same idea, written twice"], "k": 5, "exclude": ["self.md"]}},
        ],
    )
    hits = pipe.by_id(4)["result"]["results"][0]["hits"]
    assert [h["note"] for h in hits] == ["other.md"]


def test_upsert_emits_progress_notifications(tmp_path):
    body = [
        {"key": f"{i:016x}", "ord": i, "text": f"chunk number {i}", "heading": ""} for i in range(70)
    ]
    pipe = drive(
        tmp_path,
        [
            {"id": 1, "method": "open", "params": {"vaultKey": VAULT}},
            {"id": 2, "method": "upsert", "params": {"ns": "notes", "note": "big.md", "mtime": 1, "chunks": body}},
        ],
    )
    progress = [n for n in pipe.notifications() if n["method"] == "progress"]
    assert progress, "a long upsert must report progress or the UI has nothing to show"
    assert all(p["params"]["for"] == 2 for p in progress)
    assert progress[-1]["params"] == {"for": 2, "done": 70, "total": 70}
    # Notifications carry no `id` — the client's router must not treat them as responses.
    assert all("id" not in p for p in progress)


def test_delete_and_rename_over_the_wire(tmp_path):
    body = [{"key": "1111111111111111", "ord": 0, "text": "content", "heading": ""}]
    pipe = drive(
        tmp_path,
        [
            {"id": 1, "method": "open", "params": {"vaultKey": VAULT}},
            {"id": 2, "method": "upsert", "params": {"ns": "notes", "note": "a.md", "mtime": 1, "chunks": body}},
            {"id": 3, "method": "rename", "params": {"ns": "notes", "from": "a.md", "to": "b.md"}},
            {"id": 4, "method": "delete", "params": {"ns": "notes", "notes": ["b.md"]}},
            {"id": 5, "method": "stats", "params": {}},
        ],
    )
    assert pipe.by_id(3)["result"] == {"ok": True, "moved": 1}
    assert pipe.by_id(4)["result"] == {"removed": 1}
    assert pipe.by_id(5)["result"]["ns"] == {}


def test_embed_packs_base64_float32(tmp_path):
    pipe = drive(tmp_path, [{"id": 1, "method": "embed", "params": {"texts": ["hello world", "second"]}}])
    result = pipe.by_id(1)["result"]

    assert result["dim"] == 8
    assert result["n"] == 2

    vectors = decode_vectors(result["vectors"], result["n"], result["dim"])
    assert vectors.shape == (2, 8)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    # Row-major: exactly n*dim*4 bytes, no padding, no headers.
    assert len(base64.b64decode(result["vectors"])) == 2 * 8 * 4


def test_embed_of_nothing_is_an_empty_matrix_not_an_error(tmp_path):
    pipe = drive(tmp_path, [{"id": 1, "method": "embed", "params": {"texts": []}}])
    result = pipe.by_id(1)["result"]
    assert result["n"] == 0
    assert base64.b64decode(result["vectors"]) == b""


def test_duplicate_ords_are_a_bad_request_not_a_retryable_io_error(tmp_path):
    """A malformed request must be told so, once — not half-applied and then retried.

    Two chunks at one ord violate ``chunks_ident``, and the IntegrityError used to land
    half way through the write. ``server.py``'s blanket handler turned it into an
    ``IO_ERROR``, which the client reads as transient and retries — against a note whose
    index entry is now permanently half-written. The next upsert of that note must find
    the index clean.
    """
    body = [
        {"key": "1111111111111111", "ord": 0, "text": "first", "heading": ""},
        {"key": "2222222222222222", "ord": 0, "text": "second, at the same ord", "heading": ""},
    ]
    good = [{"key": "3333333333333333", "ord": 0, "text": "the real content", "heading": ""}]
    pipe = drive(
        tmp_path,
        [
            {"id": 1, "method": "open", "params": {"vaultKey": VAULT}},
            {"id": 2, "method": "upsert", "params": {"ns": "notes", "note": "a.md", "mtime": 1, "chunks": body}},
            {"id": 3, "method": "stats", "params": {}},
            {"id": 4, "method": "upsert", "params": {"ns": "notes", "note": "a.md", "mtime": 1, "chunks": good}},
        ],
    )

    error = pipe.by_id(2)["error"]
    assert error["code"] == BAD_REQUEST, f"a client must not retry this: {error}"
    assert "ord" in error["message"]

    assert pipe.by_id(3)["result"]["ns"] == {}, "the refused upsert must have written nothing"
    assert pipe.by_id(3)["result"]["deadRows"] == 0
    assert pipe.by_id(4)["result"] == {"embedded": 1, "skipped": 0, "removed": 0}


def test_unknown_method_and_bad_namespace_are_bad_request(tmp_path):
    pipe = drive(
        tmp_path,
        [
            {"id": 1, "method": "teleport", "params": {}},
            {"id": 2, "method": "open", "params": {"vaultKey": VAULT}},
            {"id": 3, "method": "query", "params": {"ns": "elsewhere", "texts": ["x"]}},
        ],
    )
    assert pipe.by_id(1)["error"]["code"] == BAD_REQUEST
    assert pipe.by_id(3)["error"]["code"] == BAD_REQUEST


def test_shutdown_acknowledges_before_exiting(tmp_path):
    pipe = drive(tmp_path, [{"id": 1, "method": "health"}, {"id": 2, "method": "shutdown"}])
    assert pipe.by_id(2)["result"] == {"ok": True}


def test_shutdown_does_not_cancel_the_work_queued_ahead_of_it(tmp_path):
    """A pipelined client must not have its requests eaten by a trailing shutdown.

    The reader thread drains the whole pipe long before the worker gets through it, so
    when frames arrive as one block — `printf '...\\n...\\n' | embed-sidecar`, which is
    exactly what the CI smoke test does — everything is still sitting in the queue at the
    moment `shutdown` is read. An earlier version cancelled the in-flight and queued work
    on shutdown to keep teardown snappy, and every single frame came back CANCELLED.
    """
    body = [{"key": "1111111111111111", "ord": 0, "text": "real work", "heading": ""}]
    pipe = drive(
        tmp_path,
        [
            {"id": 1, "method": "open", "params": {"vaultKey": VAULT}},
            {"id": 2, "method": "upsert", "params": {"ns": "notes", "note": "a.md", "mtime": 1, "chunks": body}},
            {"id": 3, "method": "query", "params": {"ns": "notes", "texts": ["real work"], "k": 1}},
            {"id": 4, "method": "shutdown"},
        ],
    )
    assert pipe.by_id(1)["result"]["created"] is True
    assert pipe.by_id(2)["result"]["embedded"] == 1
    assert pipe.by_id(3)["result"]["results"][0]["hits"][0]["note"] == "a.md"
    assert pipe.by_id(4)["result"] == {"ok": True}
    assert not any("error" in f for f in pipe.responses()), "nothing before shutdown may be cancelled"


# ------------------------------------------------------------------- cancel


class SlowEmbedder(FakeEmbedder):
    """Blocks in the model so a cancel has a window to land in — like a real 900-chunk vault."""

    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()

    def encode(self, texts):  # noqa: ANN001, ANN201
        self.started.set()
        time.sleep(0.05)
        return super().encode(texts)


def test_cancel_kills_an_in_flight_upsert(tmp_path):
    """A superseding keystroke must be able to kill a batch that is already running.

    This is the reason the reader and the worker are separate threads. The cancel is
    written to stdin while the upsert is mid-flight, and it has to be *answered* — which
    a single-threaded read-dispatch-reply loop could not do, because it would be inside
    the upsert rather than reading stdin.
    """
    slow = SlowEmbedder()
    pipe = Pipe()
    body = [{"key": f"{i:016x}", "ord": i, "text": f"chunk {i}", "heading": ""} for i in range(400)]

    stdin = _BlockingStdin(
        [
            json.dumps({"id": 1, "method": "open", "params": {"vaultKey": VAULT}}).encode() + b"\n",
            json.dumps({"id": 2, "method": "upsert", "params": {"ns": "notes", "note": "big.md", "mtime": 1, "chunks": body}}).encode() + b"\n",
        ]
    )

    server = Server(
        version="1.0.0",
        data_root=tmp_path,
        stdin=stdin,
        writer=FrameWriter(pipe),
        embedder_factory=lambda: slow,
        exit_process=lambda: None,
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    assert slow.started.wait(10), "the upsert never reached the model"
    stdin.feed(json.dumps({"id": 3, "method": "cancel", "params": {"for": 2}}).encode() + b"\n")
    stdin.close()
    thread.join(timeout=20)
    assert not thread.is_alive()

    assert pipe.by_id(3)["result"] == {"cancelled": True}
    error = pipe.by_id(2)["error"]
    assert error["code"] == "CANCELLED"
    assert error["message"] == "Superseded."


def test_cancelling_an_unknown_id_reports_false(tmp_path):
    """Never record a cancel for an id we have not seen: it would kill the request on arrival."""
    pipe = drive(tmp_path, [{"id": 1, "method": "cancel", "params": {"for": 999}}, {"id": 2, "method": "health"}])
    assert pipe.by_id(1)["result"] == {"cancelled": False}
    assert pipe.by_id(2)["result"]["ok"] is True


def test_a_cancel_that_lands_between_the_dequeue_and_the_dispatch_is_honoured(tmp_path):
    """The window the old code could not see into.

    The worker used to decide "is this id cancellable?" by looking in two places: the
    queue, and ``_active_id``. Between ``queue.get()`` returning (the item is off the
    queue) and ``_active_id = request_id`` (it is not yet active) the id was in NEITHER,
    so a cancel arriving right there was answered ``{"cancelled": false}`` and the request
    ran to completion, un-cancellable. The clients cancel on every keystroke, so a
    superseded 40-chunk upsert burned exactly the CPU the cancel path exists to save.

    This reproduces the window directly rather than hoping to hit it: accept a request the
    way the reader does, take it off the queue the way the worker does, and stop there.
    """
    server = Server(
        version="1.0.0",
        data_root=tmp_path,
        stdin=io.BytesIO(b""),
        writer=FrameWriter(Pipe()),
        embedder_factory=FakeEmbedder,
        exit_process=lambda: None,
    )

    server._accept(7, "upsert", {})
    assert server._mark_cancelled(7) is True, "a queued request is cancellable"

    item = server._queue.get()  # off the queue, not yet active — the race window
    assert item[0] == 7
    assert server._mark_cancelled(7) is True, "a dequeued-but-not-yet-active request must still cancel"

    server._settle(7)
    assert server._mark_cancelled(7) is False, "a settled request is not cancellable"
    assert server._mark_cancelled(999) is False, "an id we have never seen is not cancellable"


# ------------------------------------------------------------------- teardown


def test_stdin_eof_actually_closes_the_database(tmp_path):
    """The normal shutdown path — the user quit Obsidian — never closed the connection.

    ``sqlite3.connect`` is ``check_same_thread=True`` and the connection is created on the
    **worker** thread (``open`` is queued like everything else). ``Server.run()``'s
    ``finally`` called ``index.close()`` on the **reader** thread, sqlite raised
    ``ProgrammingError``, and ``ChunkIndex.close``'s ``except sqlite3.Error: pass``
    swallowed it. The database was never closed and the WAL was never checkpointed — so
    ``chunks.sqlite3-wal`` was left behind on every single quit, which is the observable
    fingerprint asserted here.
    """
    pipe = Pipe()
    body = [{"key": "1111111111111111", "ord": 0, "text": "content", "heading": ""}]
    lines = b"".join(
        json.dumps(r).encode("utf-8") + b"\n"
        for r in [
            {"id": 1, "method": "open", "params": {"vaultKey": VAULT}},
            {"id": 2, "method": "upsert", "params": {"ns": "notes", "note": "a.md", "mtime": 1, "chunks": body}},
        ]
    )
    server = Server(
        version="1.0.0",
        data_root=tmp_path,
        stdin=io.BytesIO(lines),  # EOF right after the upsert: the user quit
        writer=FrameWriter(pipe),
        embedder_factory=FakeEmbedder,
        exit_process=lambda: None,
    )
    server.run()

    assert pipe.by_id(2)["result"]["embedded"] == 1
    db = tmp_path / "index" / VAULT / "chunks.sqlite3"
    assert db.is_file()
    assert not db.with_name(db.name + "-wal").exists(), "the WAL was never checkpointed: db.close() never ran"
    assert server.index is None, "the worker owns the index and must have closed it"


def test_a_worker_that_is_still_writing_does_not_have_its_index_yanked(tmp_path, monkeypatch):
    """``worker.join(timeout=10)`` can time out on a long upsert. The main thread then went
    on to ``index.close()``, which sets ``_mm = None`` — while the worker was inside
    ``_write_vector``. The assert there fails, the blanket handler tries to answer on an
    already-dead stdout, and the in-flight upsert is torn down mid-write.

    The index belongs to the worker. If the worker is still holding it, nobody else takes
    it away.
    """
    monkeypatch.setattr(server_module, "WORKER_JOIN_SECONDS", 0.2)

    release = threading.Event()
    entered = threading.Event()

    class WedgedEmbedder(FakeEmbedder):
        def encode(self, texts):  # noqa: ANN001, ANN201
            entered.set()  # the worker is now INSIDE the write, holding the index
            release.wait(20)
            return super().encode(texts)

    body = [{"key": f"{i:016x}", "ord": i, "text": f"chunk {i}", "heading": ""} for i in range(4)]
    # A blocking stdin, not a BytesIO: an EOF right after the frames would let the main
    # thread reach its worker.join() while the worker is still starting up — on a loaded
    # runner it had not yet processed even the `open`, so `self.index` was None and the
    # assertion failed for the wrong reason (a thread-startup race, not the bug under
    # test). Instead we hold stdin open, wait until the worker is provably wedged inside
    # encode() with the index open, and only THEN end stdin, so the join races nothing.
    stdin = _BlockingStdin(
        [
            json.dumps({"id": 1, "method": "open", "params": {"vaultKey": VAULT}}).encode() + b"\n",
            json.dumps({"id": 2, "method": "upsert", "params": {"ns": "notes", "note": "a.md", "mtime": 1, "chunks": body}}).encode() + b"\n",
        ]
    )
    server = Server(
        version="1.0.0",
        data_root=tmp_path,
        stdin=stdin,
        writer=FrameWriter(Pipe()),
        embedder_factory=WedgedEmbedder,
        exit_process=lambda: None,
    )
    thread = threading.Thread(target=server.run, name="server-run", daemon=True)
    thread.start()
    try:
        assert entered.wait(10), "the upsert never reached the model; the test proves nothing"
        stdin.close()  # stdin EOF -> read loop ends -> the join times out with the worker wedged
        thread.join(timeout=10)
        assert not thread.is_alive(), "run() never returned after stdin closed"

        assert server.index is not None, "the main thread closed an index the worker is still using"
        assert server.index._mm is not None, "the memmap was pulled out from under a live write"
    finally:
        release.set()
        thread.join(timeout=10)


class _BlockingStdin(io.RawIOBase):
    """An stdin that stays open until we close it — a pipe, not a BytesIO."""

    def __init__(self, initial: list[bytes]) -> None:
        self._lines: list[bytes] = list(initial)
        self._closed = False
        self._ready = threading.Condition()

    def feed(self, line: bytes) -> None:
        with self._ready:
            self._lines.append(line)
            self._ready.notify_all()

    def close(self) -> None:  # noqa: D102
        with self._ready:
            self._closed = True
            self._ready.notify_all()

    def __iter__(self):  # noqa: ANN204
        return self

    def __next__(self) -> bytes:
        with self._ready:
            while not self._lines and not self._closed:
                self._ready.wait(5)
            if self._lines:
                return self._lines.pop(0)
            raise StopIteration
