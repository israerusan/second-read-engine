"""The RPC server: read frames, dispatch, write frames. Every method in DESIGN 6.2.

**Why there are two threads.** ``cancel`` only means something if it can be *heard*
while a long ``upsert`` is running. A single-threaded read-dispatch-reply loop
physically cannot: it is inside the upsert, not reading stdin. So:

  * The **reader** thread owns stdin. It answers ``cancel`` inline — the whole method
    is "add an id to a set" — and queues everything else.
  * The **worker** thread owns the index and the model, strictly serially. Embedding
    is CPU-bound; concurrency here would buy nothing and would need a lock around
    every SQLite and memmap access.

That is the entire concurrency design. No asyncio: there is one pipe and one CPU-bound
job, and an event loop would add a scheduler to a program that has nothing to schedule.

The worker polls the cancel flag between chunk groups, so a superseded keystroke kills
an in-flight upsert within ~32 chunks, not at the end of the note.
"""

from __future__ import annotations

import base64
import os
import queue
import sys
import threading
from pathlib import Path
from typing import Any, BinaryIO, Callable, Sequence

import numpy as np

from . import assets
from .embedder import Embedder, load_embedder
from .index import ChunkIndex
from .jsonrpc import (
    BAD_REQUEST,
    IO_ERROR,
    MODEL_ERROR,
    NOT_OPEN,
    UNSUPPORTED,
    Cancelled,
    FrameWriter,
    RpcError,
    log,
    parse_request,
)
from .watchdog import Watchdog

#: How many chunks an upsert hands the embedder at a time.
#:
#: This is NOT an inference batch — `OnnxEmbedder.encode` runs one text per session call
#: on purpose (see its docstring: a padded batch corrupts the int8 activation scale).
#: It is purely the cancellation and progress granularity: a superseding keystroke kills
#: an in-flight upsert within ~32 chunks rather than at the end of the note.
EMBED_BATCH = 32

DEFAULT_K = 5
DEFAULT_MIN_SCORE = 0.0

#: A sentinel the reader pushes to tell the worker the stream is over.
_EOF = object()


class Server:
    """One process, one vault, one model."""

    def __init__(
        self,
        version: str,
        parent_pid: int = 0,
        idle_exit_seconds: float = 0.0,
        data_root: Path | None = None,
        stdin: BinaryIO | None = None,
        writer: FrameWriter | None = None,
        embedder_factory: Callable[[], Embedder] = load_embedder,
        exit_process: Callable[[], None] | None = None,
    ) -> None:
        self.version = version
        self.data_root = Path(data_root) if data_root is not None else assets.data_dir()
        self._stdin = stdin if stdin is not None else sys.stdin.buffer
        self.writer = writer if writer is not None else FrameWriter()
        self._embedder_factory = embedder_factory
        # DESIGN 6.2 method 10: answer `shutdown`, THEN exit(0). The read loop is
        # blocked on stdin and no flag will wake it, so the exit has to be real —
        # which is why it is injectable, so a test can drive `shutdown` without
        # taking pytest down with it.
        self._exit_process = exit_process if exit_process is not None else (lambda: os._exit(0))

        self.embedder: Embedder | None = None
        self.index: ChunkIndex | None = None
        self.vault_key: str | None = None

        self._queue: queue.Queue[Any] = queue.Queue()
        self._cancelled: set[int] = set()
        self._cancel_lock = threading.Lock()
        self._active_id: int | None = None
        self._exit_code = 0
        self._stopping = threading.Event()

        self.watchdog = Watchdog(
            parent_pid,
            idle_exit_seconds,
            on_exit=lambda reason: log(f"Exiting: {reason}."),
        )

    # ------------------------------------------------------------ cancellation

    def _mark_cancelled(self, target: int) -> bool:
        with self._cancel_lock:
            if target == self._active_id or any(target == qid for qid in self._queued_ids()):
                self._cancelled.add(target)
                return True
            # An id we have never seen, or one that already settled. Recording it anyway
            # would let a cancel *precede* its request and kill it on arrival — which is a
            # real race when the client cancels on every keystroke. So we say no.
            return False

    def _queued_ids(self) -> list[int]:
        # queue.Queue has no safe public iteration, but its mutex is what we would take
        # anyway, and this is the only place that peeks.
        with self._queue.mutex:
            return [item[0] for item in list(self._queue.queue) if isinstance(item, tuple)]

    def _is_cancelled(self, request_id: int) -> bool:
        with self._cancel_lock:
            return request_id in self._cancelled

    def _clear_cancel(self, request_id: int) -> None:
        with self._cancel_lock:
            self._cancelled.discard(request_id)

    def _checker(self, request_id: int) -> Callable[[], None]:
        def check() -> None:
            if self._is_cancelled(request_id):
                raise Cancelled()

        return check

    # ------------------------------------------------------------------- loops

    def run(self) -> int:
        """Start the model, the watchdog, and the worker; then read stdin until EOF."""
        try:
            self.embedder = self._embedder_factory()
            log(
                f"Engine ready: {self.embedder.engine} / {self.embedder.model} / "
                f"{self.embedder.dim}-dim."
            )
        except RpcError as exc:
            # Fail visibly rather than answering health with a lie. The parent shows the
            # user the stderr ring buffer.
            log(f"FATAL: {exc.message}")
            return 1

        self.watchdog.start()
        worker = threading.Thread(target=self._worker, name="worker", daemon=True)
        worker.start()

        try:
            self._read_loop()
        finally:
            self._queue.put(_EOF)
            worker.join(timeout=10)
            if self.index is not None:
                self.index.close()
        return self._exit_code

    def _read_loop(self) -> None:
        for line in self._stdin:
            if self._stopping.is_set():
                break
            line = line.strip()
            if not line:
                continue
            self.watchdog.touch()

            try:
                request_id, method, params = parse_request(line)
            except RpcError as exc:
                # No id means no route home. Answer against id 0; the client's router
                # drops it as unmatched, which is the honest outcome — guessing which
                # request the client meant would be worse than saying nothing.
                self.writer.error(0, exc.code, exc.message)
                continue

            # `cancel` MUST be answered here, on the reader thread. Queueing it behind the
            # upsert it is trying to kill would make it arrive after the thing it cancels.
            if method == "cancel":
                target = params.get("for")
                ok = isinstance(target, int) and not isinstance(target, bool) and self._mark_cancelled(target)
                self.writer.result(request_id, {"cancelled": bool(ok)})
                continue

            # `shutdown` is queued like anything else, so FIFO order makes it drain the
            # work already asked for. It deliberately does NOT cancel what is in flight:
            # a request the client sent BEFORE the shutdown is work the client wanted, and
            # a client that pipelines its frames (`printf '...\n...\n' | embed-sidecar`,
            # which is exactly what the CI smoke test does) would otherwise get CANCELLED
            # for every frame, because the reader drains the pipe long before the worker
            # gets through it.
            #
            # A genuinely slow shutdown is already covered without cancelling anything:
            # the client's shutdown deadline is 5 s and it has three independent kill
            # paths after that (kill(), stdin EOF, the parent-pid watchdog).
            self._queue.put((request_id, method, params))

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is _EOF:
                return

            request_id, method, params = item
            with self._cancel_lock:
                self._active_id = request_id

            try:
                if self._is_cancelled(request_id):
                    raise Cancelled()
                result = self._dispatch(request_id, method, params)
                self.writer.result(request_id, result)
            except RpcError as exc:
                self.writer.error(request_id, exc.code, exc.message)
            except Exception as exc:  # noqa: BLE001 — a bug must be a response, not a dead pipe
                log(f"Unhandled error in {method}: {exc!r}")
                self.writer.error(request_id, IO_ERROR, f"{type(exc).__name__}: {exc}")
            finally:
                with self._cancel_lock:
                    self._active_id = None
                self._clear_cancel(request_id)

            if method == "shutdown":
                self._stopping.set()
                if self.index is not None:
                    self.index.close()
                    self.index = None
                log("Shutting down.")
                self._exit_process()
                return

    # ---------------------------------------------------------------- dispatch

    def _dispatch(self, request_id: int, method: str, params: dict[str, Any]) -> Any:
        handler = {
            "health": self._health,
            "open": self._open,
            "upsert": self._upsert,
            "delete": self._delete,
            "rename": self._rename,
            "query": self._query,
            "stats": self._stats,
            "embed": self._embed,
            "shutdown": self._shutdown,
        }.get(method)
        if handler is None:
            raise RpcError(BAD_REQUEST, f"Unknown method: {method}")
        return handler(request_id, params)

    def _require_index(self) -> ChunkIndex:
        if self.index is None:
            raise RpcError(NOT_OPEN, "No vault is open. Call open first.")
        return self.index

    def _require_embedder(self) -> Embedder:
        if self.embedder is None:
            raise RpcError(MODEL_ERROR, "The model is not loaded.")
        return self.embedder

    # ------------------------------------------------------------------ methods

    def _health(self, _request_id: int, _params: dict[str, Any]) -> Any:
        embedder = self._require_embedder()
        return {
            "ok": True,
            "version": self.version,
            "engine": embedder.engine,
            "model": embedder.model,
            "dim": embedder.dim,
            "pid": os.getpid(),
            "vault": self.vault_key,
            "chunks": self.index.total_chunks() if self.index is not None else 0,
        }

    def _open(self, _request_id: int, params: dict[str, Any]) -> Any:
        embedder = self._require_embedder()
        vault_key = params.get("vaultKey")
        if not isinstance(vault_key, str) or not vault_key:
            raise RpcError(BAD_REQUEST, "open needs a vaultKey.")
        # A path separator in the key would let a caller write the index outside the
        # data dir. The key is an FNV-1a hex string; anything else is refused.
        if not all(ch in "0123456789abcdefABCDEF" for ch in vault_key) or len(vault_key) > 64:
            raise RpcError(BAD_REQUEST, "vaultKey must be a hex string.")

        wanted_dim = params.get("dim")
        if isinstance(wanted_dim, int) and not isinstance(wanted_dim, bool) and wanted_dim != embedder.dim:
            raise RpcError(
                UNSUPPORTED,
                f"The client expects {wanted_dim}-dim vectors and this engine "
                f"({embedder.engine} / {embedder.model}) produces {embedder.dim}. Rebuild the index.",
            )

        if self.index is not None:
            self.index.close()
            self.index = None

        directory = assets.index_dir(self.data_root, vault_key)
        index = ChunkIndex(directory, embedder.dim, embedder.engine, embedder.model)
        self.index = index
        self.vault_key = vault_key
        return {
            "chunks": index.total_chunks(),
            "notes": index.total_notes(),
            "created": bool(index.created),
        }

    def _upsert(self, request_id: int, params: dict[str, Any]) -> Any:
        index = self._require_index()
        embedder = self._require_embedder()

        ns = _require_ns(params)
        note = params.get("note")
        if not isinstance(note, str) or not note:
            raise RpcError(BAD_REQUEST, "upsert needs a note path.")
        mtime = params.get("mtime")
        if not isinstance(mtime, int) or isinstance(mtime, bool):
            raise RpcError(BAD_REQUEST, "upsert needs an integer mtime.")

        raw = params.get("chunks")
        if not isinstance(raw, list):
            raise RpcError(BAD_REQUEST, "upsert needs a chunks array.")
        chunks: list[dict[str, Any]] = []
        for item in raw:
            if not isinstance(item, dict):
                raise RpcError(BAD_REQUEST, "Every chunk must be an object.")
            key = item.get("key")
            ord_ = item.get("ord")
            text = item.get("text")
            if not isinstance(key, str) or not key:
                raise RpcError(BAD_REQUEST, "Every chunk needs a key.")
            if not isinstance(ord_, int) or isinstance(ord_, bool) or ord_ < 0:
                raise RpcError(BAD_REQUEST, "Every chunk needs a non-negative integer ord.")
            if not isinstance(text, str):
                raise RpcError(BAD_REQUEST, "Every chunk needs text.")
            chunks.append(
                {
                    "key": key,
                    "ord": ord_,
                    "text": text,
                    "heading": str(item.get("heading", "")),
                }
            )

        return index.upsert(
            ns=ns,
            note=note,
            mtime=mtime,
            chunks=chunks,
            embed=embedder.encode,
            should_cancel=self._checker(request_id),
            on_progress=lambda done, total: self.writer.progress(request_id, done, total),
            batch_size=EMBED_BATCH,
        )

    def _delete(self, _request_id: int, params: dict[str, Any]) -> Any:
        index = self._require_index()
        ns = _require_ns(params)
        notes = params.get("notes")
        if not isinstance(notes, list) or any(not isinstance(n, str) for n in notes):
            raise RpcError(BAD_REQUEST, "delete needs an array of note paths.")
        return {"removed": index.delete(ns, notes)}

    def _rename(self, _request_id: int, params: dict[str, Any]) -> Any:
        index = self._require_index()
        ns = _require_ns(params)
        source = params.get("from")
        target = params.get("to")
        if not isinstance(source, str) or not source or not isinstance(target, str) or not target:
            raise RpcError(BAD_REQUEST, "rename needs from and to.")
        return {"ok": True, "moved": index.rename(ns, source, target)}

    def _query(self, request_id: int, params: dict[str, Any]) -> Any:
        index = self._require_index()
        embedder = self._require_embedder()
        ns = _require_ns(params)

        texts = params.get("texts")
        if not isinstance(texts, list) or any(not isinstance(t, str) for t in texts):
            raise RpcError(BAD_REQUEST, "query needs an array of texts.")
        if not texts:
            return {"results": []}

        k = params.get("k", DEFAULT_K)
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            k = DEFAULT_K
        min_score = params.get("minScore", DEFAULT_MIN_SCORE)
        if not isinstance(min_score, (int, float)) or isinstance(min_score, bool):
            min_score = DEFAULT_MIN_SCORE

        exclude = params.get("exclude", [])
        if not isinstance(exclude, list) or any(not isinstance(e, str) for e in exclude):
            raise RpcError(BAD_REQUEST, "exclude must be an array of note paths.")

        newer_than = params.get("newerThan")
        if newer_than is not None and (not isinstance(newer_than, int) or isinstance(newer_than, bool)):
            raise RpcError(BAD_REQUEST, "newerThan must be an integer epoch-ms.")

        self._checker(request_id)()
        vectors = embedder.encode(texts)
        self._checker(request_id)()

        hit_lists = index.query(
            ns=ns,
            vectors=vectors,
            k=k,
            min_score=float(min_score),
            exclude=exclude,
            newer_than=newer_than,
        )
        return {"results": [{"i": i, "hits": hits} for i, hits in enumerate(hit_lists)]}

    def _stats(self, _request_id: int, _params: dict[str, Any]) -> Any:
        index = self._require_index()
        return {
            "ns": index.counts(),
            "deadRows": index.dead_rows(),
            "bytes": index.bytes_on_disk(),
        }

    def _embed(self, request_id: int, params: dict[str, Any]) -> Any:
        embedder = self._require_embedder()
        texts = params.get("texts")
        if not isinstance(texts, list) or any(not isinstance(t, str) for t in texts):
            raise RpcError(BAD_REQUEST, "embed needs an array of texts.")

        vectors = np.zeros((0, embedder.dim), dtype=np.float32)
        if texts:
            self._checker(request_id)()
            vectors = embedder.encode(texts)

        # base64 of float32 LE, row-major. JSON-encoding 384 decimal floats per chunk is
        # ~4x the bytes and dominates CPU at 100k chunks.
        packed = np.ascontiguousarray(vectors, dtype="<f4").tobytes()
        return {
            "dim": embedder.dim,
            "n": int(vectors.shape[0]),
            "vectors": base64.b64encode(packed).decode("ascii"),
        }

    def _shutdown(self, _request_id: int, _params: dict[str, Any]) -> Any:
        if self.index is not None:
            self.index.flush()
        return {"ok": True}


def _require_ns(params: dict[str, Any]) -> str:
    ns = params.get("ns")
    if ns not in ("notes", "questions"):
        raise RpcError(BAD_REQUEST, 'ns must be "notes" or "questions".')
    return str(ns)


def decode_vectors(encoded: str, n: int, dim: int) -> np.ndarray:
    """The inverse of what ``embed`` packs. For tests and for any non-JS client."""
    raw = base64.b64decode(encoded)
    return np.frombuffer(raw, dtype="<f4").reshape(n, dim)


__all__ = ["Server", "decode_vectors", "EMBED_BATCH"]
