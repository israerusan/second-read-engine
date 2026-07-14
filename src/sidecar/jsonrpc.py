"""Newline-delimited JSON-RPC framing over stdin/stdout (DESIGN 6.1).

Deliberately NOT HTTP. A loopback listener is authenticated by nothing, trips
third-party firewall/EDR prompts on any ``listen()``, and would need bearer
tokens plus Origin/Host checks that stdio makes structurally impossible to get
wrong. There is no socket in this program and no code here that could open one.

Frames — one JSON object per line, UTF-8, ``\\n``-terminated:

    request       {"id":<int>,"method":<str>,"params":{...}}
    response      {"id":<int>,"result":{...}} | {"id":<int>,"error":{"code":..,"message":..}}
    notification  {"method":"progress","params":{"for":7,"done":120,"total":900}}   # no "id"

The two invariants that cost a day each if missed:

  * stdout and stdin are put in BINARY mode on Windows. Otherwise the CRT
    translates ``\\n`` to ``\\r\\n`` on the way out and every frame the client reads
    is corrupt.
  * NOTHING may ever be written to stdout except a frame. One stray ``print()``
    desynchronizes the stream permanently, so all logging goes to stderr via
    :func:`log`.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from typing import Any, BinaryIO

# DESIGN 6.1 — the complete error vocabulary. The client (shared/engine/protocol.mjs)
# switches on exactly these and nothing else.
BAD_REQUEST = "BAD_REQUEST"
NOT_OPEN = "NOT_OPEN"
MODEL_ERROR = "MODEL_ERROR"
IO_ERROR = "IO_ERROR"
CANCELLED = "CANCELLED"
UNSUPPORTED = "UNSUPPORTED"

ERROR_CODES = (BAD_REQUEST, NOT_OPEN, MODEL_ERROR, IO_ERROR, CANCELLED, UNSUPPORTED)


class RpcError(Exception):
    """A failure that is a *response*, not a crash. Carries one of ``ERROR_CODES``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def to_frame(self, request_id: int) -> dict[str, Any]:
        return {"id": request_id, "error": {"code": self.code, "message": self.message}}


class Cancelled(RpcError):
    """The client superseded this request with ``cancel``."""

    def __init__(self, message: str = "Superseded.") -> None:
        super().__init__(CANCELLED, message)


def use_binary_stdio() -> None:
    """Stop the Windows CRT rewriting ``\\n`` as ``\\r\\n`` in our frames."""
    if os.name == "nt":
        import msvcrt

        msvcrt.setmode(sys.stdout.fileno(), os.O_BINARY)
        msvcrt.setmode(sys.stdin.fileno(), os.O_BINARY)


def log(message: str) -> None:
    """Diagnostics. stderr ONLY — the parent drains it into a ring buffer."""
    try:
        sys.stderr.write(message.rstrip("\n") + "\n")
        sys.stderr.flush()
    except Exception:  # noqa: BLE001 — a broken stderr must never kill the RPC loop
        pass


class FrameWriter:
    """The single writer to stdout.

    Every frame goes through one lock: the reader thread answers ``cancel``
    inline while the worker thread is mid-``upsert``, and two interleaved
    ``write()`` calls would splice two JSON objects into one unparseable line.
    """

    def __init__(self, stream: BinaryIO | None = None) -> None:
        self._stream = stream if stream is not None else sys.stdout.buffer
        self._lock = threading.Lock()

    def send(self, message: dict[str, Any]) -> None:
        line = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
        with self._lock:
            self._stream.write(line)
            self._stream.flush()

    def result(self, request_id: int, result: Any) -> None:
        self.send({"id": request_id, "result": result})

    def error(self, request_id: int, code: str, message: str) -> None:
        self.send({"id": request_id, "error": {"code": code, "message": message}})

    def progress(self, for_id: int, done: int, total: int) -> None:
        self.send({"method": "progress", "params": {"for": for_id, "done": done, "total": total}})


def parse_request(line: bytes) -> tuple[int, str, dict[str, Any]]:
    """Decode one request frame, or raise :class:`RpcError` with ``BAD_REQUEST``.

    ``id`` must be present and an int: without it we have nowhere to send the
    error, so a frame that fails this check is reported against id 0 and the
    client's router drops it as unmatched. That is the correct outcome — the
    alternative is guessing which request the client meant.
    """
    try:
        message = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RpcError(BAD_REQUEST, f"Not JSON: {exc}") from exc

    if not isinstance(message, dict):
        raise RpcError(BAD_REQUEST, "A frame must be a JSON object.")

    request_id = message.get("id")
    if not isinstance(request_id, int) or isinstance(request_id, bool):
        raise RpcError(BAD_REQUEST, "A request needs an integer id.")

    method = message.get("method")
    if not isinstance(method, str) or not method:
        raise RpcError(BAD_REQUEST, "A request needs a method name.")

    params = message.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise RpcError(BAD_REQUEST, "params must be an object.")

    return request_id, method, params
