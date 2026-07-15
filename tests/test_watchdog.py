"""``--idle-exit`` must not shoot the engine while it is working.

The failure this file exists for is the *first index of a large vault*, which is both the
longest and the most visible thing this engine ever does:

  * The client pipelines its frames — ``server.py`` designs for that explicitly, and the
    CI smoke test does exactly it. The reader thread drains 100k chunks' worth of upserts
    out of the pipe in milliseconds.
  * The worker then embeds for ~800 s at the measured 125 chunks/s.
  * ``watchdog.touch()`` was called from **one place**: the read loop. So from the
    watchdog's point of view the engine went idle in second one and stayed idle.
  * At t=600 s (``--idle-exit 600`` — the exact spawn argument in DESIGN 6.6) it called
    ``os._exit(0)`` mid-embed. Every outstanding request died unanswered, the parent saw a
    dead pipe, and the user's first index silently never finished.
"""

from __future__ import annotations

import io
import json
import threading
import time

from sidecar.jsonrpc import FrameWriter
from sidecar.server import Server
from sidecar.watchdog import Watchdog

from .conftest import FakeEmbedder
from .test_rpc import VAULT, Pipe

VERY_SHORT = 0.05


def test_the_idle_timer_does_not_fire_while_there_is_work_in_the_building():
    exits: list[str] = []
    busy = threading.Event()
    busy.set()

    watchdog = Watchdog(
        parent_pid=0,
        idle_exit_seconds=VERY_SHORT,
        on_exit=exits.append,
        is_busy=busy.is_set,
        exit_process=lambda: None,
        poll_seconds=0.01,
    )
    watchdog.start()

    # Nothing touches the clock — the pipe is silent, exactly as it is during a pipelined
    # first index — and we sit here far past the idle deadline.
    time.sleep(VERY_SHORT * 6)
    assert watchdog.idle_seconds() > VERY_SHORT, "the test itself must get past the deadline"
    assert exits == [], "the worker is still embedding; the engine must not exit"

    # Work finishes. Now the idle clock means what it says.
    busy.clear()
    deadline = time.monotonic() + 5
    while not exits and time.monotonic() < deadline:
        time.sleep(0.01)
    watchdog.stop()

    assert exits and "idle" in exits[0], "an engine that is genuinely idle must still leave"


def test_the_worker_touching_the_clock_is_what_keeps_a_long_index_alive():
    """Belt and braces: even without `is_busy`, doing work counts as activity.

    The proof requires two things at once: each gap between touches must stay UNDER the
    idle deadline (or the watchdog fires and the test is wrong about the watchdog), and
    the total run must exceed the deadline (or the test would pass even if touch() did
    nothing, because we never reached the deadline at all). That makes it inherently
    timing-sensitive, so the margins must be generous: a loaded CI runner routinely turns
    a short sleep into a much longer one, and an earlier 3x margin (touch every ~17 ms
    against a 50 ms deadline) flaked on the macOS runner with a spurious "idle for 0s".
    Here the deadline is 500 ms and touches are 50 ms apart — a 10x margin, ~450 ms of
    absolute headroom — while 15 touches span 750 ms, comfortably past the deadline. Do
    not tighten these back toward VERY_SHORT; the point is robustness, not speed."""
    idle_deadline = 0.5
    touch_gap = idle_deadline / 10
    touches = 15  # 15 * 50 ms = 750 ms of activity, past the 500 ms idle deadline

    exits: list[str] = []
    watchdog = Watchdog(
        parent_pid=0,
        idle_exit_seconds=idle_deadline,
        on_exit=exits.append,
        exit_process=lambda: None,
        poll_seconds=0.01,
    )
    watchdog.start()

    for _ in range(touches):
        watchdog.touch()
        time.sleep(touch_gap)
    assert exits == [], "touch() keeps resetting the idle clock, so a working engine never leaves"
    watchdog.stop()


class GrindingEmbedder(FakeEmbedder):
    """A worker that takes real time, like a real vault. Every batch outlives the idle deadline."""

    def encode(self, texts):  # noqa: ANN001, ANN201
        time.sleep(VERY_SHORT * 1.5)
        return super().encode(texts)


def test_a_pipelined_first_index_is_not_killed_by_the_idle_watchdog(tmp_path):
    """End to end, through a real Server: every frame arrives at once, then we grind.

    The reader drains the whole of stdin before the worker has finished the first batch, so
    the read loop's `touch()` — the only one there used to be — happens once, at t≈0. The
    idle deadline here is 50 ms and the work takes well over a second.
    """
    pipe = Pipe()
    body = [{"key": f"{i:016x}", "ord": i, "text": f"chunk number {i}", "heading": ""} for i in range(300)]
    frames = [
        {"id": 1, "method": "open", "params": {"vaultKey": VAULT}},
        {"id": 2, "method": "upsert", "params": {"ns": "notes", "note": "big.md", "mtime": 1, "chunks": body}},
        {"id": 3, "method": "query", "params": {"ns": "notes", "texts": ["chunk number 7"], "k": 1}},
    ]
    lines = b"".join(json.dumps(f).encode("utf-8") + b"\n" for f in frames)

    killed: list[int] = []
    server = Server(
        version="1.0.0",
        data_root=tmp_path,
        idle_exit_seconds=VERY_SHORT,
        stdin=io.BytesIO(lines),
        writer=FrameWriter(pipe),
        embedder_factory=GrindingEmbedder,
        exit_process=lambda: killed.append(1),
        watchdog_poll_seconds=0.01,
    )
    server.run()
    server.watchdog.stop()

    assert killed == [], "the idle watchdog killed the engine in the middle of the first index"
    assert pipe.by_id(2)["result"]["embedded"] == 300, "the upsert must finish, not die at the deadline"
    assert pipe.by_id(3)["result"]["results"][0]["hits"][0]["note"] == "big.md"
