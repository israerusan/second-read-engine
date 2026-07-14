"""The three independent ways this process dies. A zombie must not be possible.

DESIGN 6.6 names all three, and they are independent on purpose — each one covers a
failure the others cannot see:

  1. **stdin EOF.** The normal path, and the one that survives an Obsidian *crash*:
     the OS closes our stdin when the parent dies, our read loop ends, we exit(0).
     This needs no cooperation from anyone.
  2. **``--parent-pid`` watchdog.** Covers the case where stdin somehow stays open —
     a detached/orphaned spawn, a hung pipe. We poll the parent every 5 s and leave
     when it is gone.
  3. **``--idle-exit``.** Covers the case where the parent is alive but has stopped
     caring: no request for 10 minutes and we free ~150 MB of RSS. Cold start is
     0.4-0.8 s, so the parent transparently respawns us on the next call.

All three call ``os._exit``, not ``sys.exit``: a ``SystemExit`` raised on a daemon
thread does not stop the process, and we may be sitting inside a blocking
``stdin.readline()`` that no exception is going to interrupt.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Callable

POLL_SECONDS = 5.0


def parent_is_alive(pid: int) -> bool:
    """Is the process that spawned us still there?

    PID reuse is theoretically possible and practically irrelevant here: the worst
    case is that we live a few minutes too long and then idle-exit anyway.
    """
    if pid <= 0:
        return True

    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        SYNCHRONIZE = 0x00100000
        WAIT_OBJECT_0 = 0x0
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        handle = kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
        if not handle:
            return False
        try:
            # A signaled process handle means the process has exited.
            return kernel32.WaitForSingleObject(handle, 0) != WAIT_OBJECT_0
        finally:
            kernel32.CloseHandle(handle)

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # It exists; we merely may not signal it.
        return True
    return True


class Watchdog:
    """One daemon thread that owns both the parent check and the idle timer.

    ``idle`` means *nobody has asked us for anything*, and it is emphatically NOT "the
    pipe went quiet". Those came apart on the one path that matters most: the first index
    of a large vault. The client pipelines every frame into the pipe, the reader drains it
    in milliseconds, and the worker then grinds for ~800 s — during which the pipe is
    silent. With the idle clock touched only by the reader, ``--idle-exit 600`` fired at
    t=600 s *mid-embed*: every outstanding request died unanswered, the parent saw a dead
    pipe, and the user's first index simply never finished, with no error anywhere.

    So the idle branch asks ``is_busy()`` — is there a request queued or running? — and
    refuses to leave while there is work in the building.
    """

    def __init__(
        self,
        parent_pid: int,
        idle_exit_seconds: float,
        on_exit: Callable[[str], None] | None = None,
        is_busy: Callable[[], bool] | None = None,
        exit_process: Callable[[], None] | None = None,
        poll_seconds: float = POLL_SECONDS,
    ) -> None:
        self.parent_pid = int(parent_pid)
        self.idle_exit_seconds = float(idle_exit_seconds)
        self.poll_seconds = float(poll_seconds)
        self._on_exit = on_exit
        self._is_busy = is_busy
        # Injectable so a test can watch the watchdog decide to leave without taking
        # pytest down with it. In production this is os._exit, and it must be: a
        # SystemExit raised on a daemon thread does not stop the process, and we may be
        # sitting inside a blocking stdin.readline() that no exception will interrupt.
        self._exit_process = exit_process if exit_process is not None else (lambda: os._exit(0))
        self._last_activity = time.monotonic()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def touch(self) -> None:
        """Called when a request arrives AND while the worker is working on one."""
        with self._lock:
            self._last_activity = time.monotonic()

    def idle_seconds(self) -> float:
        with self._lock:
            return time.monotonic() - self._last_activity

    def busy(self) -> bool:
        if self._is_busy is None:
            return False
        try:
            return bool(self._is_busy())
        except Exception:  # noqa: BLE001 — a broken predicate must not strand the process
            return False

    def start(self) -> None:
        if self.parent_pid <= 0 and self.idle_exit_seconds <= 0:
            return
        self._thread = threading.Thread(target=self._run, name="watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(self.poll_seconds):
            if self.parent_pid > 0 and not parent_is_alive(self.parent_pid):
                self._leave(f"parent process {self.parent_pid} is gone")
                return
            if 0 < self.idle_exit_seconds <= self.idle_seconds() and not self.busy():
                self._leave(f"idle for {self.idle_exit_seconds:.0f}s")
                return

    def _leave(self, reason: str) -> None:
        if self._on_exit is not None:
            try:
                self._on_exit(reason)
            except Exception:  # noqa: BLE001 — nothing may prevent the exit
                pass
        self._exit_process()
