"""Entry point. ``embed-sidecar --stdio --parent-pid <pid> --idle-exit 600``.

Those are the exact flags the plugin spawns us with (DESIGN 6.6). They are all
optional so the binary is also usable by hand:

    echo '{"id":1,"method":"embed","params":{"texts":["hello world"]}}' | ./embed-sidecar

``--stdio`` is accepted and ignored: there is no other transport, and there never
will be. It exists so the spawn command reads unambiguously and so that adding a
second transport later would be an explicit, visible change rather than a silent
default flip.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import VERSION
from .jsonrpc import log, use_binary_stdio
from .server import Server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="embed-sidecar",
        description="The Second Read semantic engine: a local, offline, stdio JSON-RPC embedder.",
    )
    parser.add_argument(
        "--stdio",
        action="store_true",
        help="Speak newline-delimited JSON-RPC on stdin/stdout. The only transport.",
    )
    parser.add_argument(
        "--parent-pid",
        type=int,
        default=0,
        help="Exit when this process is gone. The watchdog against orphaning.",
    )
    parser.add_argument(
        "--idle-exit",
        type=float,
        default=0.0,
        help="Exit after this many seconds with no request. 0 disables it.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Where indexes live. Defaults to the per-user app-data directory.",
    )
    parser.add_argument("--version", action="version", version=VERSION)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # Before anything writes a byte. On Windows the CRT would otherwise turn every
    # frame's "\n" into "\r\n" and the client would read nothing but corruption.
    use_binary_stdio()

    log(f"embed-sidecar {VERSION} starting (pid {os.getpid()}).")

    server = Server(
        version=VERSION,
        parent_pid=args.parent_pid,
        idle_exit_seconds=args.idle_exit,
        data_root=Path(args.data_dir) if args.data_dir else None,
    )
    return server.run()


if __name__ == "__main__":
    sys.exit(main())
