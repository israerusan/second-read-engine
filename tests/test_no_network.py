"""The README says "it opens no network connections, and contains no code that could".

That is the single most important claim this project makes to a user, and it is the kind
of claim that decays: someone adds a convenience "check for updates", or pulls in a
library that imports `requests` transitively, and the sentence in the README quietly
becomes false. So it is a test.

Two layers, because they fail differently:

  * ``test_no_network_imports_in_source`` — static. Catches the import the moment it is
    written, in a diff, before anything is built.
  * ``test_the_frozen_bundle_contains_no_tls_stack`` — the shipped artifact. Catches the
    case where a *dependency* drags OpenSSL back in without any of our source changing.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

from .conftest import REPO

SRC = REPO / "src" / "sidecar"

#: Importing any of these would make the engine capable of talking to the network.
#: `sqlite3` is not here on purpose: `sqlite3.connect` opens a file, not a socket.
FORBIDDEN = {
    "socket",
    "ssl",
    "http",
    "urllib",
    "requests",
    "httpx",
    "aiohttp",
    "ftplib",
    "smtplib",
    "telnetlib",
    "xmlrpc",
    "webbrowser",
    "asyncio",  # not network per se, but the door to it, and we have nothing to schedule
}


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module.split(".")[0])
    return found


def test_no_network_imports_in_source():
    """No module under src/sidecar may import anything that can reach the network."""
    offenders: dict[str, set[str]] = {}
    for path in sorted(SRC.rglob("*.py")):
        bad = _imported_modules(path) & FORBIDDEN
        if bad:
            offenders[path.name] = bad

    assert not offenders, (
        f"the engine promises it cannot reach the network, but {offenders} says otherwise. "
        "If this is deliberate, the README's 'No network. At all.' section is now a lie "
        "and must change with it."
    )


def test_the_entry_point_takes_no_url_or_host_arguments():
    """No --host, no --port, no --url. There is one transport and it is a pipe."""
    from sidecar.__main__ import build_parser

    options = {action.dest for action in build_parser()._actions}
    assert not (options & {"host", "port", "url", "listen", "bind", "endpoint"})
    assert "stdio" in options


EXE_DIR = REPO / "dist" / "embed-sidecar"


@pytest.mark.skipif(not EXE_DIR.is_dir(), reason="no frozen build to inspect")
def test_the_frozen_bundle_contains_no_tls_stack():
    """The shipped bytes cannot open an HTTPS connection, because OpenSSL is not in them.

    This is the version of the promise a *user* can check: unzip the release and look. It
    also catches the regression our source-level test cannot — a dependency pulling the
    TLS stack back into the bundle without a single line of our code changing.
    """
    names = [p.name.lower() for p in EXE_DIR.rglob("*") if p.is_file()]
    tls = [n for n in names if "libssl" in n or "libcrypto" in n or n.startswith("_ssl.")]
    assert not tls, f"the TLS stack is back in the bundle: {tls}. sidecar.spec excludes it."
