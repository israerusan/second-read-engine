#!/usr/bin/env python3
"""The PyInstaller entry point. Do not delete it and point the spec at ``__main__.py``.

PyInstaller executes the script you give it as a **top-level module**, not as a package
member. Handing it ``src/sidecar/__main__.py`` directly produces a binary that dies
instantly with::

    ImportError: attempted relative import with no known parent package

...because ``from . import VERSION`` has no ``.`` to import from. Source runs and tests
are unaffected, so this only fails in the shipped artifact — which is exactly the class
of bug ``tests/test_frozen_binary.py`` exists to catch.

This module is a real, importable top-level script that pulls the package in by absolute
name, which works identically frozen and unfrozen.
"""

import sys

from sidecar.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
