# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec. Build with:  pyinstaller sidecar.spec --noconfirm --clean

ONEDIR, not onefile. This is not a preference, it is three concrete problems avoided:

  1. onefile re-extracts the whole ~100 MB archive to %TEMP%\\_MEIxxxxx on EVERY
     launch — not just the first — costing 1-3 s per spawn, and Defender re-scans the
     extracted tree each time.
  2. "an executable writes DLLs to a temp directory and executes them" is textbook
     dropper behaviour and is the single biggest Windows AV false-positive heuristic
     (pyinstaller#6754).
  3. On macOS, onedir keeps each .dylib's ad-hoc signature independently verifiable
     instead of re-extracting signed Mach-O files into a temp dir on every launch.

The user still downloads exactly one file: the zip.

upx=False is NOT optional. PyInstaller auto-uses UPX if it is on PATH; UPX-packed
onnxruntime DLLs both break and get flagged (upx#711).
"""

import os
import sys

from PyInstaller.utils.hooks import collect_dynamic_libs

# The weights are bundled, never downloaded at runtime. A missing assets/ dir means
# tools/fetch_model.py was not run, and a bundle without a model is a bundle that can
# only fail at the user's first search — so refuse to build one.
here = os.path.abspath(os.getcwd())
assets_dir = os.path.join(here, "assets")

datas = []
for required in ("model.onnx", "tokenizer.json"):
    path = os.path.join(assets_dir, required)
    if not os.path.isfile(path):
        raise SystemExit(
            f"assets/{required} is missing. Run:  python tools/fetch_model.py <target>\n"
            "The engine never downloads weights at runtime, so they must be bundled now."
        )
    datas.append((path, "assets"))

# The static fallback. CI fetches it for every target (`fetch_model.py <target> --potion`)
# and it is what makes `PotionEmbedder` reachable in a shipped artifact at all — without
# it, the escape hatch for "onnxruntime will not start on this machine" is dead code that
# no user can ever reach. Still tolerated as absent so a local `pyinstaller sidecar.spec`
# works after a bare `fetch_model.py` with no flags.
for optional in ("potion.safetensors", "potion-tokenizer.json"):
    path = os.path.join(assets_dir, optional)
    if os.path.isfile(path):
        datas.append((path, "assets"))

# The contrib hook for onnxruntime collects its native libraries, but the sibling-DLL
# failure (onnxruntime#25193: "DLL load failed importing onnxruntime_pybind11_state")
# is common enough that we ask for them explicitly too. Duplicates are de-duped.
binaries = collect_dynamic_libs("onnxruntime") + collect_dynamic_libs("tokenizers")

version_file = os.path.join(here, "tools", "version_info.txt")

a = Analysis(
    # entry.py, NOT src/sidecar/__main__.py — PyInstaller runs the given script as a
    # top-level module, so a package-relative import in it fails at runtime only.
    ["entry.py"],
    pathex=["src"],
    binaries=binaries,
    datas=datas,
    hiddenimports=["onnxruntime.capi.onnxruntime_pybind11_state"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # The network stack. This is not size-trimming, it is the "no network" promise
        # made structural: with no ssl/_ssl and no OpenSSL beside it, the shipped binary
        # cannot open a TLS connection even if a future dependency tried to. A reviewer
        # can verify it by listing the bundle rather than by reading our source.
        # (Worth ~9.3 MB: libcrypto-3 7.6 MB + libssl-3 1.5 MB + _ssl.pyd.)
        # `hashlib` keeps working — CPython falls back to its built-in _sha2/_md5/_blake2
        # when _hashlib is absent.
        "ssl",
        "_ssl",
        "_hashlib",
        "urllib.request",
        "http",
        "http.server",
        "email",
        # Stdlib we never touch.
        "tkinter",
        "unittest",
        "pydoc_data",
        "test",
        "lib2to3",
        # numpy's build-time and test machinery — dead weight in a frozen app.
        "numpy.f2py",
        "numpy.distutils",
        "numpy.testing",
        # Never present, but naming them makes the "no HTTP server, ever" promise
        # enforceable: if someone adds fastapi, the build breaks instead of quietly
        # growing 20 MB and opening a port.
        "fastapi",
        "uvicorn",
        "starlette",
        "pydantic",
        # And the one that would double the artifact.
        "torch",
        "transformers",
        "PIL",
        "matplotlib",
        "scipy",
        "pandas",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="embed-sidecar",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,  # not optional
    console=True,  # we need the stdio handles; the PARENT passes windowsHide: true
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    version=version_file if (sys.platform == "win32" and os.path.isfile(version_file)) else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,  # not optional
    upx_exclude=[],
    name="embed-sidecar",
)
