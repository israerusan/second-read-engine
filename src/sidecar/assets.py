"""Where the bundled model lives, and where the index lives.

Two path problems, both of which have exactly one right answer:

**Assets.** The model weights are BUNDLED at build time (``--add-data`` via
``sidecar.spec``) and never downloaded at runtime — a runtime download would mean
the engine touches the network, which is the one thing this program promises it
never does. Under PyInstaller onedir the datas land next to the executable and
``sys._MEIPASS`` points at them; from source they sit in ``assets/`` at the repo
root.

**Index.** DESIGN 7.1: the index goes in per-user app data, NOT in the vault.
``.obsidian/plugins/**`` is replicated by Obsidian Sync / Dropbox / iCloud, and a
100 MB index would sync to the user's phone; and "a note-taking app wrote an
executable into a documents folder" is the EDR escalation pattern. We compute the
app-data path ourselves rather than trusting ``cwd``, because the parent spawns us
with ``cwd: engineDir`` and a cwd is not a contract.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

#: The app-data directory name shared with the plugin side (DESIGN 7.1).
APP_DIR_NAME = "second-read-engine"

MODEL_ONNX = "model.onnx"
TOKENIZER_JSON = "tokenizer.json"
POTION_WEIGHTS = "potion.safetensors"
POTION_TOKENIZER = "potion-tokenizer.json"


def asset_dir() -> Path:
    """The directory holding the bundled model files.

    Frozen: ``sys._MEIPASS`` (set for both onedir and onefile; onedir points it at
    ``_internal/``). From source: ``<repo>/assets``.
    """
    if getattr(sys, "frozen", False):
        base = getattr(sys, "_MEIPASS", None) or os.path.dirname(sys.executable)
        return Path(base) / "assets"
    return Path(__file__).resolve().parents[2] / "assets"


def data_dir() -> Path:
    """The per-user app-data root: indexes and logs. Never inside the vault."""
    override = os.environ.get("SECOND_READ_ENGINE_DATA")
    if override:
        return Path(override)

    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = str(Path.home() / "Library" / "Application Support")
    else:
        base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / APP_DIR_NAME


def index_dir(data_root: Path, vault_key: str) -> Path:
    """``<data>/index/<vaultKey>/`` — one index per vault, keyed by the plugin's FNV hash."""
    return Path(data_root) / "index" / vault_key
