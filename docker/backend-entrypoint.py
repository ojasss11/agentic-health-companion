"""Refresh storage modules when a volume is mounted over ``storage/``.

The named volume keeps ``health_companion.db``. Python modules shipped in the
image are copied back on start so the mount does not hide ``storage.history``.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

_SEED = Path("/opt/storage-seed")
_STORAGE = Path("/app/storage")
_ARTIFACTS = Path("/app/ml/artifacts")


def _refresh_storage_package() -> None:
    """Copy image ``*.py`` files onto the storage directory."""
    if not _SEED.is_dir():
        return
    _STORAGE.mkdir(parents=True, exist_ok=True)
    for source in _SEED.iterdir():
        if source.suffix != ".py":
            continue
        shutil.copy2(source, _STORAGE / source.name)


def main() -> None:
    """Prepare writable paths, then replace this process with the command."""
    _refresh_storage_package()
    _ARTIFACTS.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) < 2:
        raise SystemExit("backend entrypoint requires a command")
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
