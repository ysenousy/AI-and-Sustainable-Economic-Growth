"""Directory handling. Functions here create missing directories and never delete or overwrite anything."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path


def ensure_directories(paths: Iterable[Path]) -> list[Path]:
    """Create each missing directory (with parents) and return the ones created.

    Existing directories and their contents are left untouched. A file occupying a
    directory path is an error, not something to replace.
    """
    created: list[Path] = []
    for path in paths:
        if path.exists() and not path.is_dir():
            raise FileExistsError(f"{path} exists and is not a directory; refusing to replace it")
        if not path.exists():
            path.mkdir(parents=True)
            created.append(path)
    return created


def missing_directories(paths: Iterable[Path]) -> list[Path]:
    """Return the paths that are not existing directories, in the order given."""
    return [path for path in paths if not path.is_dir()]
