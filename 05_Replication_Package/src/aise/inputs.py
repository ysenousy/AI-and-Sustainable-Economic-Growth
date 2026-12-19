"""Analysis inputs: the data version (data/metadata/data_version.csv) and the typed analysis panel.

The data version records the SHA-256 of the three processed panels and of the 112 raw Eurostat files behind them (the
108 member-state files read by `aise build-panel` and the four EU27_2020 reference files). Every analysis command first
checks that these files are present and unchanged, so that all results refer to the same data (version v1). The panel is
then read with numeric columns parsed; missing values stay missing (None) and are never replaced by zero.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from aise.config import ProjectConfig

VERSION_MANIFEST = Path("data") / "metadata" / "data_version.csv"
PANEL_FILE = "eu_ai_economic_panel.csv"
CHECKED_TYPES = ("processed_file", "raw_file")


class InputError(Exception):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_inputs(config: ProjectConfig, version_id: str | None = None) -> list[dict]:
    """Check every recorded file of the data version against its SHA-256; return the version's rows.

    Raises InputError if a file is missing or differs, for example after rebuilding the panel from different raw files.
    """
    path = config.root / VERSION_MANIFEST
    if not path.is_file():
        raise InputError(f"{VERSION_MANIFEST.as_posix()} is missing")
    versions = read_csv(path)
    chosen = version_id or versions[-1]["version_id"]
    rows = [r for r in versions if r["version_id"] == chosen]
    if not rows:
        raise InputError(f"Data version {chosen} is not in {VERSION_MANIFEST.as_posix()}")
    problems = []
    for row in rows:
        if row["item_type"] not in CHECKED_TYPES:
            continue
        target = config.root / row["item"]
        if not target.is_file():
            problems.append(f"{row['item']} missing")
        elif sha256_file(target) != row["sha256"]:
            problems.append(f"{row['item']} changed")
    if problems:
        hint = " (run `aise build-panel` first)" if any("data/processed" in p for p in problems) else ""
        raise InputError(f"Inputs differ from data version {chosen}{hint}: " + "; ".join(problems[:10]))
    return rows


NUMERIC_SUFFIXES = ("_meur", "_ths", "_eur", "_pct", "_pp", "_years", "_from_wave")
NUMERIC_EXACT = ("ghg_t",)


def is_numeric_column(name: str) -> bool:
    return (name.startswith("dln_") and not name.endswith("_flags")) or name.endswith(NUMERIC_SUFFIXES) or name in NUMERIC_EXACT


def typed(row: dict[str, str]) -> dict:
    out: dict = {}
    for key, value in row.items():
        if key == "year":
            out[key] = int(value)
        elif is_numeric_column(key):
            out[key] = None if value == "" else float(value)
        else:
            out[key] = value
    return out


def load_sample(config: ProjectConfig, sample: str = "main") -> list[dict]:
    """Rows of the merged panel whose candidate samples include `sample`, with numbers parsed (missing = None)."""
    rows = read_csv(config.paths["data_processed"] / PANEL_FILE)
    chosen = [typed(r) for r in rows if sample in r["samples"].split()]
    if not chosen:
        raise InputError(f"No rows of sample {sample!r} in {PANEL_FILE}")
    return chosen
