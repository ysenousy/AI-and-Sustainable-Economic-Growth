"""`aise sbs-frame`: enterprise counts behind the AI survey shares (structural business statistics; descriptive only).

Eurostat structural business statistics `sbs_sc_ovw`, indicator ENT_NR (number of enterprises), by size class (persons
employed) and NACE Rev. 2 activity, EU-27, 2021-2024. The counts describe the enterprise population behind the AI survey
shares by country x industry group x year. They are frame counts, not survey sample sizes; they are not used to weight,
correct or re-estimate anything.

The three saved API responses in data/raw/sbs/ (retrieved on 16 December 2026; URLs and SHA-256 in data/raw/sbs/manifest.csv)
are read offline:
1. probe_size_classes.json (geo DE, 2023, C10, all size classes) shows the size-class codes; enterprises with 10 or more
   persons employed are formed from a direct class or from classes that add up exactly to it;
2. probe_activities.json (geo DE, 2023, one size class, all activities) shows which activity codes are published; each of the
   twelve industry groups must be published as one code or as non-overlapping codes that exactly cover its divisions;
3. frame_counts.json holds the counts for every member state, activity code, size class and year.
Outputs: results/tables/sbs_frame_counts.csv and sbs_frame_summary.csv (the summary describes the S1 units, read from
results/tables/robustness_model_samples.csv).
"""

from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

from data_collection.jsonstat import parse

RAW = Path("data") / "raw" / "sbs"
TABLES = Path("results") / "tables"
YEARS = ("2021", "2022", "2023", "2024")
S1_SAMPLES = Path("results") / "tables" / "robustness_model_samples.csv"
SMALL = (100, 500)  # frame sizes below which a country x group is counted as small (descriptive cut-offs)


class FrameError(Exception):
    pass


EU27 = ("AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "EL", "ES", "FI", "FR", "HR", "HU", "IE", "IT", "LT", "LU",
        "LV", "MT", "NL", "PL", "PT", "RO", "SE", "SI", "SK")

PROJECT_GROUPS = ("C10-C18", "C19-C23", "C24_C25", "C26-C33", "D_E", "F", "G", "H", "I", "J", "M", "N")

# NACE Rev. 2 divisions (2-digit) of each section and of each project group. A group can be formed in a country
# if it is published as one code or as a set of non-overlapping published codes whose divisions add up to exactly
# the group's divisions (valid only for additive series such as euro, terajoules or enterprise counts; for
# percentages only countries_exact_code is meaningful). Used only to count; no value is summed here.
SECTION_DIVISIONS = {
    "C": tuple(range(10, 34)), "D": (35,), "E": tuple(range(36, 40)), "F": tuple(range(41, 44)),
    "G": tuple(range(45, 48)), "H": tuple(range(49, 54)), "I": (55, 56), "J": tuple(range(58, 64)),
    "M": tuple(range(69, 76)), "N": tuple(range(77, 83)),
}
GROUP_DIVISIONS = {
    "C10-C18": frozenset(range(10, 19)), "C19-C23": frozenset(range(19, 24)), "C24_C25": frozenset((24, 25)),
    "C26-C33": frozenset(range(26, 34)), "D_E": frozenset(range(35, 40)),
    **{g: frozenset(SECTION_DIVISIONS[g]) for g in ("F", "G", "H", "I", "J", "M", "N")},
}
_DIVISION_TOKEN = re.compile(r"^([A-U])(\d{2})(?:-([A-U])(\d{2}))?$")


def nace_divisions(code: str) -> frozenset[int] | None:
    """Divisions covered by a NACE Rev. 2 code such as F, D_E, C10-C12, C31_C32 or E37-E39; None for codes
    that are not whole divisions or sections of the project's scope (totals, 3- and 4-digit codes, other sections)."""
    divisions: set[int] = set()
    for token in code.split("_"):
        match = _DIVISION_TOKEN.match(token)
        if match:
            first, last = int(match.group(2)), int(match.group(4) or match.group(2))
            if last < first:
                return None
            divisions.update(range(first, last + 1))
        elif token in SECTION_DIVISIONS:
            divisions.update(SECTION_DIVISIONS[token])
        else:
            return None
    return frozenset(divisions)


def can_form(group: str, codes: set[str]) -> bool:
    """True if the published codes contain the group, or non-overlapping codes that exactly cover its divisions."""
    target = GROUP_DIVISIONS[group]
    parts = {d for d in (nace_divisions(c) for c in codes) if d and d <= target}

    def cover(remaining: frozenset[int]) -> bool:
        if not remaining:
            return True
        first = min(remaining)
        return any(cover(remaining - part) for part in parts if first in part and part <= remaining)

    return cover(target)


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r)) if rows else ["empty"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)



def size_class_plan(codes: dict[str, str]) -> dict:
    """Decide how 'enterprises with 10 or more persons employed' is formed from the published size classes."""
    labels = {c: l.lower() for c, l in codes.items()}
    if "GE10" in codes:
        persons = "person" in labels["GE10"]
        return {"ok": persons, "direct": "GE10", "parts": (), "note": "direct class 'GE10'" if persons else "size classes not in persons employed"}
    parts = tuple(c for c in ("10-19", "20-49", "50-249", "GE250") if c in codes)
    persons = all("person" in labels[c] for c in parts)
    if len(parts) == 4:
        return {"ok": persons, "direct": "", "parts": parts, "note": "sum of 10-19, 20-49, 50-249 and GE250" if persons else "size classes not in persons employed"}
    return {"ok": False, "direct": "", "parts": parts, "note": f"no complete set of classes for 10 or more; published: {' '.join(sorted(codes))}"}


def exact_cover(target: frozenset[int], candidates: dict[str, frozenset[int]]) -> list[str]:
    """A non-overlapping set of candidate codes whose divisions equal `target`, preferring the fewest codes (largest first);
    empty if none exists. Summing an exact cover counts each enterprise once."""
    ordered = sorted(candidates, key=lambda c: (-len(candidates[c]), c))

    def cover(remaining: frozenset[int]) -> list[str] | None:
        if not remaining:
            return []
        first = min(remaining)
        for code in ordered:
            part = candidates[code]
            if first in part and part <= remaining:
                rest = cover(remaining - part)
                if rest is not None:
                    return [code] + rest
        return None

    return cover(target) or []


def needed_codes(published: set[str]) -> dict[str, list[str]]:
    """For each project group: the exact code if published, else the smallest set of published codes that exactly cover its
    divisions without overlap (for example sections D and E for D_E; the nine divisions for C10-C18)."""
    out = {}
    for group in PROJECT_GROUPS:
        if group in published:
            out[group] = [group]
            continue
        target = GROUP_DIVISIONS[group]
        candidates = {c: d for c in published if (d := nace_divisions(c)) and d <= target}
        parts = exact_cover(target, candidates)
        assert not parts or can_form(group, set(parts))
        out[group] = parts
    return out


def frame_counts(doc, plan: dict, codes_by_group: dict[str, list[str]]) -> list[dict]:
    """Country x group x year counts of enterprises with 10+ persons employed; flags of every part are carried."""
    dims = doc.dimension_ids
    values: dict[tuple[str, str, str, str], tuple[float | None, str]] = {}
    for obs in doc.observations():
        c = dict(zip(dims, obs.coords))
        values[(c["geo"], c["nace_r2"], c["size_emp"], c["time"])] = (obs.value, obs.status or "")
    classes = (plan["direct"],) if plan["direct"] else plan["parts"]
    rows = []
    for geo in EU27:
        for group, codes in codes_by_group.items():
            for year in YEARS:
                total, flags, missing, parts_used = 0.0, set(), [], []
                for code in codes:
                    for size in classes:
                        v, f = values.get((geo, code, size, year), (None, ""))
                        if v is None:
                            missing.append(f"{code}/{size}")
                        else:
                            total += v
                            parts_used.append(f"{code}/{size}")
                        if f:
                            flags.add(f)
                complete = bool(codes) and not missing
                rows.append({"country": geo, "group": group, "time": year, "codes": " ".join(codes) or "group not formable",
                             "size_classes": " ".join(classes), "enterprises_10plus": int(round(total)) if complete else None,
                             "complete": complete, "missing_parts": " ".join(missing), "flags": " ".join(sorted(flags)),
                             "note": "frame count (active enterprises in the reference year), not a survey sample size"})
    return rows


def s1_units(root: Path) -> set[tuple[str, str]]:
    path = root / S1_SAMPLES
    if not path.exists():
        return set()
    with path.open(encoding="utf-8", newline="") as handle:
        return {(r["country"], r["industry"]) for r in csv.DictReader(handle) if r["spec_id"] == "S1"}


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    pos = q * (len(sorted_values) - 1)
    lo, hi = int(pos), min(int(pos) + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def summary(rows: list[dict], units: set[tuple[str, str]]) -> list[dict]:
    """Distribution of frame sizes for the S1 units, by group and in total, for each year."""
    out = []
    for year in YEARS:
        for group in list(PROJECT_GROUPS) + ["all groups"]:
            sel = [r for r in rows if r["time"] == year and (r["country"], r["group"]) in units and (group == "all groups" or r["group"] == group)]
            vals = sorted(r["enterprises_10plus"] for r in sel if r["enterprises_10plus"] is not None)
            flagged = sum(1 for r in sel if r["flags"] and r["enterprises_10plus"] is not None)
            row = {"time": year, "group": group, "s1_units": len(sel), "with_count": len(vals), "without_count": len(sel) - len(vals),
                   "flagged": flagged, "min": vals[0] if vals else None, "p10": _quantile(vals, 0.10) if vals else None,
                   "median": _quantile(vals, 0.5) if vals else None, "p90": _quantile(vals, 0.90) if vals else None,
                   "max": vals[-1] if vals else None}
            for cut in SMALL:
                row[f"below_{cut}"] = sum(v < cut for v in vals)
            row["smallest_units"] = " ".join(f"{r['country']}:{r['enterprises_10plus']}" for r in sorted(
                (r for r in sel if r["enterprises_10plus"] is not None), key=lambda r: r["enterprises_10plus"])[:3])
            out.append(row)
    return out


def _load(root: Path, name: str, recorded: dict[str, str]):
    raw = (root / RAW / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != recorded[name]:
        raise FrameError(f"{RAW.as_posix()}/{name} differs from its recorded SHA-256")
    return parse(raw)


def run_sbs_frame(root: Path) -> dict:
    with (root / RAW / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        recorded = {r["file"]: r["sha256"] for r in csv.DictReader(handle)}
    doc1 = _load(root, "probe_size_classes.json", recorded)
    size_dim = next(d for d in doc1.dimensions if d.id == "size_emp")
    size_codes = {c: size_dim.labels.get(c, "") for c in size_dim.codes}
    plan = size_class_plan(size_codes)
    if not plan["ok"]:
        raise FrameError(f"size classes do not form 'enterprises with 10 or more persons employed': {plan['note']}")
    doc2 = _load(root, "probe_activities.json", recorded)
    nace_dim = next(d for d in doc2.dimensions if d.id == "nace_r2")
    codes_by_group = needed_codes(set(nace_dim.codes))
    if not all(codes_by_group.values()):
        raise FrameError("groups not formable from the published activity codes: "
                         + " ".join(g for g, c in codes_by_group.items() if not c))
    rows = frame_counts(_load(root, "frame_counts.json", recorded), plan, codes_by_group)
    units = s1_units(root)
    if not units:
        raise FrameError(f"{S1_SAMPLES.as_posix()} is missing; run `aise robustness` first")
    summary_rows = summary(rows, units)
    _write(root / TABLES / "sbs_frame_counts.csv", rows)
    _write(root / TABLES / "sbs_frame_summary.csv", summary_rows)
    return {"rows": len(rows), "complete": sum(r["complete"] for r in rows), "s1_units": len(units),
            "outputs": [(TABLES / "sbs_frame_counts.csv").as_posix(), (TABLES / "sbs_frame_summary.csv").as_posix()]}
