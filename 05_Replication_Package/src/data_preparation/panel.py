"""Merge the annual outcome panel with the AI survey panel at country x industry group x year.

Keys must be unique on both sides and the join one-to-one: an AI wave attaches to the outcome row of
the same calendar year label, and nothing else is filled. Matching year labels do not mean that AI
use preceded the outcome; timing is handled by explicit alignments in quality.py.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

AI_KEY_COLUMNS = ("country", "ai_group", "wave")
AI_DROP_IN_PANEL = frozenset({"country", "ai_group", "wave", "crosswalk_match", "grains", "reference_period", "release_timing"})


class MergeError(Exception):
    pass


@dataclass(frozen=True)
class Sample:
    name: str
    grain: str
    exclude_groups: frozenset[str] = frozenset()
    exclude_countries: frozenset[str] = frozenset()
    max_outcome_year: int | None = None
    description: str = ""

    def includes_unit(self, grain: str, country: str, group: str) -> bool:
        return grain == self.grain and group not in self.exclude_groups and country not in self.exclude_countries


@dataclass
class MergeReport:
    rows: list[dict] = field(default_factory=list)  # one record per grain

    def add(self, **record) -> None:
        self.rows.append(record)


def _unique(rows: list[dict], key: tuple[str, ...], what: str) -> dict[tuple, dict]:
    index: dict[tuple, dict] = {}
    duplicates = Counter()
    for row in rows:
        k = tuple(row[c] for c in key)
        if k in index:
            duplicates[k] += 1
        index[k] = row
    if duplicates:
        raise MergeError(f"{what}: {len(duplicates)} duplicate keys, e.g. {next(iter(duplicates))}")
    return index


def merge_panel(
    outcome_rows: list[dict],
    ai_rows: list[dict],
    grains: dict[str, list[str]],
    samples: list[Sample],
) -> tuple[list[dict], MergeReport]:
    _unique(outcome_rows, ("grain", "country", "group", "year"), "outcome panel")
    ai_index = _unique(ai_rows, AI_KEY_COLUMNS, "AI panel")
    waves = sorted({row["wave"] for row in ai_rows})
    report = MergeReport()
    panel: list[dict] = []
    used: Counter = Counter()

    for row in outcome_rows:
        merged = dict(row)
        ai = ai_index.get((row["country"], row["group"], row["year"])) if row["year"] in waves else None
        merged["ai_wave"] = ai is not None
        if ai is not None:
            used[(row["grain"], row["country"], row["group"], row["year"])] += 1
        for name, value in (ai or {}).items():
            if name not in AI_DROP_IN_PANEL:
                merged[name] = value
        merged["samples"] = " ".join(
            s.name for s in samples
            if s.includes_unit(row["grain"], row["country"], row["group"]) and (s.max_outcome_year is None or row["year"] <= s.max_outcome_year)
        )
        panel.append(merged)

    for grain, groups in grains.items():
        expected = [(c, g, w) for (c, g, w) in ai_index if g in groups]
        matched = sum(1 for (c, g, w) in expected if used[(grain, c, g, w)] == 1)
        multiple = sum(1 for k, n in used.items() if k[0] == grain and n > 1)
        missing_groups = sorted({g for g in groups if not any(k[1] == g for k in ai_index)})
        if multiple or matched != len(expected) or missing_groups:
            raise MergeError(f"grain {grain}: {matched}/{len(expected)} AI rows matched, {multiple} matched twice, groups absent from the survey: {missing_groups}")
        grain_outcomes = sum(1 for r in outcome_rows if r["grain"] == grain)
        report.add(
            grain=grain,
            outcome_rows=grain_outcomes,
            ai_rows_for_grain_groups=len(expected),
            ai_rows_matched_one_to_one=matched,
            ai_rows_unmatched=len(expected) - matched,
            outcome_rows_in_wave_years=sum(1 for r in outcome_rows if r["grain"] == grain and r["year"] in waves),
            outcome_rows_without_ai_wave=grain_outcomes - matched,
            ai_rows_outside_grain=len(ai_rows) - len(expected),
        )
    return panel, report
