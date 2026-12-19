"""Summarise retrieved raw responses into metadata tables under data/metadata/.

Outputs codelists, counts of observations by dimension code and year, status-flag counts and the
coverage of each required concept by geography and year. Only files recorded in the manifest are
read, after their checksums are verified. Counts only: no series is related to any other.
The `aise` command line does not call this module; the codelists in data/metadata/codelists/ were
written by it.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from aise.config import ProjectConfig

from . import jsonstat
from .collect import latest_successful, manifest_path, read_manifest, sha256_hex
from .spec import CollectionSpec


class SummaryError(RuntimeError):
    pass


@dataclass
class DatasetSummary:
    dataset: str
    dimensions: dict[str, str] = field(default_factory=dict)  # id -> label, in dataset order
    codelists: dict[str, dict[str, str]] = field(default_factory=lambda: defaultdict(dict))
    counts: Counter = field(default_factory=Counter)  # (dimension, code, time, measure) -> n
    flags: Counter = field(default_factory=Counter)
    flag_labels: dict[str, str] = field(default_factory=dict)
    files: int = 0
    bytes: int = 0
    n_values: int = 0
    n_status_only: int = 0
    updated: set[str] = field(default_factory=set)
    retrieval_ids: set[str] = field(default_factory=set)
    geos_with_values: set[str] = field(default_factory=set)
    times_with_values: set[str] = field(default_factory=set)


def _data_rows(config: ProjectConfig, datasets: list[str]) -> list[dict[str, str]]:
    latest = latest_successful(read_manifest(manifest_path(config)))
    rows = [row for row in latest.values() if row["kind"] == "data" and row["dataset"] in datasets]
    return sorted(rows, key=lambda row: (row["dataset"], row["geo"]))


def summarize(config: ProjectConfig, spec: CollectionSpec, datasets: list[str] | None = None):
    datasets = datasets or [dataset.code for dataset in spec.datasets]
    summaries = {code: DatasetSummary(code) for code in datasets}
    concepts = [concept for concept in spec.core_concepts if concept.dataset in summaries]
    coverage: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    coverage_flagged: Counter = Counter()
    rows = _data_rows(config, datasets)
    if not rows:
        raise SummaryError("No successful data retrievals recorded in the manifest")

    for row in rows:
        path = config.root / row["raw_path"]
        raw = path.read_bytes()
        if sha256_hex(raw) != row["sha256"]:
            raise SummaryError(f"Checksum mismatch for {row['raw_path']}")
        parsed = jsonstat.parse(raw)
        summary = summaries[row["dataset"]]
        ids = parsed.dimension_ids
        if "time" not in ids or "geo" not in ids:
            raise SummaryError(f"{row['raw_path']} lacks a time or geo dimension")
        time_at, geo_at = ids.index("time"), ids.index("geo")
        for dim in parsed.dimensions:
            summary.dimensions.setdefault(dim.id, dim.label)
            summary.codelists[dim.id].update(dim.labels)
        summary.flag_labels.update(parsed.status_labels)
        summary.files += 1
        summary.bytes += len(raw)
        summary.n_values += parsed.n_values
        summary.n_status_only += parsed.n_status_only
        if parsed.updated:
            summary.updated.add(parsed.updated)
        summary.retrieval_ids.add(row["retrieval_id"])
        own_concepts = [concept for concept in concepts if concept.dataset == row["dataset"]]
        selectors = [(concept, [(ids.index(d), code) for d, code in concept.select.items() if d in ids]) for concept in own_concepts]
        nace_at = ids.index("nace_r2") if "nace_r2" in ids else None

        for obs in parsed.observations():
            time_code = obs.coords[time_at]
            has_value = obs.value is not None
            measure = ("n_flagged" if obs.status else "n_values") if has_value else "n_status_only"
            for dim_id, code in zip(ids, obs.coords):
                summary.counts[(dim_id, code, time_code, measure)] += 1
            if obs.status:
                summary.flags[obs.status] += 1
            if not has_value:
                continue
            summary.geos_with_values.add(obs.coords[geo_at])
            summary.times_with_values.add(time_code)
            for concept, selector in selectors:
                if len(selector) == len(concept.select) and all(obs.coords[i] == code for i, code in selector):
                    key = (concept.name, obs.coords[geo_at], time_code)
                    coverage[key].add(obs.coords[nace_at] if nace_at is not None else "*")
                    if obs.status:
                        coverage_flagged[key] += 1
    return summaries, coverage, coverage_flagged


def write_outputs(config: ProjectConfig, spec: CollectionSpec, summaries, coverage, coverage_flagged) -> list[Path]:
    metadata = config.paths["data_metadata"]
    codelist_dir, summary_dir = metadata / "codelists", metadata / "collection_summary"
    codelist_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def write_csv(path: Path, header: list[str], rows) -> None:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
        written.append(path)

    flag_rows = []
    overview = {}
    for code, summary in summaries.items():
        if not summary.files:
            continue
        write_csv(
            codelist_dir / f"{code}.csv",
            ["dimension", "dimension_label", "code", "label"],
            [(dim, label, c, summary.codelists[dim][c]) for dim, label in summary.dimensions.items() for c in summary.codelists[dim]],
        )
        cells = defaultdict(Counter)
        for (dim, value_code, time_code, measure), n in summary.counts.items():
            cells[(dim, value_code, time_code)][measure] += n
        write_csv(
            summary_dir / f"{code}_counts.csv",
            ["dimension", "code", "label", "time", "n_values_unflagged", "n_values_flagged", "n_status_only"],
            [
                (dim, value_code, summary.codelists[dim].get(value_code, value_code), time_code, c["n_values"], c["n_flagged"], c["n_status_only"])
                for (dim, value_code, time_code), c in sorted(cells.items())
            ],
        )
        flag_rows += [(code, flag, summary.flag_labels.get(flag, ""), n) for flag, n in sorted(summary.flags.items())]
        overview[code] = {
            "concept": spec.dataset(code).concept,
            "role": spec.dataset(code).role,
            "files": summary.files,
            "bytes": summary.bytes,
            "n_values": summary.n_values,
            "n_status_only": summary.n_status_only,
            "dimensions": list(summary.dimensions),
            "dimension_sizes": {dim: len(summary.codelists[dim]) for dim in summary.dimensions},
            "times_with_values": sorted(summary.times_with_values),
            "geos_with_values": sorted(summary.geos_with_values),
            "eurostat_updated": sorted(summary.updated),
            "retrieval_ids": sorted(summary.retrieval_ids),
        }
    write_csv(summary_dir / "status_flags.csv", ["dataset", "flag", "label", "n_cells"], flag_rows)

    members, references = list(config.countries), list(spec.reference_aggregates)
    coverage_rows = []
    for concept in spec.core_concepts:
        summary = summaries.get(concept.dataset)
        if summary is None or not summary.files:
            continue
        for geo in members + references:
            for time_code in sorted(summary.codelists.get("time", {})):
                key = (concept.name, geo, time_code)
                coverage_rows.append((
                    concept.name, concept.dataset, geo, "member_state" if geo in members else "reference_aggregate",
                    time_code, len(coverage.get(key, ())), coverage_flagged.get(key, 0),
                ))
    write_csv(
        summary_dir / "core_concept_coverage.csv",
        ["concept", "dataset", "geo", "geo_type", "time", "n_industries_with_value", "n_flagged"],
        coverage_rows,
    )

    by_year = []
    for concept in spec.core_concepts:
        summary = summaries.get(concept.dataset)
        if summary is None or not summary.files:
            continue
        for time_code in sorted(summary.codelists.get("time", {})):
            counts = {geo: len(coverage.get((concept.name, geo, time_code), ())) for geo in members}
            present = sorted(n for n in counts.values() if n)
            by_year.append((
                concept.name, concept.dataset, time_code, len(present), len(members),
                " ".join(geo for geo in members if not counts[geo]),
                present[0] if present else 0, present[len(present) // 2] if present else 0, present[-1] if present else 0,
            ))
    write_csv(
        summary_dir / "core_concept_by_year.csv",
        ["concept", "dataset", "time", "n_member_states_with_value", "n_member_states", "member_states_without_value",
         "min_industries", "median_industries", "max_industries"],
        by_year,
    )
    overview_path = summary_dir / "summary.json"
    overview_path.write_text(json.dumps(overview, indent=2) + "\n", encoding="utf-8")
    written.append(overview_path)
    return written
