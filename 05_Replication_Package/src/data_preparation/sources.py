"""Read the series the panel needs from the immutable raw files recorded in the manifest.

Every file is checked against its manifest SHA-256 before it is parsed. A cell that Eurostat
publishes with a status but no value (confidential, low reliability) is kept as Cell(None, flag),
so "suppressed" stays distinguishable from "not published" (no cell at all).

By default the latest successful retrieval of each planned request is read (`aise build-panel`).
A caller may pass another file selector, for example one that resolves every request to the
file and checksum recorded in data/metadata/data_version.csv.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from aise.config import ProjectConfig
from data_collection import jsonstat
from data_collection.collect import latest_successful, manifest_path, read_manifest, sha256_hex
from data_collection.spec import CollectionSpec, plan_requests

from .crosswalk import Cell

# series name -> (dataset, fixed dimension filters); the industry, geography and year vary.
OUTCOME_SERIES: dict[str, tuple[str, dict[str, str]]] = {
    "gva_cp": ("nama_10_a64", {"na_item": "B1G", "unit": "CP_MEUR"}),
    "gva_pyp": ("nama_10_a64", {"na_item": "B1G", "unit": "PYP_MEUR"}),
    "gva_clv20": ("nama_10_a64", {"na_item": "B1G", "unit": "CLV20_MEUR"}),
    "persons": ("nama_10_a64_e", {"na_item": "EMP_DC", "unit": "THS_PER"}),
    "hours": ("nama_10_a64_e", {"na_item": "EMP_DC", "unit": "THS_HW"}),
    "ghg": ("env_ac_ainah_r2", {"airpol": "GHG", "unit": "T"}),
    "ghg_ths_t": ("env_ac_ainah_r2", {"airpol": "GHG", "unit": "THS_T"}),  # unit-conversion check only
}
AI_DATASET = "isoc_eb_ain2"
AI_FILTERS = {"unit": "PC_ENT", "size_emp": "GE10"}

Key = tuple[str, str, str, int]  # (series, geo, nace, year)


class SourceError(Exception):
    pass


@dataclass
class SourceData:
    cells: dict[Key, Cell]
    inputs: list[dict[str, str]]  # one record per raw file read
    labels: dict[str, dict[str, str]]  # geo, nace_r2 (all datasets), indic_is, ai_groups (survey industry groups, in order)
    ai_waves: list[int]
    nace_codes: dict[str, list[str]]  # dataset -> industry codes in its codelist


# (config, spec, dataset, geographies) -> one raw-manifest row per planned request, in plan order.
FileSelector = Callable[[ProjectConfig, CollectionSpec, str, Iterable[str]], list[dict[str, str]]]


def _raw_files(config: ProjectConfig, spec: CollectionSpec, dataset: str, geos: Iterable[str]) -> list[dict[str, str]]:
    """Default selector: the latest successful retrieval of each planned request."""
    latest = latest_successful(read_manifest(manifest_path(config)))
    rows = []
    for request in plan_requests(config, spec, [dataset], list(geos)):
        row = latest.get(request.url)
        if row is None:
            raise SourceError(f"No successful retrieval for {dataset} {request.geo}; run `aise collect` and `aise verify`")
        rows.append(row)
    return rows


def _read(config: ProjectConfig, row: dict[str, str]) -> jsonstat.JsonStatDataset:
    raw = (config.root / row["raw_path"]).read_bytes()
    if sha256_hex(raw) != row["sha256"]:
        raise SourceError(f"Checksum mismatch for {row['raw_path']}; raw files must not change")
    return jsonstat.parse(raw)


def load_sources(config: ProjectConfig, spec: CollectionSpec, ai_indicators: list[str],
                 select_files: FileSelector | None = None) -> SourceData:
    select = select_files or _raw_files
    geos = list(config.countries)
    cells: dict[Key, Cell] = {}
    inputs: list[dict[str, str]] = []
    labels: dict[str, dict[str, str]] = {"geo": {}, "nace_r2": {}, "indic_is": {}, "ai_groups": {}}
    ai_waves: set[int] = set()
    nace_codes: dict[str, list[str]] = {}

    by_dataset: dict[str, list[tuple[str, dict[str, str]]]] = {}
    for name, (dataset, filters) in OUTCOME_SERIES.items():
        by_dataset.setdefault(dataset, []).append((name, filters))
    wanted_ai = set(ai_indicators)

    for dataset in [*by_dataset, AI_DATASET]:
        for row in select(config, spec, dataset, geos):
            parsed = _read(config, row)
            inputs.append({k: row[k] for k in ("dataset", "geo", "retrieval_id", "raw_path", "sha256", "dataset_updated", "n_values")})
            ids = parsed.dimension_ids
            dims = {d.id: d for d in parsed.dimensions}
            labels["geo"].update(dims["geo"].labels)
            labels["nace_r2"].update(dims["nace_r2"].labels)
            nace_codes.setdefault(dataset, list(dims["nace_r2"].codes))
            if dataset == AI_DATASET:
                labels["indic_is"].update(dims["indic_is"].labels)
                labels["ai_groups"].update({code: dims["nace_r2"].labels[code] for code in dims["nace_r2"].codes})
            at = {dim: i for i, dim in enumerate(ids)}
            if dataset == AI_DATASET:
                ai_waves.update(int(t) for t in dims["time"].codes)
                selectors = [(None, AI_FILTERS)]
            else:
                selectors = by_dataset[dataset]
            for obs in parsed.observations():
                c = obs.coords
                for name, filters in selectors:
                    if any(c[at[dim]] != code for dim, code in filters.items()):
                        continue
                    if name is None:  # AI: the indicator is the series
                        if c[at["indic_is"]] not in wanted_ai:
                            continue
                        name = c[at["indic_is"]]
                    key = (name, c[at["geo"]], c[at["nace_r2"]], int(c[at["time"]]))
                    if key in cells:
                        raise SourceError(f"Duplicate cell {key} in {row['raw_path']}")
                    value = None if obs.value is None else float(obs.value)
                    cells[key] = Cell(value, obs.status)
    return SourceData(cells, inputs, labels, sorted(ai_waves), nace_codes)
