"""Load the retrieval specification (config/data_collection.toml) and plan concrete requests."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from aise.config import ConfigError, ProjectConfig

from .eurostat import statistics_url

SPEC_RELATIVE_PATH = Path("config") / "data_collection.toml"
TIME_WINDOWS = ("all", "outcome_history")
ROLES = ("core", "optional")


@dataclass(frozen=True)
class DatasetSpec:
    code: str
    concept: str
    role: str
    time_window: str


@dataclass(frozen=True)
class CoreConcept:
    name: str
    dataset: str
    select: dict[str, str]


@dataclass(frozen=True)
class CollectionSpec:
    lang: str
    reference_aggregates: tuple[str, ...]
    max_attempts: int
    backoff_seconds: float
    datasets: tuple[DatasetSpec, ...]
    core_concepts: tuple[CoreConcept, ...]

    def dataset(self, code: str) -> DatasetSpec:
        for spec in self.datasets:
            if spec.code == code:
                return spec
        raise KeyError(code)


@dataclass(frozen=True)
class DataRequest:
    dataset: str
    geo: str
    params: dict[str, str]
    url: str


def load_spec(root: Path) -> CollectionSpec:
    path = root / SPEC_RELATIVE_PATH
    if not path.is_file():
        raise ConfigError(f"Retrieval specification not found: {path}")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {path}: {exc}") from exc

    retrieval = data.get("retrieval") or {}
    datasets = []
    for code, entry in (data.get("datasets") or {}).items():
        if entry.get("time_window") not in TIME_WINDOWS:
            raise ConfigError(f"datasets.{code}.time_window must be one of {TIME_WINDOWS}")
        if entry.get("role") not in ROLES:
            raise ConfigError(f"datasets.{code}.role must be one of {ROLES}")
        datasets.append(DatasetSpec(code, str(entry.get("concept", "")), entry["role"], entry["time_window"]))
    if not datasets:
        raise ConfigError("No datasets configured")

    known = {spec.code for spec in datasets}
    concepts = []
    for entry in data.get("core_concepts") or []:
        if entry.get("dataset") not in known:
            raise ConfigError(f"Core concept {entry.get('name')!r} refers to an unconfigured dataset")
        select = entry.get("select") or {}
        if not select or not all(isinstance(v, str) for v in select.values()):
            raise ConfigError(f"Core concept {entry.get('name')!r} needs a non-empty select of codes")
        concepts.append(CoreConcept(str(entry["name"]), entry["dataset"], dict(select)))

    max_attempts = int(retrieval.get("max_attempts", 4))
    if max_attempts < 1:
        raise ConfigError("retrieval.max_attempts must be at least 1")
    return CollectionSpec(
        lang=str(retrieval.get("lang", "EN")),
        reference_aggregates=tuple(retrieval.get("reference_aggregates", ())),
        max_attempts=max_attempts,
        backoff_seconds=float(retrieval.get("backoff_seconds", 2.0)),
        datasets=tuple(datasets),
        core_concepts=tuple(concepts),
    )


def plan_requests(
    config: ProjectConfig,
    spec: CollectionSpec,
    datasets: list[str] | None = None,
    geos: list[str] | None = None,
) -> list[DataRequest]:
    """One JSON-stat request per dataset and geography (member states, then reference aggregates)."""
    selected = [spec.dataset(code) for code in datasets] if datasets else list(spec.datasets)
    all_geos = list(config.countries) + list(spec.reference_aggregates)
    chosen_geos = [geo for geo in all_geos if geos is None or geo in geos]
    unknown = set(geos or ()) - set(all_geos)
    if unknown:
        raise ConfigError(f"Geographies not in scope: {', '.join(sorted(unknown))}")

    requests = []
    for dataset in selected:
        for geo in chosen_geos:
            params = {"lang": spec.lang, "geo": geo}
            if dataset.time_window == "outcome_history":
                start, end = config.outcome_history
                params |= {"sinceTimePeriod": str(start), "untilTimePeriod": str(end)}
            url = statistics_url(config.eurostat_api_base, dataset.code, params)
            requests.append(DataRequest(dataset.code, geo, params, url))
    return requests
