"""Completeness and integrity checks on retrieved raw files (retrieval validity, not research validity).

Completeness is checked against the configured requests (the same requests `aise collect` makes):
- an empty collection is an error;
- each planned data request without a successful retrieval is an error, whether it was never
  requested or its attempts failed;
- each planned dataset needs its dataflow metadata, and each documentation page linked from that
  metadata must be retrieved;
- successful retrievals whose URL is not among the configured requests are reported as warnings.

For every successful data retrieval in scope:
- the file exists and matches its checksum;
- it parses as JSON-stat and its observation count matches the manifest;
- it contains only the requested geography and, for outcome datasets, only years in the requested
  window;
- every value is a finite number and every status flag has an official label.

Values outside the plausible range for their unit are reported as warnings for review, never
altered or removed. Metadata files are checked for existence and checksum.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from aise.config import ProjectConfig

from . import jsonstat
from .collect import DOCUMENTATION_URL, latest_successful, manifest_path, read_manifest, sha256_hex
from .eurostat import dataflow_url
from .spec import CollectionSpec, plan_requests

PERCENT_UNITS_PREFIX = "PC_ENT"  # shares of enterprises: 0-100
NON_NEGATIVE_UNITS = frozenset({"THS_PER", "THS_HW", "THS_JOB", "T", "THS_T", "G_HAB", "KG_HAB"})


@dataclass(frozen=True)
class Finding:
    severity: str  # "error" (integrity failure) or "warning" (needs review)
    dataset: str
    geo: str
    check: str
    detail: str
    count: int = 1


def _file_problem(config: ProjectConfig, row: dict[str, str]) -> tuple[str, str] | None:
    """(check, detail) when the recorded file is absent or no longer matches its checksum."""
    path = config.root / row["raw_path"]
    if not path.is_file():
        return "file_exists", row["raw_path"]
    if sha256_hex(path.read_bytes()) != row["sha256"]:
        return "checksum", row["raw_path"]
    return None


def _check_file(config: ProjectConfig, spec: CollectionSpec, row: dict[str, str]) -> tuple[list[Finding], int]:
    dataset, geo = row["dataset"], row["geo"]

    def finding(severity: str, check: str, detail: str, count: int = 1) -> Finding:
        return Finding(severity, dataset, geo, check, detail, count)

    problem = _file_problem(config, row)
    if problem:
        return [finding("error", *problem)], 0
    raw = (config.root / row["raw_path"]).read_bytes()
    try:
        parsed = jsonstat.parse(raw)
    except jsonstat.JsonStatError as exc:
        return [finding("error", "parse", str(exc))], 0

    findings = []
    if str(parsed.n_values) != row["n_values"]:
        findings.append(finding("error", "value_count", f"manifest {row['n_values']}, file {parsed.n_values}"))
    ids = parsed.dimension_ids
    geo_codes = parsed.dimensions[ids.index("geo")].codes if "geo" in ids else ()
    if tuple(geo_codes) != (geo,):
        findings.append(finding("error", "geography", f"expected {geo}, found {list(geo_codes)}"))
    if spec.dataset(dataset).time_window == "outcome_history":
        start, end = config.outcome_history
        outside = [t for t in parsed.dimensions[ids.index("time")].codes if not start <= int(t) <= end]
        if outside:
            findings.append(finding("error", "time_window", f"years outside {start}-{end}: {outside}"))

    unit_at = ids.index("unit") if "unit" in ids else None
    non_numeric = unlabelled = 0
    out_of_range: Counter = Counter()
    for obs in parsed.observations():
        if obs.status and obs.status not in parsed.status_labels:
            unlabelled += 1
        if obs.value is None:
            continue
        if isinstance(obs.value, bool) or not isinstance(obs.value, (int, float)) or not math.isfinite(obs.value):
            non_numeric += 1
            continue
        unit = obs.coords[unit_at] if unit_at is not None else ""
        if unit.startswith(PERCENT_UNITS_PREFIX) and not 0 <= obs.value <= 100:
            out_of_range[unit] += 1
        elif unit in NON_NEGATIVE_UNITS and obs.value < 0:
            out_of_range[unit] += 1
    if non_numeric:
        findings.append(finding("error", "numeric_values", "non-numeric or non-finite values", non_numeric))
    if unlabelled:
        findings.append(finding("error", "status_labels", "status flags without an official label", unlabelled))
    for unit, n in sorted(out_of_range.items()):
        findings.append(finding("warning", "plausible_range", f"unit {unit}: values outside the plausible range", n))
    return findings, parsed.n_values


def _missing_detail(last_attempt: dict[str, str] | None) -> str:
    if last_attempt is None:
        return "never requested"
    return f"no successful retrieval; last attempt {last_attempt['retrieval_id']}: {last_attempt['error'] or last_attempt['outcome']}"


def _check_metadata(
    config: ProjectConfig, latest: dict[str, dict[str, str]], last_attempt: dict[str, dict[str, str]], datasets: list[str], stats: Counter
) -> list[Finding]:
    """Each dataset's dataflow metadata and the documentation pages it links to: present and unchanged."""
    findings: list[Finding] = []
    seen_documents: set[str] = set()
    for dataset in datasets:
        url = dataflow_url(config.eurostat_api_base, dataset)
        row = latest.get(url)
        if row is None:
            findings.append(Finding("error", dataset, "", "missing_request", f"dataflow metadata: {_missing_detail(last_attempt.get(url))}"))
            continue
        stats["metadata_files"] += 1
        problem = _file_problem(config, row)
        if problem:
            findings.append(Finding("error", dataset, "", *problem))
            continue
        xml = (config.root / row["raw_path"]).read_bytes()
        for doc_url in sorted({match.decode() for match in DOCUMENTATION_URL.findall(xml)} - seen_documents):
            seen_documents.add(doc_url)
            doc = latest.get(doc_url)
            if doc is None:
                detail = f"documentation {doc_url}: {_missing_detail(last_attempt.get(doc_url))}"
                findings.append(Finding("error", dataset, "", "missing_request", detail))
                continue
            stats["metadata_files"] += 1
            problem = _file_problem(config, doc)
            if problem:
                findings.append(Finding("error", dataset, "", *problem))
    return findings


def verify(
    config: ProjectConfig,
    spec: CollectionSpec,
    datasets: list[str] | None = None,
    geos: list[str] | None = None,
    include_metadata: bool = True,
) -> tuple[list[Finding], dict[str, int]]:
    """Check the configured requests (optionally restricted to some datasets/geographies) for completeness and integrity."""
    rows = read_manifest(manifest_path(config))
    latest = latest_successful(rows)
    last_attempt = {row["url"]: row for row in rows}  # manifest rows are chronological
    requests = plan_requests(config, spec, datasets, geos)
    planned = {request.url for request in requests}
    in_scope = {(request.dataset, request.geo) for request in requests}
    findings: list[Finding] = []
    stats = Counter(planned=len(requests))

    data_rows = sorted(
        (r for r in latest.values() if r["kind"] == "data" and (r["dataset"], r["geo"]) in in_scope),
        key=lambda r: (r["dataset"], r["geo"], r["url"]),
    )
    if not data_rows:
        findings.append(Finding("error", "", "", "empty_collection", "no successful data retrieval in the manifest for the configured requests"))
    for request in requests:
        if request.url not in latest:
            stats["missing"] += 1
            findings.append(Finding("error", request.dataset, request.geo, "missing_request", _missing_detail(last_attempt.get(request.url))))
    for row in data_rows:
        if row["url"] not in planned:
            findings.append(Finding("warning", row["dataset"], row["geo"], "not_in_plan", f"retrieved URL is not among the configured requests: {row['url']}"))
        file_findings, n_values = _check_file(config, spec, row)
        findings += file_findings
        stats["files"] += 1
        stats["values"] += n_values
        stats["files_with_errors"] += any(f.severity == "error" for f in file_findings)
    if include_metadata:
        findings += _check_metadata(config, latest, last_attempt, list(dict.fromkeys(r.dataset for r in requests)), stats)
    return findings, dict(stats)


def write_findings(config: ProjectConfig, findings: list[Finding]) -> Path:
    path = config.paths["data_metadata"] / "collection_summary" / "verification.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["severity", "dataset", "geo", "check", "detail", "count"])
        writer.writerows((f.severity, f.dataset, f.geo, f.check, f.detail, f.count) for f in findings)
    return path
