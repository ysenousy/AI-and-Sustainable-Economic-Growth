"""Run a retrieval: fetch, validate, save raw responses once, and record provenance.

Raw files go to data/raw/eurostat/<retrieval_id>/ and are never overwritten. Every attempt,
including failures and reuse of earlier downloads, is appended to the manifest
data/metadata/raw_manifest.csv as soon as it happens, so an interrupted run loses nothing.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from aise.config import ProjectConfig

from . import jsonstat
from .eurostat import dataflow_url, fetch
from .spec import CollectionSpec, DataRequest

log = logging.getLogger(__name__)

MANIFEST_NAME = "raw_manifest.csv"
MANIFEST_FIELDS = (
    "retrieval_id",
    "kind",
    "dataset",
    "geo",
    "url",
    "outcome",
    "http_status",
    "attempts",
    "retrieved_at_utc",
    "bytes",
    "sha256",
    "raw_path",
    "dataset_updated",
    "n_values",
    "n_status_only",
    "error",
)
DOCUMENTATION_URL = re.compile(rb"https://ec\.europa\.eu/eurostat/cache/metadata/en/[A-Za-z0-9_.\-]+\.htm")


def new_retrieval_id(now: datetime | None = None) -> str:
    return (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")


def manifest_path(config: ProjectConfig) -> Path:
    return config.paths["data_metadata"] / MANIFEST_NAME


def read_manifest(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def append_manifest_row(path: Path, row: dict) -> None:
    is_new = not path.is_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({field: "" if row.get(field) is None else row[field] for field in MANIFEST_FIELDS})


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def latest_successful(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    """The most recent ok or cached record per URL (manifest rows are chronological)."""
    latest: dict[str, dict[str, str]] = {}
    for row in rows:
        if row["outcome"] in ("ok", "cached"):
            latest[row["url"]] = row
    return latest


def file_matches(root: Path, row: dict[str, str]) -> bool:
    path = root / row["raw_path"]
    return path.is_file() and sha256_hex(path.read_bytes()) == row["sha256"]


def _write_once(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:  # "x" refuses to overwrite: raw files are immutable
        handle.write(data)


def _validate_jsonstat(body: bytes) -> dict:
    dataset = jsonstat.parse(body)
    return {"dataset_updated": dataset.updated, "n_values": dataset.n_values, "n_status_only": dataset.n_status_only}


class Collector:
    def __init__(
        self,
        config: ProjectConfig,
        spec: CollectionSpec,
        retrieval_id: str,
        refresh: bool = False,
        fetcher: Callable = fetch,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        self.config, self.spec, self.retrieval_id = config, spec, retrieval_id
        self.fetcher, self.sleep, self.clock = fetcher, sleep, clock
        self.manifest = manifest_path(config)
        self.cache = {} if refresh else latest_successful(read_manifest(self.manifest))
        self.run_dir = config.paths["data_raw"] / "eurostat" / retrieval_id
        self.rows: list[dict] = []
        self._network_calls = 0

    def _record(self, row: dict) -> dict:
        append_manifest_row(self.manifest, row)
        self.rows.append(row)
        where = f"{row['dataset']} {row['geo']}".strip()
        detail = row.get("error") or f"{row.get('bytes')} bytes"
        log.info("%-8s %-10s %s (%s)", row["outcome"], row["kind"], where, detail)
        return row

    def retrieve(self, kind: str, dataset: str, geo: str, url: str, target: Path, validate=None) -> dict:
        earlier = self.cache.get(url)
        if earlier and file_matches(self.config.root, earlier):
            return self._record(dict(earlier, retrieval_id=self.retrieval_id, outcome="cached", error=""))

        if self._network_calls:
            self.sleep(self.config.eurostat_pause_seconds)
        self._network_calls += 1
        retrieved_at = self.clock().isoformat(timespec="seconds")
        result = self.fetcher(
            url,
            timeout=self.config.eurostat_timeout_seconds,
            max_attempts=self.spec.max_attempts,
            backoff_seconds=self.spec.backoff_seconds,
        )
        row = {
            "retrieval_id": self.retrieval_id,
            "kind": kind,
            "dataset": dataset,
            "geo": geo,
            "url": url,
            "http_status": result.http_status,
            "attempts": result.attempts,
            "retrieved_at_utc": retrieved_at,
        }
        error = result.error
        if result.ok and validate is not None:
            try:
                row |= validate(result.body)
            except jsonstat.JsonStatError as exc:
                error = f"Invalid response: {exc}"
        if result.body is not None:
            path = target if error is None else target.with_name(target.name + ".error")
            _write_once(path, result.body)
            row |= {"bytes": len(result.body), "sha256": sha256_hex(result.body), "raw_path": path.relative_to(self.config.root).as_posix()}
        row |= {"outcome": "ok" if error is None else "failed", "error": error}
        return self._record(row)


def run_collection(
    config: ProjectConfig,
    spec: CollectionSpec,
    requests: list[DataRequest],
    retrieval_id: str,
    refresh: bool = False,
    include_metadata: bool = True,
    fetcher: Callable = fetch,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict]:
    """Retrieve dataflow metadata, the documentation pages it links to, and every planned data request."""
    collector = Collector(config, spec, retrieval_id, refresh, fetcher, sleep)
    run_dir = collector.run_dir
    if include_metadata:
        seen_documents: set[str] = set()
        for dataset in dict.fromkeys(request.dataset for request in requests):
            row = collector.retrieve("dataflow", dataset, "", dataflow_url(config.eurostat_api_base, dataset), run_dir / dataset / "dataflow.xml")
            if row["outcome"] not in ("ok", "cached"):
                continue
            xml = (config.root / row["raw_path"]).read_bytes()
            for url in sorted({match.decode() for match in DOCUMENTATION_URL.findall(xml)} - seen_documents):
                seen_documents.add(url)
                collector.retrieve("documentation", dataset, "", url, run_dir / "documentation" / url.rsplit("/", 1)[-1])
    for request in requests:
        target = run_dir / request.dataset / f"{request.dataset}__{request.geo}.json"
        collector.retrieve("data", request.dataset, request.geo, request.url, target, validate=_validate_jsonstat)
    return collector.rows
