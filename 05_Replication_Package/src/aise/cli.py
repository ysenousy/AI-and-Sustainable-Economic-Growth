"""Command-line entry point: `python -m aise <command>`.

The commands reproduce the analysis in order:

    verify              check the archived Eurostat raw files (checksums, parsing, coverage)
    build-panel         build the analysis panels from the raw files
    design              exposure reliability, support and detectable-effect diagnostics
    econometrics        primary first-difference models, secondary designs, falsification tests
    decomposition       LMDI scale-intensity decomposition of the GHG change
    robustness          robustness grid and consistency checks
    weighting           weighting and emissions-per-hour diagnostics
    sbs-frame           enterprise frame counts for the weighting diagnostics
    paper-outputs       manuscript tables, figures and in-text number checks
    all                 every step above, in order

Two further commands compare files without estimating anything: `verify-outputs` checks every manifest, and
`article-copies` keeps the figures and tables in the article's folders identical to those of the package.

`collect` re-downloads the Eurostat files from the dissemination API. It is not needed to reproduce the results,
because the retrieved files are archived in data/raw/.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from . import __version__
from .config import ConfigError, load_config

log = logging.getLogger("aise")

PIPELINE = ("verify", "build-panel", "design", "econometrics", "decomposition", "robustness", "weighting", "sbs-frame",
            "paper-outputs")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aise", description="Replication commands for the AI adoption and sustainable growth study.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--root", type=Path, default=None,
                        help="Package root (default: nearest folder at or above the working directory containing config/project.toml)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="Print the configured title, scope and paths")
    collect = commands.add_parser("collect", help="Download the Eurostat files again into a new retrieval folder (optional)")
    collect.add_argument("--datasets", nargs="+", help="Dataset codes (default: all configured datasets)")
    collect.add_argument("--geos", nargs="+", help="Geography codes (default: all member states and reference aggregates)")
    collect.add_argument("--refresh", action="store_true", help="Download again even when a verified earlier copy exists")
    collect.add_argument("--no-metadata", action="store_true", help="Skip dataflow metadata and documentation pages")
    commands.add_parser("verify", help="Check the archived raw files: checksums, parsing, geography, years, values, flags")
    commands.add_parser("build-panel", help="Build the outcome panel, the AI survey panel and the merged panel")
    commands.add_parser("design", help="Exposure reliability, design support and minimum detectable effects")
    commands.add_parser("econometrics", help="Primary models, secondary designs, falsification and heterogeneity")
    commands.add_parser("decomposition", help="LMDI decomposition and joint outcome classification")
    commands.add_parser("robustness", help="Robustness grid, precision comparison and consistency checks")
    commands.add_parser("weighting", help="Weighting comparisons and emissions per hour worked")
    commands.add_parser("sbs-frame", help="Enterprise frame counts (Structural Business Statistics) for the estimation sample")
    commands.add_parser("paper-outputs", help="Manuscript tables and figures, with checks of the numbers quoted in the text")
    commands.add_parser("verify-outputs", help="Check every results file against the stage manifests")
    article = commands.add_parser("article-copies", help="Copy the figures and tables to the article's folders and check the "
                                                         "tables typed into the LaTeX sources")
    article.add_argument("--check", action="store_true", help="Change nothing; report every difference")
    commands.add_parser("all", help="Run verify, build-panel, design, econometrics, decomposition, robustness, weighting, "
                                    "sbs-frame and paper-outputs in order")
    return parser


def _log_checks(checks: list[dict]) -> int:
    failed = 0
    for check in checks:
        ok = check["result"] in ("pass", "info")
        failed += not ok
        (log.info if ok else log.error)("check %s: %s (%s checked, %s failed) %s", check["result"], check["check"],
                                         check["n_checked"], check["n_failed"], check["detail"])
    return failed


def _log_outputs(result: dict) -> None:
    for row in result["outputs"]:
        log.info("wrote %s (%s rows) sha256 %s", row["file"], row["rows"], row["sha256"][:12])


def _run(command: str, config, args) -> int:
    if command == "info":
        print(f"Title: {config.title}")
        print(f"Unit of analysis: {config.unit_of_analysis}")
        print(f"Package root: {config.root}")
        print(f"Countries ({len(config.countries)}): {' '.join(config.countries)}")
        print(f"AI survey waves: {', '.join(map(str, config.candidate_ai_waves))}")
        print(f"Outcome history requested: {config.outcome_history[0]}-{config.outcome_history[1]}")
        print(f"Random seed: {config.random_seed}")
        return 0

    if command in ("collect", "verify", "build-panel"):
        from data_collection.spec import load_spec

        spec = load_spec(config.root)

    if command == "collect":
        from data_collection.collect import new_retrieval_id, run_collection
        from data_collection.spec import plan_requests

        requests = plan_requests(config, spec, args.datasets, args.geos)
        retrieval_id = new_retrieval_id()
        log.info("retrieval %s: %d data requests", retrieval_id, len(requests))
        rows = run_collection(config, spec, requests, retrieval_id, refresh=args.refresh, include_metadata=not args.no_metadata)
        failed = [row for row in rows if row["outcome"] == "failed"]
        for row in failed:
            log.error("FAILED %s %s %s: %s", row["kind"], row["dataset"], row["geo"], row["error"])
        log.info("retrieval %s finished: %d ok, %d reused, %d failed", retrieval_id,
                 sum(row["outcome"] == "ok" for row in rows), sum(row["outcome"] == "cached" for row in rows), len(failed))
        return 1 if failed else 0

    if command == "verify":
        from data_collection.verify import verify, write_findings

        findings, stats = verify(config, spec, None, None, include_metadata=True)
        errors = [f for f in findings if f.severity == "error"]
        for f in findings:
            (log.error if f.severity == "error" else log.warning)("%s %s %s: %s (%d)", f.dataset, f.geo, f.check, f.detail, f.count)
        path = write_findings(config, findings)
        log.info("%d planned requests, %d missing; verified %d data files (%d values) and %d metadata files: "
                 "%d data files with integrity errors, %d errors, %d warnings; wrote %s",
                 stats.get("planned", 0), stats.get("missing", 0), stats.get("files", 0), stats.get("values", 0),
                 stats.get("metadata_files", 0), stats.get("files_with_errors", 0), len(errors),
                 len(findings) - len(errors), path.relative_to(config.root).as_posix())
        return 1 if errors else 0

    if command == "build-panel":
        from data_preparation.build import build_panel

        result = build_panel(config, spec)
        for row in result["manifest"]:
            log.info("wrote %s: %d rows, sha256 %s", row["file"], row["rows"], row["sha256"])
        review = [c for c in result["checks"] if c["result"] != "pass"]
        for c in review:
            log.warning("check %s [%s]: %s (%s of %s outside tolerance) %s", c["check"], c["scope"], c["result"],
                        c["n_outside_tolerance"], c["n_checked"], c["detail"])
        log.info("%d raw files read; AI waves %s; %d checks, %d pass, %d to review", result["n_inputs"],
                 " ".join(map(str, result["ai_waves"])), len(result["checks"]), len(result["checks"]) - len(review), len(review))
        return 0

    if command == "design":
        from design.run import run_design_diagnostics

        result = run_design_diagnostics(config)
        _log_outputs(result)
        return 1 if _log_checks(result["checks"]) else 0

    if command == "econometrics":
        from econometrics.run import run_econometrics

        result = run_econometrics(config)
        _log_outputs(result)
        return 1 if _log_checks(result["checks"]) else 0

    if command == "decomposition":
        from decomposition.run import run_decomposition

        result = run_decomposition(config)
        _log_outputs(result)
        return 1 if _log_checks(result["checks"]) else 0

    if command == "robustness":
        from robustness.run import run_robustness

        result = run_robustness(config)
        _log_outputs(result)
        return 1 if _log_checks(result["checks"]) else 0

    if command == "weighting":
        from weighting.run import run_weighting

        result = run_weighting(config)
        _log_outputs(result)
        return 1 if _log_checks(result["checks"]) else 0

    if command == "sbs-frame":
        from weighting.sbs_frame import run_sbs_frame

        result = run_sbs_frame(config.root)
        log.info("%d country-industry frame cells (%d complete); %d estimation-sample units; wrote %s", result["rows"],
                 result["complete"], result["s1_units"], ", ".join(result["outputs"]))
        return 0

    if command == "paper-outputs":
        from paper_outputs.build import build_paper_outputs

        result = build_paper_outputs(config.root)
        for path in result["outputs"]:
            log.info("wrote %s", path)
        return 1 if _log_checks(result["checks"]) else 0

    if command == "verify-outputs":
        from decomposition.run import verify_outputs as verify_decomposition
        from econometrics.run import verify_outputs as verify_econometrics
        from paper_outputs.build import verify_outputs as verify_paper
        from robustness.run import UPSTREAM_MANIFESTS, verify_manifests
        from robustness.run import verify_outputs as verify_robustness
        from weighting.run import verify_outputs as verify_weighting

        design = verify_manifests(config.root, {"design": UPSTREAM_MANIFESTS["design"]})
        problems = [r["problems"] for r in design if r["result"] != "pass"]
        for verify_stage in (verify_econometrics, verify_decomposition, verify_robustness, verify_weighting, verify_paper):
            problems += verify_stage(config.root)
        for problem in problems:
            log.error("%s", problem)
        if not problems:
            log.info("every results file matches its stage manifest")
        return 1 if problems else 0

    if command == "article-copies":
        from paper_outputs.article import run_article_copies

        result = run_article_copies(config.root, args.check)
        for path in result["written"]:
            log.info("updated %s", path)
        for problem in result["problems"]:
            log.error("%s", problem)
        if not result["problems"]:
            log.info("%d copies are identical to the package outputs; the typed tables match row by row", result["n_copies"])
        return 1 if result["problems"] else 0

    raise ValueError(f"unknown command {command}")


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        config = load_config(args.root)
    except ConfigError as exc:
        log.error("%s", exc)
        return 2
    steps = PIPELINE if args.command == "all" else (args.command,)
    for step in steps:
        start = time.perf_counter()
        if len(steps) > 1:
            log.info("=== %s", step)
        try:
            status = _run(step, config, args)
        except Exception:
            log.exception("%s failed", step)
            return 1
        if status:
            log.error("%s finished with status %d", step, status)
            return status
        if len(steps) > 1:
            log.info("%s done in %.0f s", step, time.perf_counter() - start)
    return 0
