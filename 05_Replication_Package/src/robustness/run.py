"""Robustness, diagnostics and reproducibility checks (`python -m aise robustness`).

Order of work:
1. Verify data version v1 and the design, econometrics and decomposition outputs against their manifests; refuse to run
   otherwise. Remove every 2025 row before any sample is built (the eligibility guard refuses S2, A, A2, T25 and TAR).
2. Estimate every specification of the pre-specified robustness grid (`grid.build`), leave one country out (R8) and leave
   one industry out (exploratory), and the primary claim rules within each S1 variant (descriptive).
3. Precision diagnostics, cluster and influence diagnostics, the GHG complete-case investigation and the B-placebo diagnostics.
4. Reproduction of the econometrics-stage estimates and joint classification and of the decomposition identities; audit of
   non-finite bootstrap statistics; verification of every upstream manifest.
5. Tables, a JSON summary, sample manifests and the output manifest with SHA-256.
If a check fails, the outputs are still written (so the failure is documented) and RobustnessError is raised; earlier
outputs are never overwritten (this stage writes only files named robustness_* and its own manifest).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from aise.config import ProjectConfig
from design import run as dr
from econometrics import bootstrap, plan
from econometrics import run as er
from aise.inputs import PANEL_FILE, load_sample, sha256_file, verify_inputs

from . import consistency, grid, investigations, models, precision
from .models import OUTCOMES, SCALE, Spec

TABLES = Path("results") / "tables"
MANIFEST = Path("results") / "robustness_outputs_manifest.csv"
UPSTREAM_MANIFESTS = {"design": Path("results") / "design_outputs_manifest.csv",
                      "econometrics": Path("results") / "econometrics_outputs_manifest.csv",
                      "decomposition": Path("results") / "decomposition_outputs_manifest.csv"}
SUMMARY = Path("results") / "robustness_model_summaries.json"


class RobustnessError(Exception):
    pass


def verify_manifests(root: Path, stages: dict[str, Path]) -> list[dict]:
    """Each file listed in an earlier stage's output manifest is present with its recorded SHA-256."""
    rows = []
    for stage, manifest in stages.items():
        if not (root / manifest).exists():
            rows.append({"manifest": manifest.as_posix(), "stage": stage, "n_files": 0, "n_missing": 0, "n_changed": 0,
                         "problems": "manifest missing", "result": "fail"})
            continue
        entries = consistency.read(root / manifest)
        missing = [e["file"] for e in entries if not (root / e["file"]).exists()]
        changed = [e["file"] for e in entries if (root / e["file"]).exists() and sha256_file(root / e["file"]) != e["sha256"]]
        rows.append({"manifest": manifest.as_posix(), "stage": stage, "n_files": len(entries), "n_missing": len(missing),
                     "n_changed": len(changed), "problems": "; ".join([f"{f} missing" for f in missing] + [f"{f} changed" for f in changed]),
                     "result": "pass" if not missing and not changed else "fail"})
    return rows


def load(config: ProjectConfig, version_id: str | None) -> dict:
    root = config.root
    version_rows = verify_inputs(config, version_id)
    eligibility = plan.plan_eligibility(root)
    manifests = verify_manifests(root, UPSTREAM_MANIFESTS)
    if any(r["result"] != "pass" for r in manifests):
        raise RobustnessError("earlier outputs differ from their manifests (run the earlier stages first): "
                           + "; ".join(r["problems"] for r in manifests if r["problems"]))
    units, dropped = er.units_to_2024(load_sample(config, "main"))
    units_l68, _ = er.units_to_2024(load_sample(config, "national_incl_L68"))
    units_detailed, _ = er.units_to_2024(load_sample(config, "detailed"))
    return {"version_rows": version_rows, "eligibility": eligibility, "manifests": manifests, "units": units,
            "dropped_2025": dropped, "units_l68": units_l68, "units_detailed": units_detailed}


def comparison(row: dict, primary: dict[str, dict]) -> dict:
    p = primary.get(row["outcome"])
    out = {}
    if p is not None and row.get("estimate_x1000") is not None:
        out = {"primary_estimate_x1000": p["estimate_x1000"], "difference_from_primary_x1000": row["estimate_x1000"] - p["estimate_x1000"],
               "same_sign_as_primary": (row["estimate_x1000"] > 0) == (p["estimate_x1000"] > 0)}
        if row.get("ci_low_x1000") is not None and row.get("ci_high_x1000") is not None:
            out["ci_contains_primary_estimate"] = row["ci_low_x1000"] <= p["estimate_x1000"] <= row["ci_high_x1000"]
    if row.get("p_cr1") is not None:
        out["cr1_rejects_5pct"] = row["p_cr1"] < 0.05
    boot = row.get("boot_rademacher_p")
    if boot is not None:
        out["boot_rejects_5pct"] = boot < 0.05
        if row.get("p_cr1") is not None:
            out["inference_disagreement"] = (row["p_cr1"] < 0.05) != (boot < 0.05)
    return out


def design_support_checks(root: Path, specs: list[Spec], results: dict[str, dict[str, models.Result]]) -> list[dict]:
    with (root / TABLES / "design_exposure_support.csv").open(encoding="utf-8", newline="") as handle:
        diag = {(r["design"], r["sample"], r["exposure"]): r for r in csv.DictReader(handle)}
    rows = []
    for spec in specs:
        if spec.weights != "none" or spec.controls or spec.effects not in ("country+industry", "country*period+industry*period",
                                                                            "unit+period", "unit+country*period+industry*period"):
            continue
        sample = "no_break" if spec.spec_id.endswith("_no_break") else "main"
        ref = diag.get((spec.design, sample, spec.exposure))
        if ref is None or spec.spec_id.startswith(("R3", "R4", "R5", "R6", "R7", "R10", "R13", "E")):
            continue
        r = results[spec.spec_id][spec.outcomes[0]].row
        same = (int(ref["n_obs"]) == r["n_obs"] and math.isclose(float(ref["x_identifying_ss"]), r["x_identifying_ss"], rel_tol=1e-5)
                and math.isclose(float(ref["g_star_rho0"]), r["g_star_rho0"], rel_tol=1e-5))
        rows.append({"spec_id": spec.spec_id, "design": spec.design, "sample": sample, "exposure": spec.exposure, "n_obs": r["n_obs"],
                     "design_n_obs": ref["n_obs"], "x_identifying_ss": r["x_identifying_ss"], "design_x_identifying_ss": ref["x_identifying_ss"],
                     "g_star_rho0": r["g_star_rho0"], "design_g_star_rho0": ref["g_star_rho0"], "design_support_flag": ref["support_flag"],
                     "support_flag": r["support_flag"], "result": "pass" if same else "fail"})
    return rows


def sample_manifest(specs: list[Spec]) -> list[dict]:
    rows, seen = [], set()
    for spec in specs:
        for outcome in spec.outcomes:
            obs = spec.samples[outcome]
            sha = er.sample_sha256(obs)
            if (spec.spec_id, sha) in seen:
                continue
            seen.add((spec.spec_id, sha))
            outcomes = " ".join(o for o in spec.outcomes if er.sample_sha256(spec.samples[o]) == sha)
            for o in sorted(obs, key=lambda o: (o["country"], o["industry"], o["period"])):
                rows.append({"spec_id": spec.spec_id, "outcomes": outcomes, "country": o["country"], "industry": o["industry"],
                             "period": o["period"], "exposure_pp": o["x"], "sample_sha256": sha})
    return rows


def model_support(specs: list[Spec], results: dict[str, dict[str, models.Result]]) -> list[dict]:
    keys = ("n_obs", "n_units", "n_clusters", "n_industries", "fixed_effects", "weights", "controls", "fe_rank", "x_identifying_ss",
            "x_residual_share", "x_residual_sd", "g_star_rho0", "top_cluster", "top_cluster_share", "max_obs_share", "support_flag",
            "support_warning", "sample_sha256")
    rows, seen = [], set()
    for spec in specs:
        for outcome in spec.outcomes:
            r = results[spec.spec_id][outcome].row
            if (spec.spec_id, r["sample_sha256"]) in seen:
                continue
            seen.add((spec.spec_id, r["sample_sha256"]))
            rows.append({"spec_id": spec.spec_id, "design": spec.design, "exposure": spec.exposure, "status": spec.status,
                         "first_outcome": outcome, **{k: r[k] for k in keys}})
    return rows


def summaries(grid_rows: list[dict], version: str) -> dict:
    out = {"data_version": version,
           "units": {"estimate_x1000": "log points x 100 per 10 pp of the exposure"},
           "inference": {"cr1": "clustered by country, t(G-1)", "bootstrap": f"wild cluster restricted, Rademacher, {bootstrap.REPLICATIONS} "
                         f"replications, seed {bootstrap.SEED}"}, "rows": []}
    keep = ("spec_id", "grid_item", "variant", "design", "status", "source", "exposure", "outcome", "n_obs", "n_clusters", "fixed_effects",
            "weights", "controls", "estimate_x1000", "se_cr1_x1000", "ci_low_x1000", "ci_high_x1000", "p_cr1", "boot_rademacher_p",
            "boot_rademacher_n_nonfinite", "support_flag", "support_warning", "sample_sha256")
    for r in grid_rows:
        out["rows"].append({k: er._json_safe(r.get(k)) for k in keep if k in r})
    return out


def run_robustness(config: ProjectConfig, version_id: str | None = None) -> dict:
    root = config.root
    data = load(config, version_id)
    units, eligibility = data["units"], data["eligibility"]
    version = data["version_rows"][0]["version_id"]

    # 2. grid -------------------------------------------------------------------------------------------------------------
    specs, info = grid.build(units, data["units_l68"], data["units_detailed"], eligibility)
    results: dict[str, dict[str, models.Result]] = {}
    for spec in specs:
        primary_spec = spec.spec_id == "S1"
        results[spec.spec_id] = {o: models.estimate(spec, o, kinds=("rademacher", "webb") if primary_spec else ("rademacher",),
                                                    variants=primary_spec, with_cv3=primary_spec) for o in spec.outcomes}
    s1 = results["S1"]
    s1_obs = specs[0].samples["prod_hour"]
    primary = {o: s1[o].row for o in OUTCOMES}
    grid_rows = []
    for spec in specs:
        for o in spec.outcomes:
            row = dict(results[spec.spec_id][o].row)
            row |= comparison(row, primary)
            grid_rows.append(row)
    grid_rows.append({"spec_id": "R2_TAR", "grid_item": "R2", "variant": "Exposure: technology item TAR", "design": "S1",
                      "status": "pre-specified: not estimated", "reference": "pre-specified technology item; not estimated (weak support)",
                      "source": "refused by the eligibility guard (one observation carries 26% of the identifying variation; G* 6.9)",
                      "exposure": "TAR", "exposure_definition": models.EXPOSURE_LABEL["TAR"]})
    reference = grid.reference_rows(root)
    for row in reference:
        row |= comparison(row, primary)
    grid_rows += reference
    loo_rows, loo_classes = grid.leave_one_out(s1_obs)
    grid_rows += grid.loo_summary(loo_rows, loo_classes, {o: primary[o]["estimate_x1000"] for o in OUTCOMES})
    variant_rows = []
    for spec in specs:
        # Scope: S1 variants whose three primary outcomes have the same sample membership. Within that scope the
        # same-sample intersection-union rule is evaluated only where `grid.joint_eligibility` holds.
        if spec.design == "S1" and all(o in spec.outcomes for o in er.PRIMARY) and spec.common_sample():
            flags = grid.classify(spec, results[spec.spec_id])
            variant_rows.append({"spec_id": spec.spec_id, "variant": spec.variant, "status": spec.status,
                                 "n_obs": results[spec.spec_id]["prod_hour"].row["n_obs"], **flags,
                                 "classification_changed": grid.changed(flags)})
    eligibility_rows = grid.eligibility_table(specs, results)

    # 3. precision, clusters, influence, investigations -------------------------------------------------------------------
    others = {}
    for key in ("P1", "B_prime", "B", "B_placebo"):
        obs = grid.observations(units, key, eligibility)
        spec = Spec(key, "econometrics", key, key, "reproduced", "pre-specified design", "headline", "common sample", grid.same(obs))
        others[key] = {o: models.estimate(spec, o) for o in OUTCOMES}
    design_results = {("S1", o): s1[o] for o in OUTCOMES}
    for key in ("P1", "B_prime", "B"):
        design_results |= {(key, o): others[key][o] for o in OUTCOMES}
    for design, spec_id in (("S3", "R14_S3_headline_main"), ("C", "R14_C_headline_main"), ("A_to2024", "R14_A_to2024"),
                            ("A2_to2024", "R14_A2_to2024")):
        design_results |= {(design, o): results[spec_id][o] for o in OUTCOMES}
    realized = precision.realized_vs_planned(root, design_results)
    information = precision.information(design_results)
    reliability = precision.reliability_mde(design_results)
    composition = precision.composition(design_results)
    loo_by_outcome = {o: {r["dropped"]: r["estimate_x1000"] / SCALE for r in loo_rows if r["dimension"] == "country" and r["outcome"] == o}
                      for o in OUTCOMES}
    cluster_rows = [row for o in OUTCOMES for row in precision.clusters("S1", s1[o], loo_by_outcome[o])]
    influence_rows = [row for o in er.PRIMARY for row in precision.influence("S1", s1[o])]
    ghg = investigations.ghg_investigation(units, s1_obs)
    placebo = investigations.placebo_investigation(units, eligibility)
    cluster_rows += ghg["clusters"] + placebo["clusters"]
    influence_rows += ghg["influence"] + placebo["influence"]
    profiles = [investigations.bootstrap_profile(s1[o], f"S1 {o}") for o in er.PRIMARY] + ghg["profiles"]

    # 4. reproduction and integrity ---------------------------------------------------------------------------------------
    hpp_obs = er.with_extra_outcomes([dict(o, y=dict(o["y"])) for o in s1_obs])
    hpp = Spec("S1_hpp", "S1", "S1 hours per person", "S1", "reproduced", "pre-specified design", "headline", "common sample",
               {"hours_per_person": hpp_obs}, outcomes=("hours_per_person",))
    hpp_result = models.estimate(hpp, "hours_per_person", kinds=("rademacher", "webb"))
    s1_all = dict(s1) | {"hours_per_person": hpp_result}
    webb = {o: r.row["boot_webb_p"] for o, r in s1_all.items()}
    reproduction = consistency.econometrics_reproduction(root, s1_all, webb, others)
    reproduction += consistency.joint_classification_reproduction(root, units, hpp_obs)
    for spec in specs:
        reproduction += consistency.identity_rows(spec, results[spec.spec_id])
    reproduction += consistency.variance_identity(s1, root)
    support_checks = design_support_checks(root, specs, results)
    audit_inputs = {"S1": s1_all} | others
    webb_objects = {}
    for o, r in s1_all.items():
        w = bootstrap.WildClusterRestricted(r.y, r.x, r.fit.nuisance, r.countries, er.cluster_draws(r.row["n_clusters"], "webb"))
        webb_objects[o] = w
    audit = consistency.bootstrap_audit(audit_inputs, webb_objects)

    # checks ----------------------------------------------------------------------------------------------------------------
    def check(name: str, n_checked: int, n_failed: int, detail: str = "") -> dict:
        return {"check": name, "n_checked": n_checked, "n_failed": n_failed, "result": "pass" if n_failed == 0 else "fail", "detail": detail}

    repro_fail = [r for r in reproduction if r["result"] == "fail"]
    nonfinite_robustness = sum((r.get("boot_rademacher_n_nonfinite") or 0) + (r.get("boot_webb_n_nonfinite") or 0) for r in grid_rows)
    nonfinite_robustness += sum(r["boot_n_nonfinite"] for r in loo_rows)
    years = {y for u in units.values() for y in u}
    # Joint-rule eligibility: S1 must be eligible; the variants with outcome-specific samples, controls or weights must not be, and must fail on
    # the expected criterion; no classification row (variants or leave-one-out) may hold a joint result without eligibility.
    by_id = {r["spec_id"]: r for r in eligibility_rows}
    eligibility_failures = [] if by_id.get("S1", {}).get("joint_eligible") else ["S1 not eligible"]
    for spec_id, criterion in grid.EXPECTED_INELIGIBLE.items():
        r = by_id.get(spec_id)
        if r is None or r["joint_eligible"] or r[f"elig_{criterion}"]:
            eligibility_failures.append(f"{spec_id} not rejected on {criterion}")
    eligibility_failures += [f"{r['spec_id']} joint result without eligibility" for r in variant_rows
                             if r.get("joint_claim_holds") is not None and not r["joint_eligible"]]
    eligibility_failures += [f"leave out {r['dropped']}: joint result without eligibility" for r in loo_classes
                             if r.get("joint_claim_holds") is not None and not r["joint_eligible"]]
    checks = [
        check("data version verified (every recorded file matches its SHA-256)", len(data["version_rows"]), 0, version),
        check("design, econometrics and decomposition outputs match their manifests", sum(r["n_files"] for r in data["manifests"]), 0,
              " ".join(f"{r['stage']}: {r['n_files']}" for r in data["manifests"])),
        check("no year after 2024 in any estimation input (2025 rows removed first)", len(years), sum(y > plan.LAST_YEAR for y in years),
              f"{data['dropped_2025']} main-sample rows of 2025 removed"),
        check("deferred designs and TAR refused by the eligibility guard", len(eligibility["deferred"]) + 1,
              0 if info.get("tar_refused") else 1, "deferred: " + " ".join(eligibility["deferred"]) + "; TAR refused"),
        check("econometrics-stage estimates, Holm values, joint classification and decomposition split reproduced; identities hold",
              len(reproduction), len(repro_fail), "; ".join(f"{r['check']} {r['quantity']}" for r in repro_fail[:5])),
        check("robustness samples reproduce the design diagnostics (n, identifying variation, G*)", len(support_checks),
              sum(r["result"] != "pass" for r in support_checks)),
        check("no non-finite bootstrap statistic in the econometrics-stage bootstraps (audit)", sum(r["n_statistics"] for r in audit),
              sum(r["n_nonfinite"] for r in audit)),
        check("no non-finite bootstrap statistic in any robustness row", len(grid_rows) + len(loo_rows), nonfinite_robustness),
        check("R5 provisional countries equal the pre-specified list (FR, DE, EL, ES, LU; NL for hours and persons)", 4,
              0 if info["provisional_matches_plan"] else 1, str(info["provisional_countries"])),
        check("joint rule only where eligible: identical observations and order, exposure, fixed effects, controls and "
              "normalized weights, valid inference (S1 eligible; R5, R9, R11b not)",
              len(eligibility_rows) + len(variant_rows) + len(loo_classes), len(eligibility_failures),
              "; ".join(eligibility_failures) or "ineligible: " + " ".join(r["spec_id"] for r in eligibility_rows if not r["joint_eligible"])),
    ]
    out = {
        "robustness_grid.csv": grid_rows,
        "robustness_classification_by_variant.csv": variant_rows,
        "robustness_joint_eligibility.csv": eligibility_rows,
        "robustness_leave_one_out.csv": loo_rows,
        "robustness_leave_one_out_classification.csv": loo_classes,
        "robustness_model_support.csv": model_support(specs, results),
        "robustness_model_samples.csv": sample_manifest(specs),
        "robustness_support_vs_design.csv": support_checks,
        "robustness_precision_realized_vs_planned.csv": realized,
        "robustness_precision_information.csv": information,
        "robustness_precision_reliability.csv": reliability,
        "robustness_precision_composition.csv": composition,
        "robustness_cluster_diagnostics.csv": cluster_rows,
        "robustness_influence.csv": influence_rows,
        "robustness_influence_summary.csv": precision.influence_summary(influence_rows),
        "robustness_bootstrap_profiles.csv": profiles,
        "robustness_ghg_complete_case.csv": ghg["summary"],
        "robustness_ghg_added_units.csv": ghg["units"],
        "robustness_ghg_stepwise.csv": ghg["stepwise"],
        "robustness_ghg_leave_one_country_out.csv": ghg["loo"],
        "robustness_placebo_inference.csv": placebo["inference"],
        "robustness_placebo_leave_one_country_out.csv": placebo["loo"],
        "robustness_growth_persistence.csv": placebo["persistence"],
        "robustness_consistency_checks.csv": reproduction,
        "robustness_bootstrap_validity.csv": audit,
        "robustness_manifest_verification.csv": data["manifests"],
        "robustness_checks.csv": checks,
    }
    common = {"data_version": version,
              "panel_sha256": next(r for r in data["version_rows"] if r["item"].endswith(PANEL_FILE))["sha256"],
              "econometrics_manifest_sha256": sha256_file(root / UPSTREAM_MANIFESTS["econometrics"]),
              "decomposition_manifest_sha256": sha256_file(root / UPSTREAM_MANIFESTS["decomposition"]),
              "bootstrap_seed": bootstrap.SEED, "bootstrap_replications": bootstrap.REPLICATIONS}
    manifest = []
    for name, table in out.items():
        path = root / TABLES / name
        n = dr.write_table(path, table)
        manifest.append({"file": (TABLES / name).as_posix(), "rows": n, "sha256": sha256_file(path)} | common)
    summary_path = root / SUMMARY
    summary_path.write_text(json.dumps(summaries(grid_rows, version), indent=1) + "\n", encoding="utf-8", newline="\n")
    manifest.append({"file": SUMMARY.as_posix(), "rows": "", "sha256": sha256_file(summary_path)} | common)
    dr.write_table(root / MANIFEST, manifest)
    failed = [c for c in checks if c["result"] != "pass"]
    if failed:
        raise RobustnessError("checks failed (outputs written for the record): " + "; ".join(c["check"] for c in failed))
    return {"outputs": manifest, "checks": checks, "info": info, **common}


def verify_outputs(root: Path) -> list[str]:
    """Differences between the robustness outputs on disk and their manifest (empty when everything matches)."""
    path = root / MANIFEST
    if not path.exists():
        return [f"{MANIFEST.as_posix()} missing"]
    problems = []
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        target = root / row["file"]
        if not target.exists():
            problems.append(f"{row['file']} missing")
        elif sha256_file(target) != row["sha256"]:
            problems.append(f"{row['file']} changed")
    checks = root / TABLES / "robustness_checks.csv"
    if checks.exists():
        with checks.open(encoding="utf-8", newline="") as handle:
            problems += [f"recorded check failed: {r['check']}" for r in csv.DictReader(handle) if r["result"] != "pass"]
    return problems
