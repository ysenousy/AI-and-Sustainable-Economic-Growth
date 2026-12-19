"""`aise weighting`: post-results exploratory diagnostics of the weighted (R11a, R11b) and unweighted (S1) estimates.

Order of work:
1. Verify data version v1 and the outputs of the earlier stages against their manifests; refuse to run otherwise.
2. Rebuild S1, R11a and R11b with the robustness specification machinery (`robustness.grid.build`), add the identical-sample
   counterparts S1_300 (unweighted on the 300 units with a 2019 hours weight) and R11b_300 (GHG weights on the same 300
   units), and the outcome ghg_per_hour = dln GHG - dln hours. Estimate everything with the same estimators.
3. Check that the S1, R11a and R11b rows equal those of results/tables/robustness_grid.csv; fail on any difference.
4. Precision: variance decomposition, country scores and leave-one-country-out, unit influence. Emissions per hour:
   identities, cross-equation covariances and one-sided threshold tests. Weighting: direct weighted-minus-unweighted
   differences with cluster-robust and bootstrap inference, and the DuMouchel-Duncan regression.
5. Write results/tables/weighting_*.csv and results/weighting_outputs_manifest.csv.
Every output is exploratory: these diagnostics were specified after the primary and robustness results were known.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from aise.config import ProjectConfig
from design import run as dr
from econometrics import bootstrap, claims
from econometrics import estimation as est
from econometrics import plan
from econometrics import run as er
from aise.inputs import PANEL_FILE, sha256_file
from robustness import consistency, grid, models, precision
from robustness import run as rob_run
from robustness.models import SCALE, Result, Spec

from . import compare

TABLES = Path("results") / "tables"
MANIFEST = Path("results") / "weighting_outputs_manifest.csv"
GRID = Path("results") / "tables" / "robustness_grid.csv"
STATUS = "exploratory, post-results"
EXTRA = "ghg_per_hour"
ALL_OUTCOMES = models.OUTCOMES + (EXTRA,)  # sample keys; the robustness estimator loops over the seven standard outcomes only
EXTRA_LABEL = "GHG per hour worked (dln GHG - dln hours)"
DELTA = claims.MARGIN
THRESHOLDS = (
    ("strict labour preservation (theta = 0)", 0.0),
    ("pre-specified non-inferiority margin delta", DELTA),
    ("sensitivity margin delta / 2", 0.00025),
    ("sensitivity margin 2 delta", 0.001),
    ("lambda x delta at the reliability upper bound lambda = 0.495", 0.495 * DELTA),
)
CONSISTENCY_KEYS = {"estimate": "estimate", "se_cr1": "se_cr1", "ci_low": "ci_low", "ci_high": "ci_high", "p_cr1": "p_cr1",
                  "boot_rademacher_p": "boot_rademacher_p", "n_obs": "n_obs", "sample_sha256": "sample_sha256"}
MODELS = ("S1", "S1_300", "R11a", "R11b", "R11b_300")
WATCHED = ("IE", "EE")  # the countries that dominate the S1 CR1 meat for hours and GHG (robustness_cluster_diagnostics.csv)
OUTPUT_NAMES = (
    "weighting_model_rows.csv", "weighting_consistency_with_robustness.csv", "weighting_variance_decomposition.csv",
    "weighting_country_scores.csv", "weighting_influence.csv", "weighting_influence_summary.csv", "weighting_precision_comparison.csv",
    "weighting_emissions_per_hour.csv", "weighting_identity_checks.csv", "weighting_band_thresholds.csv",
    "weighting_weight_comparisons.csv", "weighting_checks.csv",
)


class WeightingError(Exception):
    pass


def load(config: ProjectConfig, version_id: str | None) -> dict:
    data = rob_run.load(config, version_id)
    robustness = rob_run.verify_manifests(config.root, {"robustness": rob_run.MANIFEST})
    if robustness[0]["result"] != "pass":
        raise WeightingError("robustness outputs differ from their manifest (run `aise robustness` first): "
                             + robustness[0]["problems"])
    data["manifests"] += robustness
    return data


def with_extra(obs: list[dict]) -> list[dict]:
    """Copies of the observations with the ghg_per_hour outcome added (every other field unchanged). Where a common
    weight is carried (R11a: the 2019 hours weight under every outcome key), the new outcome gets the same weight."""
    out = []
    for o in obs:
        new = dict(o, y=dict(o["y"], **{EXTRA: o["y"]["ghg"] - o["y"]["hours"]}))
        if "w" in o and "hours" in o["w"] and EXTRA not in o["w"]:
            new["w"] = dict(o["w"], **{EXTRA: o["w"]["hours"]})
        out.append(new)
    return out


def build_specs(data: dict) -> dict[str, Spec]:
    units = data["units"]
    built, _ = grid.build(units, data["units_l68"], data["units_detailed"], data["eligibility"])
    by_id = {s.spec_id: s for s in built}
    s1, r11a, r11b = by_id["S1"], by_id["R11a"], by_id["R11b"]
    s1_obs = with_extra(s1.samples["prod_hour"])
    r11a_obs = with_extra(r11a.samples["prod_hour"])
    out = {
        "S1": Spec("S1", "S1", s1.variant, "S1", s1.status, s1.reference, "headline", s1.sample, grid.same(s1_obs, ALL_OUTCOMES)),
        "S1_300": Spec("S1_300", "weighting", "Unweighted S1 on the R11a sample (300 units with a 2019 hours weight)", "S1", STATUS,
                       "post-results diagnostic", "headline", "common sample with 2019 hours, unweighted", grid.same(r11a_obs, ALL_OUTCOMES)),
        "R11a": Spec("R11a", "R11", r11a.variant, "S1", r11a.status, r11a.reference, "headline", r11a.sample, grid.same(r11a_obs, ALL_OUTCOMES),
                     weights=r11a.weights),
        "R11b": Spec("R11b", "R11", r11b.variant, "S1", r11b.status, r11b.reference, "headline", r11b.sample,
                     {o: with_extra(r11b.samples[o]) for o in r11b.outcomes}, weights=r11b.weights, warning=r11b.warning),
    }
    ghg_w = [dict(o, w={"ghg": grid.weight(units, o, "ghg"), "ghg_intensity": grid.weight(units, o, "ghg")}) for o in r11a_obs]
    if any(o["w"]["ghg"] is None for o in ghg_w):
        raise WeightingError("a unit of the R11a sample has no 2019 GHG weight")
    out["R11b_300"] = Spec("R11b_300", "weighting", "GHG-weighted GHG outcomes on the R11a sample (300 units)", "S1", STATUS,
                           "post-results diagnostic", "headline", "common sample with 2019 hours; 2019 GHG weights", grid.same(ghg_w, ("ghg", "ghg_intensity")),
                           weights="2019 GHG (GHG, intensity)", outcomes=("ghg", "ghg_intensity"))
    return out


def estimate_extra(spec: Spec, outcome: str = EXTRA) -> Result:
    """The standard estimator for an outcome outside the standard label tables (mirrors `robustness.models.estimate`)."""
    obs = spec.samples[outcome]
    weighted = spec.weights != "none"
    y, x, D = models.matrices(obs, spec.effects, outcome, weighted, False)
    countries = [o["country"] for o in obs]
    industries = [o["industry"] for o in obs]
    f = est.fit(y, x, D, names=("exposure",))
    g = est.n_clusters(countries)
    b = float(f.coef[0])
    cr1 = est.inference(b, float(est.cluster_vcov(f, countries)[0, 0]), g - 1)
    w = bootstrap.WildClusterRestricted(y, x, f.nuisance, countries, er.cluster_draws(g, "rademacher"))
    if not (math.isclose(w.beta, b, rel_tol=1e-9, abs_tol=1e-14) and math.isclose(w.se, cr1.se, rel_tol=1e-9)):
        raise AssertionError(f"{spec.spec_id} {outcome}: bootstrap and CR1 disagree")
    c = models.checked_p(w, 0.0)
    row = {"spec_id": spec.spec_id, "grid_item": spec.grid_item, "variant": spec.variant, "design": spec.design, "status": STATUS,
           "reference": "post-results diagnostic", "source": "estimated by aise weighting", "exposure": "headline",
           "exposure_definition": models.EXPOSURE_LABEL["headline"], "outcome": outcome, "outcome_label": EXTRA_LABEL,
           "outcome_role": "exploratory (emissions per hour)", "outcome_definition": "Δln total GHG − Δln hours worked",
           "period": " | ".join(sorted({o["period"] for o in obs})), "sample": spec.sample, "n_obs": len(obs),
           "n_units": len({(o["country"], o["industry"]) for o in obs}), "n_clusters": g, "n_industries": len(set(industries)),
           "fixed_effects": models.FE_LABEL[spec.effects], "controls": "none", "weights": spec.weights, "cluster": "country",
           "fe_rank": f.nuisance.rank, "k_parameters": f.k, "df_t": g - 1, "estimate": b, "se_cr1": cr1.se, "ci_low": cr1.ci_low,
           "ci_high": cr1.ci_high, "t_cr1": cr1.t, "p_cr1": cr1.p_two_sided, "boot_rademacher_p": c["p"],
           "boot_rademacher_p_conservative": c["p_conservative"], "boot_rademacher_n_nonfinite": c["n_nonfinite"],
           "boot_replications": bootstrap.REPLICATIONS, "sample_sha256": er.sample_sha256(obs)}
    for k in ("estimate", "se_cr1", "ci_low", "ci_high"):
        row[f"{k}_x1000"] = SCALE * row[k]
    return Result(row, f, w, countries, industries, obs, D, x, y)


def loo_estimates(spec: Spec, outcome: str) -> dict[str, float]:
    obs = spec.samples[outcome]
    weighted = spec.weights != "none"
    out = {}
    for c in sorted({o["country"] for o in obs}):
        sub = [o for o in obs if o["country"] != c]
        y, x, D = models.matrices(sub, spec.effects, outcome, weighted, False)
        try:
            out[c] = float(est.fit(y, x, D).coef[0])
        except est.EstimationError:
            continue
    return out


def weight_shares(spec: Spec, outcome: str) -> dict[str, float]:
    if spec.weights == "none":
        return {}
    obs = spec.samples[outcome]
    total = sum(o["w"][outcome] for o in obs)
    shares: dict[str, float] = {}
    for o in obs:
        shares[o["country"]] = shares.get(o["country"], 0.0) + o["w"][outcome] / total
    return shares


def read_grid(root: Path) -> dict[tuple[str, str], dict]:
    with (root / GRID).open(encoding="utf-8", newline="") as handle:
        return {(r["spec_id"], r["outcome"]): r for r in csv.DictReader(handle)}


def reproduction_rows(root: Path, results: dict[str, dict[str, Result]]) -> list[dict]:
    grid_rows = read_grid(root)
    rows = []
    for spec_id in ("S1", "R11a", "R11b"):
        for outcome, result in results[spec_id].items():
            if outcome == EXTRA:
                continue
            ref = grid_rows.get((spec_id, outcome))
            if ref is None:
                rows.append({"check": f"{spec_id} {outcome}", "quantity": "row", "this_run": "estimated", "reference_value": "missing", "result": "fail"})
                continue
            rows += consistency.compare_rows(f"{spec_id} {outcome}", result.row, ref, CONSISTENCY_KEYS)
    return rows


def same_order(a: list[dict], b: list[dict]) -> bool:
    return [(o["country"], o["industry"], o["period"], o["x"]) for o in a] == [(o["country"], o["industry"], o["period"], o["x"]) for o in b]


def emissions_per_hour(results: dict[str, dict[str, Result]]) -> tuple[list[dict], list[dict], list[dict]]:
    """Emissions per hour: the ghg_per_hour rows, identity and covariance checks, and the one-sided threshold tests."""
    rows, checks, thresholds = [], [], []
    for spec_id in ("S1", "S1_300", "R11a"):
        res = results[spec_id]
        r = res[EXTRA]
        b, se = r.row["estimate"], r.row["se_cr1"]
        countries = r.countries
        diff_eh = b - (res["ghg"].row["estimate"] - res["hours"].row["estimate"])
        diff_pi = b - (res["prod_hour"].row["estimate"] + res["ghg_intensity"].row["estimate"])
        cov_eh = compare.cross_covariance(res["ghg"].fit, res["hours"].fit, countries)
        cov_pi = compare.cross_covariance(res["prod_hour"].fit, res["ghg_intensity"].fit, countries)
        var_direct = se**2
        tol = 1e-10 * max(1.0, abs(b))
        checks += [
            {"model": spec_id, "check": "beta(ghg_per_hour) = beta(ghg) - beta(hours)", "difference": diff_eh,
             "result": "pass" if abs(diff_eh) <= tol else "fail"},
            {"model": spec_id, "check": "beta(ghg_per_hour) = beta(prod_hour) + beta(ghg_intensity)", "difference": diff_pi,
             "result": "pass" if abs(diff_pi) <= tol else "fail"},
            {"model": spec_id, "check": "Var(e) + Var(h) - 2 Cov(e, h) = Var(ghg_per_hour) (CR1)",
             "difference": cov_eh["var_a_minus_b"] - var_direct,
             "result": "pass" if math.isclose(cov_eh["var_a_minus_b"], var_direct, rel_tol=1e-10, abs_tol=1e-24) else "fail"},
            {"model": spec_id, "check": "Var(p) + Var(i) + 2 Cov(p, i) = Var(ghg_per_hour) (CR1)",
             "difference": (cov_pi["var_a"] + cov_pi["var_b"] + 2 * cov_pi["cov_ab"]) - var_direct,
             "result": "pass" if math.isclose(cov_pi["var_a"] + cov_pi["var_b"] + 2 * cov_pi["cov_ab"], var_direct, rel_tol=1e-10, abs_tol=1e-24) else "fail"},
        ]
        rows.append({"model": spec_id, "weights": r.row["weights"], "n_obs": r.row["n_obs"], "n_clusters": r.row["n_clusters"],
                     "outcome": EXTRA, "outcome_label": EXTRA_LABEL, "estimate_x1000": SCALE * b, "se_cr1_x1000": SCALE * se,
                     "ci_low_x1000": SCALE * r.row["ci_low"], "ci_high_x1000": SCALE * r.row["ci_high"], "p_cr1_two_sided": r.row["p_cr1"],
                     "boot_p_two_sided": r.row["boot_rademacher_p"], "boot_n_nonfinite": r.row["boot_rademacher_n_nonfinite"],
                     "ghg_estimate_x1000": SCALE * res["ghg"].row["estimate"], "hours_estimate_x1000": SCALE * res["hours"].row["estimate"],
                     "prod_hour_estimate_x1000": SCALE * res["prod_hour"].row["estimate"],
                     "ghg_intensity_estimate_x1000": SCALE * res["ghg_intensity"].row["estimate"],
                     "se_ghg_x1000": SCALE * math.sqrt(cov_eh["var_a"]), "se_hours_x1000": SCALE * math.sqrt(cov_eh["var_b"]),
                     "cov_ghg_hours_x1e6": SCALE**2 * cov_eh["cov_ab"], "corr_ghg_hours": cov_eh["corr_ab"],
                     "var_ghg_x1e6": SCALE**2 * cov_eh["var_a"], "var_hours_x1e6": SCALE**2 * cov_eh["var_b"],
                     "var_prod_hour_x1e6": SCALE**2 * cov_pi["var_a"], "var_ghg_intensity_x1e6": SCALE**2 * cov_pi["var_b"],
                     "cov_prod_hour_intensity_x1e6": SCALE**2 * cov_pi["cov_ab"], "var_ghg_per_hour_x1e6": SCALE**2 * var_direct,
                     "naive_se_ignoring_covariance_x1000": SCALE * math.sqrt(cov_eh["var_a"] + cov_eh["var_b"]),
                     "corr_prod_hour_ghg_intensity": cov_pi["corr_ab"],
                     "band_floor_condition": "hours non-inferiority L_h > -delta (primary analysis; not re-tested)",
                     "band_ceiling_condition": "GHG U_e < 0 (primary analysis; not re-tested)",
                     "band_nonempty_condition": "beta(ghg_per_hour) < delta (tested one-sided below)", "status": STATUS,
                     "sample_sha256": r.row["sample_sha256"]})
        for label, theta in THRESHOLDS:
            p_cr1 = est.p_one_sided(b, se, r.row["n_clusters"] - 1, theta, "less")
            bp = models.checked_p(r.boot, theta, "less")
            both = p_cr1 < 0.025 and bp["p"] is not None and bp["p"] < 0.025
            thresholds.append({"model": spec_id, "weights": r.row["weights"], "n_obs": r.row["n_obs"], "threshold": label,
                               "theta_per_pp": theta, "theta_x1000": SCALE * theta, "estimate_x1000": SCALE * b,
                               "estimate_minus_theta_x1000": SCALE * (b - theta), "t_cr1": (b - theta) / se,
                               "p_cr1_one_sided_less": p_cr1, "boot_p_one_sided_less": bp["p"],
                               "boot_p_conservative": bp["p_conservative"], "boot_n_nonfinite": bp["n_nonfinite"],
                               "rejects_2_5pct_cr1": p_cr1 < 0.025, "rejects_2_5pct_boot": bp["p"] is not None and bp["p"] < 0.025,
                               "rejects_2_5pct_both": both,
                               "reading": ("band nonempty at this threshold on the observed scale: a necessary condition for the joint "
                                           "outcome, not the joint claim" if both else "band not shown nonempty at this threshold; nothing established"),
                               "status": STATUS})
    return rows, checks, thresholds


def weight_comparisons(results: dict[str, dict[str, Result]], specs: dict[str, Spec]) -> list[dict]:
    """Identical-sample weighted-minus-unweighted differences."""
    pairs = [("i", "S1_300", "R11a", o) for o in models.OUTCOMES + (EXTRA,)]
    pairs += [("ii", "S1_300", "R11b", o) for o in ("prod_hour", "gva_real", "prod_person")]
    pairs += [("ii", "S1_300", "R11b_300", o) for o in ("ghg", "ghg_intensity")]
    pairs += [("iii", "S1", "R11b", o) for o in ("ghg", "ghg_intensity")]
    rows = []
    for comparison, u_id, w_id, outcome in pairs:
        ru, rw = results[u_id][outcome], results[w_id][outcome]
        su, sw = specs[u_id], specs[w_id]
        if not same_order(ru.obs, rw.obs) or ru.row["sample_sha256"] != rw.row["sample_sha256"]:
            raise WeightingError(f"{u_id} and {w_id} ({outcome}) do not share an identical sample in identical order")
        weights = np.array([o["w"][outcome] for o in rw.obs], dtype=float)
        scale = compare.weight_scale(weights)
        draws = er.cluster_draws(ru.row["n_clusters"], "rademacher")
        d = compare.difference_test(ru.y, ru.fit, rw.fit, scale, ru.countries, draws)
        dd = compare.dumouchel_duncan(ru.y, ru.x, ru.matrix, weights, ru.countries)
        se_u, se_w = ru.row["se_cr1"], rw.row["se_cr1"]
        row = {"comparison": comparison, "unweighted_model": u_id, "weighted_model": w_id, "weights": sw.weights, "outcome": outcome,
               "outcome_label": EXTRA_LABEL if outcome == EXTRA else er.LABEL[outcome], "n_obs": d["n_obs"], "n_clusters": d["n_clusters"],
               "b_unweighted_x1000": SCALE * d["b_unweighted"], "se_unweighted_x1000": SCALE * se_u,
               "b_weighted_x1000": SCALE * d["b_weighted"], "se_weighted_x1000": SCALE * se_w,
               "difference_x1000": SCALE * d["difference"], "se_difference_x1000": SCALE * d["se_difference"],
               "naive_se_ignoring_covariance_x1000": SCALE * math.sqrt(se_u**2 + se_w**2),
               "ci_low_difference_x1000": None if d["ci_low_difference"] is None else SCALE * d["ci_low_difference"],
               "ci_high_difference_x1000": None if d["ci_high_difference"] is None else SCALE * d["ci_high_difference"],
               "t_difference": d["t_difference"], "p_cr1_difference": d["p_cr1_difference"], "df_t": d["df_t"],
               "boot_p_difference": d.get("boot_p_difference"), "boot_p_difference_conservative": d.get("boot_p_difference_conservative"),
               "boot_n_nonfinite": d.get("boot_n_nonfinite"), "boot_replications": d.get("boot_replications"),
               "dd_coefficient_x1000": None if dd["dd_coefficient"] is None else SCALE * dd["dd_coefficient"],
               "dd_se_x1000": None if dd["dd_se"] is None else SCALE * dd["dd_se"], "dd_t": dd["dd_t"], "dd_p_cr1": dd["dd_p_cr1"],
               "dd_note": dd["dd_note"],
               "weighted_in_unweighted_ci": ru.row["ci_low"] <= d["b_weighted"] <= ru.row["ci_high"],
               "reading": ("differ by more than sampling variation (CR1 and bootstrap both below 5%)"
                           if d["p_cr1_difference"] is not None and d["p_cr1_difference"] < 0.05 and d.get("boot_p_difference") is not None
                           and d["boot_p_difference"] < 0.05 else "the data do not distinguish the weighted and unweighted estimates"),
               "status": STATUS, "sample_sha256": ru.row["sample_sha256"]}
        rows.append(row)
    return rows


def precision_comparison(results: dict[str, dict[str, Result]], decomp: dict[tuple[str, str], dict],
                         country_rows: list[dict]) -> list[dict]:
    """Precision summary: standard errors and meat shares across the models, per outcome."""
    rows = []
    shares = {(r["model"], r["outcome"], r["country"]): r["score_share_of_meat"] for r in country_rows}
    for outcome in models.OUTCOMES + (EXTRA,):
        row = {"outcome": outcome, "outcome_label": EXTRA_LABEL if outcome == EXTRA else er.LABEL[outcome]}
        for m in MODELS:
            if outcome not in results[m]:
                continue
            d = decomp[(m, outcome)]
            r = results[m][outcome].row
            row |= {f"{m}_n_obs": r["n_obs"], f"{m}_estimate_x1000": SCALE * r["estimate"], f"{m}_se_cr1_x1000": SCALE * r["se_cr1"],
                    f"{m}_se_iid_x1000": SCALE * d["se_iid"], f"{m}_se_hc1_x1000": SCALE * d["se_hc1"],
                    f"{m}_clustering_s": d["clustering_s"], f"{m}_score_inverse_concentration": d["score_inverse_concentration"],
                    f"{m}_top_country": d["score_top_country"], f"{m}_top_country_share": d["score_top_country_share"]}
            for c in WATCHED:
                row[f"{m}_{c}_meat_share"] = shares.get((m, outcome, c))
        if outcome in results["R11a"] and outcome in results["S1_300"]:
            row["se_ratio_R11a_over_S1_300"] = results["R11a"][outcome].row["se_cr1"] / results["S1_300"][outcome].row["se_cr1"]
            row["sigma_ratio_R11a_over_S1_300"] = decomp[("R11a", outcome)]["sigma_realized"] / decomp[("S1_300", outcome)]["sigma_realized"]
            row["hetero_ratio_R11a_over_S1_300"] = (decomp[("R11a", outcome)]["ratio_heteroskedasticity"]
                                                    / decomp[("S1_300", outcome)]["ratio_heteroskedasticity"])
            row["clustering_ratio_R11a_over_S1_300"] = decomp[("R11a", outcome)]["ratio_clustering"] / decomp[("S1_300", outcome)]["ratio_clustering"]
            row["ss_ratio_R11a_over_S1_300"] = decomp[("R11a", outcome)]["x_identifying_ss"] / decomp[("S1_300", outcome)]["x_identifying_ss"]
        row["status"] = STATUS
        rows.append(row)
    return rows


def run_weighting(config: ProjectConfig, version_id: str | None = None) -> dict:
    root = config.root
    data = load(config, version_id)
    version = data["version_rows"][0]["version_id"]
    specs = build_specs(data)
    results: dict[str, dict[str, Result]] = {}
    for spec_id, spec in specs.items():
        results[spec_id] = {o: models.estimate(spec, o) for o in spec.outcomes}
        if spec_id in ("S1", "S1_300", "R11a"):
            results[spec_id][EXTRA] = estimate_extra(spec)
    model_rows = [dict(r.row, model=m) for m in MODELS for r in results[m].values()]

    reproduction = reproduction_rows(root, results)
    decomp = {(m, o): precision.decomposition(r) for m in MODELS for o, r in results[m].items()}
    decomposition_rows = [{"model": m, "outcome": o, "weights": results[m][o].row["weights"], "estimate_x1000": SCALE * results[m][o].row["estimate"],
                           **{k: (SCALE * v if k.startswith("se_") else v) for k, v in d.items()},
                           "se_unit": "log points x 100 per 10 pp", "status": STATUS} for (m, o), d in decomp.items()]
    country_rows = []
    for m in MODELS:
        for o, r in results[m].items():
            loo = loo_estimates(specs[m], o)
            ws = weight_shares(specs[m], o)
            for row in precision.clusters(m, r, loo):
                row["weight_share"] = ws.get(row["country"]) if ws else None
                row["status"] = STATUS
                country_rows.append(row)
    influence_rows = [dict(row, status=STATUS) for m in MODELS for o in er.PRIMARY if o in results[m] for row in precision.influence(m, results[m][o])]
    eph_rows, identity_checks, threshold_rows = emissions_per_hour(results)
    comparison_rows = weight_comparisons(results, specs)
    precision_rows = precision_comparison(results, decomp, country_rows)

    repro_fail = [r for r in reproduction if r["result"] == "fail"]
    identity_fail = [c for c in identity_checks if c["result"] == "fail"]
    nonfinite = sum((r.get("boot_rademacher_n_nonfinite") or 0) for r in model_rows)
    nonfinite += sum((r.get("boot_n_nonfinite") or 0) for r in threshold_rows + comparison_rows)
    years = {y for u in data["units"].values() for y in u}
    checks = [
        {"check": "data version verified", "n_checked": len(data["version_rows"]), "n_failed": 0, "result": "pass", "detail": version},
        {"check": "design, econometrics, decomposition and robustness outputs match their manifests", "n_checked": sum(r["n_files"] for r in data["manifests"]),
         "n_failed": sum(r["result"] != "pass" for r in data["manifests"]), "result": "pass" if all(r["result"] == "pass" for r in data["manifests"]) else "fail",
         "detail": " ".join(f"{r['stage']}: {r['n_files']}" for r in data["manifests"])},
        {"check": "no year after 2024 in any estimation input", "n_checked": len(years), "n_failed": sum(y > plan.LAST_YEAR for y in years),
         "result": "pass" if not any(y > plan.LAST_YEAR for y in years) else "fail", "detail": ""},
        {"check": "S1, R11a and R11b rows equal the robustness grid (estimate, SE, interval, p-values, n, sample hash)", "n_checked": len(reproduction),
         "n_failed": len(repro_fail), "result": "pass" if not repro_fail else "fail", "detail": "; ".join(f"{r['check']} {r['quantity']}" for r in repro_fail[:5])},
        {"check": "ghg_per_hour identities and cross-equation variance identities hold (1e-10)", "n_checked": len(identity_checks),
         "n_failed": len(identity_fail), "result": "pass" if not identity_fail else "fail", "detail": "; ".join(f"{c['model']}: {c['check']}" for c in identity_fail)},
        {"check": "no non-finite bootstrap statistic", "n_checked": len(model_rows) + len(threshold_rows) + len(comparison_rows),
         "n_failed": nonfinite, "result": "pass" if nonfinite == 0 else "fail", "detail": ""},
        {"check": "identical samples in identical order for every weighted-unweighted comparison", "n_checked": len(comparison_rows),
         "n_failed": 0, "result": "pass", "detail": "enforced before computing (raises otherwise)"},
    ]
    out = {
        "weighting_model_rows.csv": model_rows,
        "weighting_consistency_with_robustness.csv": reproduction,
        "weighting_variance_decomposition.csv": decomposition_rows,
        "weighting_country_scores.csv": country_rows,
        "weighting_influence.csv": influence_rows,
        "weighting_influence_summary.csv": [dict(r, status=STATUS) for r in precision.influence_summary(influence_rows)],
        "weighting_precision_comparison.csv": precision_rows,
        "weighting_emissions_per_hour.csv": eph_rows,
        "weighting_identity_checks.csv": identity_checks,
        "weighting_band_thresholds.csv": threshold_rows,
        "weighting_weight_comparisons.csv": comparison_rows,
        "weighting_checks.csv": checks,
    }
    common = {"status": STATUS, "data_version": version,
              "panel_sha256": next(r for r in data["version_rows"] if r["item"].endswith(PANEL_FILE))["sha256"],
              "robustness_manifest_sha256": sha256_file(root / rob_run.MANIFEST),
              "bootstrap_seed": bootstrap.SEED, "bootstrap_replications": bootstrap.REPLICATIONS}
    manifest = []
    for name, table in out.items():
        path = root / TABLES / name
        n = dr.write_table(path, table)
        manifest.append({"file": (TABLES / name).as_posix(), "rows": n, "sha256": sha256_file(path)} | common)
    dr.write_table(root / MANIFEST, manifest)
    failed = [c for c in checks if c["result"] != "pass"]
    if failed:
        raise WeightingError("checks failed (outputs written for the record): " + "; ".join(c["check"] for c in failed))
    return {"outputs": manifest, "checks": checks, **common}


def verify_outputs(root: Path) -> list[str]:
    """Differences between the weighting outputs on disk and their manifest (empty when everything matches)."""
    path = root / MANIFEST
    if not path.exists():
        return [f"{MANIFEST.as_posix()} missing"]
    problems = []
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {(TABLES / name).as_posix() for name in OUTPUT_NAMES}
    listed = [r["file"] for r in rows]
    if len(listed) != len(set(listed)) or set(listed) != expected:
        problems.append("output manifest incomplete, duplicated or contains unexpected entries")
    for row in rows:
        target = root / row["file"]
        if not target.exists():
            problems.append(f"{row['file']} missing")
        elif sha256_file(target) != row["sha256"]:
            problems.append(f"{row['file']} changed")
    return problems
