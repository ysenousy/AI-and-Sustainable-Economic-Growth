"""Precision diagnostics: why the realized standard errors differ from the values predicted by the design diagnostics.

For a slope b on the exposure after fixed effects, with x~ the residual exposure, e the residuals, u_i = x~_i e_i and
s_g = sum over i in country g of u_i:
- planned (design diagnostics, design effect 1): Var_plan = sigma_plan^2 / sum x~^2, sigma_plan = residual SD of the outcome
  after the fixed effects only (design tables);
- iid: Var_iid = sigma^2 / sum x~^2 with sigma^2 = sum e^2 / (N - K);
- HC1: Var_HC1 = N/(N-K) sum u_i^2 / (sum x~^2)^2;
- CR1: Var_CR1 = G/(G-1) (N-1)/(N-K) sum s_g^2 / (sum x~^2)^2.
Then, exactly (same sample, so the same sum x~^2):
  realized design effect = Var_CR1 / Var_plan = (sigma^2 / sigma_plan^2) x (Var_HC1 / Var_iid) x (Var_CR1 / Var_HC1),
and Var_CR1 / Var_HC1 = [G/(G-1) (N-1)/N] x S, with S = sum s_g^2 / sum u_i^2, the clustering ratio. S - 1 is the share of
within-country cross-products u_i u_j (i != j) in the meat: S > 1 when, within a country, units whose exposure rose more
than predicted also deviate from the fitted slope in the same direction, i.e. when slopes differ across countries.

Minimum detectable associations use the realized CR1 standard error, t(G-1) and 80% power (5% two-sided). They are
approximate conventional CR1 planning calculations for a single t-test; they are not the power of the observed estimate, nor
of the complete Holm-adjusted, bootstrap-confirmed or joint intersection-union procedures. Information multiples
k = (SE / SE_target)^2 are the factor by which the identifying information would have to grow, holding the design effect,
the residual variance and the 27 clusters fixed, for that single test's minimum detectable association to reach the target;
k is not a literal number of additional units, samples or survey waves.

(sum s_g^2)^2 / sum s_g^4 is an outcome-specific inverse concentration index of the squared country scores. It describes how
unevenly the CR1 meat is spread across countries; it is not a count of independent clusters or a degrees-of-freedom value,
and it differs from G*, the exposure-based effective number of clusters of the design diagnostics.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from design import run as dr
from design import support
from econometrics import claims
from econometrics import estimation as est

from . import models
from .models import SCALE, Result

DESIGNS = ("S1", "P1", "B_prime", "B", "S3", "C", "A_to2024", "A2_to2024")
RELIABILITIES = (1.0, 0.495)
# Targets in log points per pp: the pre-specified literature benchmarks for productivity; the preservation margins for
# hours; a stated planning assumption for GHG (a 10 pp contrast matching the 2.0% aggregate 2023->2024 change in the
# decomposition).
TARGETS = {
    "prod_hour": ((0.0025, "upper end of Bick et al. (2026), annualized"), (0.0010, "lower end of Bick et al. (2026)"),
                  (0.0004, "industry-scale translation of firm-level evidence (illustrative)")),
    "hours": ((0.0005, "preservation margin δ (non-inferiority power 80% at a zero association)"),
              (0.0010, "sensitivity margin 2δ")),
    "persons": ((0.0005, "preservation margin δ applied to headcount"),),
    "ghg": ((0.0025, "planning assumption: 2.5% per 10 pp"), (0.0010, "planning assumption: 1.0% per 10 pp")),
}


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def planned(root: Path) -> dict:
    tables = root / "results" / "tables"
    out = {}
    for r in read(tables / "design_mde.csv"):
        if r["sample"] == "main" and r["exposure"] == "headline" and r.get("se_d1"):
            out[(r["design"], r["outcome"])] = {"se_plan_d1": float(r["se_d1"]), "se_plan_d2": float(r["se_d2"]),
                                                "mde_plan_d1": float(r["mde_per_pp_d1"]), "mde_plan_d2": float(r["mde_per_pp_d2"]),
                                                "moulton_factor": float(r["moulton_factor"]) if r.get("moulton_factor") else None}
    for r in read(tables / "design_outcome_precision.csv"):
        key = (r["design"], r["outcome"])
        if r["sample"] == "main" and r["exposure"] == "headline" and key in out:
            out[key]["sigma_plan"] = float(r["y_residual_sd"])
    for r in read(tables / "design_exposure_support.csv"):
        if r["sample"] == "main" and r["exposure"] == "headline":
            for key in [k for k in out if k[0] == r["design"]]:
                out[key]["ss_plan"] = float(r["x_identifying_ss"])
    return out


def icc(values: np.ndarray, groups: list) -> float | None:
    """Within-group intraclass correlation of values (the design-diagnostics formula of `support.outcome_precision`)."""
    members: dict = {}
    for v, g in zip(values, groups):
        members.setdefault(g, []).append(float(v))
    numerator = sum(sum(v) ** 2 - sum(r * r for r in v) for v in members.values())
    denominator = sum((len(v) - 1) * sum(r * r for r in v) for v in members.values())
    return numerator / denominator if denominator > 0 else None


def decomposition(result: Result) -> dict:
    """Realized variances and the exact decomposition of the CR1 variance; score concentration across countries."""
    f = result.fit
    xt, e = f.x_tilde[:, 0], f.resid
    ss = float(xt @ xt)
    n, k = f.n, f.k
    _, s = models.scores(result)
    g = len(s)
    u = xt * e
    sigma2 = float(e @ e) / (n - k)
    var_iid = sigma2 / ss
    var_hc1 = n / (n - k) * float(u @ u) / ss**2
    var_cr1 = g / (g - 1) * (n - 1) / (n - k) * float(s @ s) / ss**2
    clustering_s = float(s @ s) / float(u @ u)
    shares = s**2 / float(s @ s)
    return {"n_obs": n, "k_parameters": k, "n_clusters": g, "x_identifying_ss": ss, "sigma_realized": math.sqrt(sigma2),
            "se_iid": math.sqrt(var_iid), "se_hc1": math.sqrt(var_hc1), "se_cr1": math.sqrt(var_cr1),
            "ratio_heteroskedasticity": var_hc1 / var_iid, "ratio_clustering": var_cr1 / var_hc1,
            "small_sample_factor_ratio": g / (g - 1) * (n - 1) / n, "clustering_s": clustering_s,
            "icc_scores_within_country": icc(u, result.countries), "icc_residuals_within_country": icc(e, result.countries),
            "score_inverse_concentration": float(s @ s) ** 2 / float(np.sum(s**4)), "score_top_country_share": float(shares.max()),
            "score_top_country": sorted(set(result.countries), key=str)[int(np.argmax(shares))]}


def realized_vs_planned(root: Path, results: dict[tuple[str, str], Result]) -> list[dict]:
    plan = planned(root)
    rows = []
    for (design, outcome), result in results.items():
        p = plan.get((design, outcome))
        d = decomposition(result)
        row = {"design": design, "outcome": outcome, "outcome_role": result.row["outcome_role"], **d}
        df = d["n_clusters"] - 1
        row["mde_realized_per_pp"] = support.minimum_detectable_effect(d["se_cr1"], df)
        if p:
            row |= p
            row["ss_matches_plan"] = math.isclose(p["ss_plan"], d["x_identifying_ss"], rel_tol=1e-5)
            row["ratio_residual_variance"] = d["sigma_realized"] ** 2 / p["sigma_plan"] ** 2
            row["design_effect_realized"] = d["se_cr1"] ** 2 / p["se_plan_d1"] ** 2
            # The variance predicted at D = 1 includes the pre-specified Moulton factor, floored at 1 as in
            # design.run (base = max(1, moulton)); it is 1 for designs without one.
            base = max(1.0, p["moulton_factor"]) if p["moulton_factor"] is not None else 1.0
            row["design_effect_product"] = (row["ratio_residual_variance"] * d["ratio_heteroskedasticity"] * d["ratio_clustering"]
                                            * p["ss_plan"] / d["x_identifying_ss"] / base)
            row["planned_basis"] = ("predicted SE with the Moulton factor" if (p["moulton_factor"] or 1.0) > 1.0
                                    else "predicted SE, design effect 1")
        for key in ("se_iid", "se_hc1", "se_cr1", "se_plan_d1", "se_plan_d2", "mde_realized_per_pp", "mde_plan_d1", "mde_plan_d2"):
            if row.get(key) is not None:
                row[f"{key}_x1000"] = SCALE * row[key]
        rows.append(row)
    return rows


def information(results: dict[tuple[str, str], Result]) -> list[dict]:
    """Information multiples for the stated targets on the observed scale and at lambda = 0.495."""
    rows = []
    for outcome, targets in TARGETS.items():
        r = results[("S1", outcome)].row
        df = r["n_clusters"] - 1
        factor = support.t_quantile(0.975, df) + support.t_quantile(0.80, df)
        se = r["se_cr1"]
        for target, basis in targets:
            for lam in RELIABILITIES:
                observed = lam * target  # the observed-scale association that corresponds to the target under classical error
                se_target = observed / factor
                k = (se / se_target) ** 2
                # k is a multiple of identifying information for one conventional CR1 test, not a literal count of
                # additional units, samples or survey waves.
                rows.append({"outcome": outcome, "target_per_pp": target, "target_x1000": SCALE * target, "basis": basis,
                             "assumed_reliability": lam, "observed_scale_target_x1000": SCALE * observed,
                             "se_cr1_x1000": SCALE * se, "mde_realized_x1000": SCALE * factor * se,
                             "se_needed_x1000": SCALE * se_target, "information_multiple": k,
                             "residual_exposure_sd_needed_pp": r["x_residual_sd"] * math.sqrt(k),
                             "calculation": "approximate conventional CR1 planning calculation for a single t-test, t(26), 80% "
                                            "power; not the power of the Holm-adjusted, bootstrap-confirmed or joint "
                                            "intersection-union procedures",
                             "assumptions": "same design effect, residual variance and 27 clusters; added information "
                                            "independent of the current sample; classical error at lambda < 1; k is not a "
                                            "number of additional units, samples or survey waves"})
    return rows


def reliability_mde(results: dict[tuple[str, str], Result]) -> list[dict]:
    rows = []
    for outcome in ("prod_hour", "hours", "ghg", "persons"):
        r = results[("S1", outcome)].row
        df = r["n_clusters"] - 1
        mde = support.minimum_detectable_effect(r["se_cr1"], df)
        for lam in claims.RELIABILITIES:
            rows.append({"outcome": outcome, "assumed_reliability": lam, "mde_observed_x1000": SCALE * mde,
                         "mde_true_adoption_x1000": SCALE * mde / lam,
                         "ci_halfwidth_true_adoption_x1000": SCALE * (r["ci_high"] - r["ci_low"]) / 2 / lam,
                         "note": "conditional on classical measurement error; lambda = 0.495 is an upper bound from a 288-unit "
                                 "diagnostic sample, not a bound for S1"})
    return rows


def composition(results: dict[tuple[str, str], Result]) -> list[dict]:
    """Shares of the identifying variation, residual variation and score variation by industry class (S1)."""
    rows = []
    for outcome in models.OUTCOMES:
        res = results[("S1", outcome)]
        xt, e = res.fit.x_tilde[:, 0], res.fit.resid
        u = xt * e
        for name, members in dr.CLASSES.items():
            inside = np.array([ind in members for ind in res.industries])
            rows.append({"outcome": outcome, "class": name, "industries": " ".join(members), "n_units": int(inside.sum()),
                         "share_units": float(inside.mean()), "share_identifying_variation": float((xt[inside] ** 2).sum() / (xt @ xt)),
                         "share_residual_variance": float((e[inside] ** 2).sum() / (e @ e)),
                         "share_score_squares": float((u[inside] ** 2).sum() / (u @ u))})
    return rows


def clusters(label: str, result: Result, loo: dict[str, float] | None = None) -> list[dict]:
    """Per country: units, exposure leverage (share of sum x~^2), score s_g and its share of the CR1 meat."""
    levels, s = models.scores(result)
    xt = result.fit.x_tilde[:, 0]
    ss = float(xt @ xt)
    rows = []
    se = result.row["se_cr1"]
    for c, sg in zip(levels, s):
        inside = np.array([country == c for country in result.countries])
        row = {"model": label, "outcome": result.row["outcome"], "country": c, "n_units": int(inside.sum()),
               "exposure_leverage": float((xt[inside] ** 2).sum() / ss), "score": float(sg),
               "score_share_of_meat": float(sg**2 / (s @ s)), "score_sign": "+" if sg > 0 else "-"}
        if loo is not None and c in loo:
            row["estimate_without_x1000"] = SCALE * loo[c]
            row["change_over_se"] = (loo[c] - result.row["estimate"]) / se
        rows.append(row)
    return rows


def influence(label: str, result: Result) -> list[dict]:
    """Exact leave-one-observation-out change of the coefficient for every observation (DFBETA, `estimation`)."""
    f = result.fit
    change = est.leave_one_out_change(f)
    lev = est.leverage(f)
    xt = f.x_tilde[:, 0]
    se = result.row["se_cr1"]
    rows = []
    for i, o in enumerate(result.obs):
        rows.append({"model": label, "outcome": result.row["outcome"], "country": o["country"], "industry": o["industry"],
                     "period": o["period"], "exposure": o["x"], "outcome_value": float(result.y[i]),
                     "residual_exposure": float(xt[i]), "residual": float(f.resid[i]),
                     "share_of_identifying_variation": float(xt[i] ** 2 / (xt @ xt)), "leverage": float(lev[i]),
                     "change_in_estimate_x1000": SCALE * float(change[i]), "change_over_se_cr1": float(change[i] / se)})
    return rows


def influence_summary(rows: list[dict]) -> list[dict]:
    out = []
    for key in sorted({(r["model"], r["outcome"]) for r in rows}):
        rs = [r for r in rows if (r["model"], r["outcome"]) == key]
        top = max(rs, key=lambda r: abs(r["change_over_se_cr1"]))
        out.append({"model": key[0], "outcome": key[1], "n_obs": len(rs),
                    "n_over_half_se": sum(abs(r["change_over_se_cr1"]) > 0.5 for r in rs),
                    "n_over_one_se": sum(abs(r["change_over_se_cr1"]) > 1.0 for r in rs),
                    "top_unit": f"{top['country']} {top['industry']}", "top_change_over_se": top["change_over_se_cr1"],
                    "max_leverage": max(r["leverage"] for r in rs),
                    "max_share_of_identifying_variation": max(r["share_of_identifying_variation"] for r in rs)})
    return out
