"""Two investigations of the robustness stage.

1. GHG complete cases: the common sample (302 units) against the GHG-specific complete-case sample (316 units,
   supplementary in the econometrics stage). What the 14 added units are, how they change the identifying variation, the
   residual variance, the cluster scores and the bootstrap distribution, and how alternative inference methods read the two
   samples.
2. B-placebo productivity (exploratory): how the pre-trend warning of design B depends on single countries and observations
   and on the inference method, and how persistent productivity growth is between 2016-2019 and 2021-2024 (outcome-only).
Neither investigation changes an econometrics-stage result or adds a control to any design.
"""

from __future__ import annotations

import math

import numpy as np

from design import run as dr
from design import support
from econometrics import bootstrap, claims
from econometrics import estimation as est
from econometrics import run as er

from . import models, precision
from .models import SCALE, Spec

SEEDS = tuple(bootstrap.SEED + k for k in range(1, 11))  # numerical-stability check only
QUANTILES = (0.005, 0.025, 0.05, 0.5, 0.95, 0.975, 0.995)


def bootstrap_profile(result: models.Result, label: str) -> dict:
    """Bootstrap t-distribution at the null b = 0, Monte Carlo error and seed sensitivity of the two-sided p-value."""
    w = result.boot
    t = w.t_observed(0.0)
    tb = w.t_boot(0.0)
    finite = tb[np.isfinite(tb)]
    p = result.row["boot_rademacher_p"]
    df = result.row["n_clusters"] - 1
    out = {"sample": label, "n_obs": result.row["n_obs"], "t_observed": t, "boot_n_nonfinite": int(len(tb) - len(finite)),
           "boot_distinct_abs_t": len(np.unique(np.round(np.abs(finite), 12))), "boot_p": p,
           "boot_p_mc_se": math.sqrt(p * (1 - p) / len(tb)) if p is not None else None,
           "boot_critical_abs_t_95": float(np.quantile(np.abs(finite), 0.95)), "t26_critical_95": support.t_quantile(0.975, df),
           "boot_sd_t": float(finite.std(ddof=1))}
    for q in QUANTILES:
        out[f"boot_t_q{q * 100:g}"] = float(np.quantile(finite, q))
    # Dominant-cluster check: the country with the largest share of the CR1 meat, and t* split by the sign of
    # that country's Rademacher weight. Two separated conditional means indicate that one cluster's draw shapes t*.
    levels, s = models.scores(result)
    top = int(np.argmax(s * s))
    weights = er.cluster_draws(w.n_clusters, "rademacher")
    sign = weights[:, top]
    out |= {"top_meat_country": levels[top], "top_meat_share": float(s[top] ** 2 / (s @ s)),
            "boot_t_mean_top_weight_plus": float(tb[sign > 0].mean()), "boot_t_mean_top_weight_minus": float(tb[sign < 0].mean()),
            "boot_t_sd_within_top_sign": float(np.sqrt((tb[sign > 0].var(ddof=1) + tb[sign < 0].var(ddof=1)) / 2)),
            "boot_share_var_top_sign": float(1 - (((tb[sign > 0] - tb[sign > 0].mean()) ** 2).sum()
                                                  + ((tb[sign < 0] - tb[sign < 0].mean()) ** 2).sum())
                                         / ((tb - tb.mean()) ** 2).sum())}
    seeds = []
    for seed in SEEDS:
        draws = bootstrap.draws(w.n_clusters, bootstrap.REPLICATIONS, "rademacher", seed)
        alt = bootstrap.WildClusterRestricted(result.y, result.x, result.fit.nuisance, result.countries, draws)
        seeds.append(models.checked_p(alt, 0.0)["p"])
    valid = [s for s in seeds if s is not None]
    out |= {"seed_p_min": min(valid), "seed_p_max": max(valid), "seed_p_mean": float(np.mean(valid)), "seed_n": len(seeds)}
    return out


def ghg_samples(units: dict, s1: list[dict]) -> tuple[list[dict], list[dict]]:
    period = dr.S1_PERIOD
    own = er.own_cases(units, period, "ghg")
    common_keys = {(o["country"], o["industry"]) for o in s1}
    added = [o for o in own if (o["country"], o["industry"]) not in common_keys]
    return own, added


def missing_series(units: dict, o: dict) -> str:
    years = units[(o["country"], o["industry"])]
    missing = [name for name, column in dr.CORE.items() if dr.window_change(years, column, 2023, 2024) is None]
    return " ".join(missing)


def ghg_investigation(units: dict, s1: list[dict]) -> dict:
    own, added = ghg_samples(units, s1)
    s302 = [{"country": o["country"], "industry": o["industry"], "period": o["period"], "x": o["x"], "y": {"ghg": o["y"]["ghg"]}}
            for o in s1]
    spec = {
        "302": Spec("GHG_302", "GHG", "common sample", "S1", "primary sample", "pre-specified sample rules", "headline",
                    "common sample (302 units)", {"ghg": s302}, outcomes=("ghg",)),
        "316": Spec("GHG_316", "GHG", "GHG complete cases", "S1", "supplementary (econometrics stage)", "pre-specified sample rules",
                    "headline",
                    "GHG complete cases (316 units)", {"ghg": own}, outcomes=("ghg",)),
    }
    res = {k: models.estimate(s, "ghg", kinds=("rademacher", "webb"), variants=True, with_cv3=True) for k, s in spec.items()}
    summary, profiles = [], []
    for k, r in res.items():
        d = precision.decomposition(r)
        row = r.row
        summary.append({"sample": k, "n_obs": row["n_obs"], "n_clusters": row["n_clusters"], "estimate_x1000": row["estimate_x1000"],
                        "se_cr1_x1000": row["se_cr1_x1000"], "ci_low_x1000": row["ci_low_x1000"], "ci_high_x1000": row["ci_high_x1000"],
                        "p_cr1": row["p_cr1"], "boot_rademacher_p": row["boot_rademacher_p"], "boot_webb_p": row["boot_webb_p"],
                        "se_hc1_x1000": SCALE * row["se_hc1"], "p_hc1": row["p_hc1"], "se_twoway_x1000": SCALE * row["se_twoway"],
                        "p_twoway": row["p_twoway"], "se_cv3_x1000": SCALE * row["se_cv3"] if row["se_cv3"] else None,
                        "p_cv3": row["p_cv3"], "x_identifying_ss": row["x_identifying_ss"], "x_residual_sd": row["x_residual_sd"],
                        "g_star_rho0": row["g_star_rho0"], "top_exposure_country": row["top_cluster"],
                        "top_exposure_country_share": row["top_cluster_share"], "sigma_realized_x100": 100 * d["sigma_realized"],
                        "clustering_s": d["clustering_s"], "ratio_heteroskedasticity": d["ratio_heteroskedasticity"],
                        "score_inverse_concentration": d["score_inverse_concentration"], "score_top_country": d["score_top_country"],
                        "score_top_country_share": d["score_top_country_share"]})
        profiles.append(bootstrap_profile(r, k))

    # the 14 added units in the 316-unit fit
    fit = res["316"].fit
    change = est.leave_one_out_change(fit)
    xt = fit.x_tilde[:, 0]
    index = {(o["country"], o["industry"]): i for i, o in enumerate(res["316"].obs)}
    units_rows = []
    for o in sorted(added, key=lambda o: (o["country"], o["industry"])):
        i = index[(o["country"], o["industry"])]
        year = units[(o["country"], o["industry"])].get(2023, {})
        units_rows.append({"country": o["country"], "industry": o["industry"],
                           "class": next(n for n, m in dr.CLASSES.items() if o["industry"] in m),
                           "missing_2023_2024_change": missing_series(units, o), "exposure_change_pp": o["x"],
                           "ghg_change_x100": 100 * o["y"]["ghg"], "ghg_2023_mt": (year.get("ghg_t") or 0) / 1e6,
                           "residual_exposure_pp": float(xt[i]), "share_of_identifying_variation_316": float(xt[i] ** 2 / (xt @ xt)),
                           "residual_x100": 100 * float(fit.resid[i]), "change_in_estimate_if_dropped_x1000": SCALE * float(change[i]),
                           "change_over_se_cr1": float(change[i] / res["316"].row["se_cr1"])})
    # adding the units one at a time to the common sample
    stepwise = []
    for o in sorted(added, key=lambda o: (o["country"], o["industry"])):
        s = Spec("GHG_302_plus", "GHG", f"302 +{o['country']} {o['industry']}", "S1", "diagnostic", "", "headline", "",
                 {"ghg": s302 + [o]}, outcomes=("ghg",))
        r = models.estimate(s, "ghg").row
        stepwise.append({"added_unit": f"{o['country']} {o['industry']}", "n_obs": r["n_obs"], "estimate_x1000": r["estimate_x1000"],
                         "se_cr1_x1000": r["se_cr1_x1000"], "p_cr1": r["p_cr1"], "boot_p": r["boot_rademacher_p"]})
    # leave one country out in both samples, and the cluster scores
    loo, cluster_rows = [], []
    for k, s in spec.items():
        values = {}
        for c in sorted({o["country"] for o in s.samples["ghg"]}):
            sub = Spec(f"GHG_{k}_without_{c}", "GHG", f"{k} without {c}", "S1", "diagnostic", "", "headline", "",
                       {"ghg": [o for o in s.samples["ghg"] if o["country"] != c]}, outcomes=("ghg",))
            r = models.estimate(sub, "ghg").row
            values[c] = r["estimate"]
            loo.append({"sample": k, "dropped_country": c, "n_obs": r["n_obs"], "estimate_x1000": r["estimate_x1000"],
                        "se_cr1_x1000": r["se_cr1_x1000"], "p_cr1": r["p_cr1"], "boot_p": r["boot_rademacher_p"],
                        "cr1_rejects": r["p_cr1"] < 0.05,
                        "boot_rejects": r["boot_rademacher_p"] is not None and r["boot_rademacher_p"] < 0.05,
                        "methods_disagree": (r["p_cr1"] < 0.05) != (r["boot_rademacher_p"] is not None and r["boot_rademacher_p"] < 0.05)})
        cluster_rows += precision.clusters(f"GHG {k} units", res[k], values)
    influence_rows = precision.influence("GHG 316 units", res["316"])
    return {"summary": summary, "profiles": profiles, "units": units_rows, "stepwise": stepwise, "loo": loo,
            "clusters": cluster_rows, "influence": influence_rows, "results": res}


def placebo_investigation(units: dict, eligibility: dict) -> dict:
    """Exploratory diagnostics of the B-placebo productivity result (warning rule unchanged; nothing added to design B)."""
    from .grid import observations

    obs = observations(units, "B_placebo", eligibility)
    b_obs = {(o["country"], o["industry"]): o for o in observations(units, "B", eligibility)}
    spec = Spec("B_placebo", "R15", "B-placebo (2021 level, 2016→2019 growth)", "B_placebo", "falsification (econometrics stage)",
                "pre-specified falsification test", "headline", "B sample", {o: obs for o in models.OUTCOMES})
    res = {o: models.estimate(spec, o, kinds=("rademacher", "webb"), variants=True, with_cv3=o == "prod_hour")
           for o in models.OUTCOMES}
    holm_cr1 = claims.holm([res[o].row["p_cr1"] for o in er.PRIMARY])
    holm_boot = claims.holm([res[o].row["boot_rademacher_p"] for o in er.PRIMARY])
    r = res["prod_hour"].row
    # Pre-trend warning rule: a warning when EITHER Holm-adjusted p-value is below 0.05; each method's rejection is shown
    # separately.
    def warning_rule(p: float) -> str:
        return ("pre-trend warning rule (warning if either Holm-adjusted p < 0.05): "
                + ("below 0.05" if p < claims.FAMILY_LEVEL else "not below 0.05"))

    inference = [{"method": m, "p_two_sided": p, "note": note} for m, p, note in (
        ("CR1, t(26)", r["p_cr1"], "pre-specified"), ("WCR bootstrap, Rademacher", r["boot_rademacher_p"], "pre-specified"),
        ("Holm-adjusted CR1 (family of three)", holm_cr1[0], warning_rule(holm_cr1[0])),
        ("Holm-adjusted bootstrap (family of three)", holm_boot[0], warning_rule(holm_boot[0])),
        ("WCR bootstrap, Webb", r["boot_webb_p"], "sensitivity (pre-specified)"), ("HC1, t(N-K)", r["p_hc1"], "not for claims"),
        ("two-way country and industry, t(11)", r["p_twoway"] if r["twoway_variance_positive"] else None,
         "not for claims" if r["twoway_variance_positive"] else
         "not for claims; the two-way variance estimate is negative ("
         + f"{SCALE ** 2 * r['twoway_variance']:.2f}".replace("-", "−")
         + " in squared table units), so no standard error or p-value exists"),
        ("CV3 cluster jackknife, t(26)", r["p_cv3"], "exploratory"))]
    loo = []
    for c in sorted({o["country"] for o in obs}):
        sub = [o for o in obs if o["country"] != c]
        s = Spec(f"B_placebo_without_{c}", "R15", f"without {c}", "B_placebo", "exploratory", "exploratory diagnostic", "headline", "",
                 {o: sub for o in er.PRIMARY}, outcomes=er.PRIMARY)
        rr = {o: models.estimate(s, o).row for o in er.PRIMARY}
        hc = claims.holm([rr[o]["p_cr1"] for o in er.PRIMARY])
        hb = claims.holm([rr[o]["boot_rademacher_p"] for o in er.PRIMARY])
        loo.append({"dropped_country": c, "n_obs": rr["prod_hour"]["n_obs"], "estimate_x1000": rr["prod_hour"]["estimate_x1000"],
                    "p_cr1": rr["prod_hour"]["p_cr1"], "boot_p": rr["prod_hour"]["boot_rademacher_p"], "holm_p_cr1": hc[0],
                    "holm_p_boot": hb[0], "holm_cr1_rejects": hc[0] < claims.FAMILY_LEVEL,
                    "holm_boot_rejects": hb[0] < claims.FAMILY_LEVEL,
                    "warning_either": hc[0] < claims.FAMILY_LEVEL or hb[0] < claims.FAMILY_LEVEL,
                    "warning_both": hc[0] < claims.FAMILY_LEVEL and hb[0] < claims.FAMILY_LEVEL})
    # persistence of growth across the two windows, after country and industry effects (outcome-only; no exposure)
    persistence = []
    pairs = [(o, b_obs[(o["country"], o["industry"])]) for o in obs if (o["country"], o["industry"]) in b_obs]
    fe = support.FixedEffects(est.dummies(models.factors("country+industry", [p for p, _ in pairs]), len(pairs)))
    for outcome in ("prod_hour", "gva_real", "hours", "ghg"):
        pre = fe.residual([p["y"][outcome] for p, _ in pairs])
        post = fe.residual([b["y"][outcome] for _, b in pairs])
        persistence.append({"outcome": outcome, "n_units": len(pairs), "window_pre": "2016→2019 (cumulative)",
                            "window_post": "2021→2024 (cumulative)", "correlation_after_fe": float(pre @ post / math.sqrt((pre @ pre) * (post @ post))),
                            "slope_post_on_pre": float(pre @ post / (pre @ pre)),
                            "note": "outcome-only description; no exposure, no control added to design B"})
    clusters = precision.clusters("B-placebo", res["prod_hour"],
                                  {row["dropped_country"]: row["estimate_x1000"] / SCALE for row in loo})
    return {"inference": inference, "loo": loo, "persistence": persistence, "clusters": clusters,
            "influence": precision.influence("B-placebo", res["prod_hour"]), "results": res,
            "holm": {"cr1": holm_cr1, "boot": holm_boot}}
