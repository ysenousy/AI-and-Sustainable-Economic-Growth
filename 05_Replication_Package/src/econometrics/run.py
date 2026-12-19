"""Econometric analysis (`python -m aise econometrics`) under the pre-specified analysis plan.

Order of work:
1. Verify the data version (every recorded input file against its SHA-256) and read the design eligibility lists
   (`plan.plan_eligibility`). Remove every 2025 row before any sample is built; refuse deferred designs (S2, A, A2, T25) and
   the TAR exposure (`plan.require_estimable`).
2. Primary specification S1 on its common sample (302 units): all seven outcomes and hours per person, CR1 by country
   with t(26), the wild cluster restricted bootstrap (Rademacher, 9,999 replications, seed 20261212; Webb as a
   sensitivity), Holm across the three primary outcomes, the labour-input criterion with its reliability sensitivity and
   tipping points (hours; persons reported the same way as headcount), and the intersection-union joint claim.
3. Inference reported but not used for claims: HC1, two-way clustering by country and industry, leave one country out,
   exact leave-one-out influence; own-complete-case samples; a descriptive regression without fixed effects.
4. Secondary designs B' and B, falsification P1 and B-placebo (Holm within their own families), and the pre-period control
   R9 for an outcome whose P1 test rejects.
5. Exploratory analyses: joint outcome classification, slopes by industry class, and hours per person.
6. Support diagnostics of every estimated sample, the accounting identities, sample manifests, tables, a JSON summary and an
   output manifest with SHA-256.
The rest of the robustness grid (R1-R7, R9 unless triggered, R10, R11, R13) and the robustness designs of R14 (S3, C,
A_to2024, A2_to2024) are estimated in the robustness stage (`python -m aise robustness`). Leave-one-country-out (R8) and the
inference variants of R12 are part of the inference reporting and are run here.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from aise.config import ProjectConfig
from design import run as dr
from design import support
from aise.inputs import PANEL_FILE, load_sample, sha256_file, verify_inputs

from . import bootstrap, claims
from . import estimation as est
from . import plan

TABLES = Path("results") / "tables"
MANIFEST = Path("results") / "econometrics_outputs_manifest.csv"
SUMMARY = Path("results") / "econometrics_model_summaries.json"

OUTCOMES = dr.OUTCOMES + ("hours_per_person",)
PRIMARY = dr.PRIMARY_OUTCOMES
LABOUR = ("hours", "persons")
LABEL = {
    "prod_hour": "Real GVA per hour worked", "hours": "Hours worked (labour input)", "ghg": "Total GHG emissions",
    "persons": "Persons employed (headcount)", "gva_real": "Real GVA", "ghg_intensity": "GHG intensity (GHG / real GVA)",
    "prod_person": "Real GVA per person employed", "hours_per_person": "Hours per person employed",
    "pattern_J": "1{pattern J}",
}
ROLE = {
    "prod_hour": "primary", "hours": "primary", "ghg": "primary", "persons": "secondary (headcount, important)",
    "gva_real": "secondary", "ghg_intensity": "secondary", "prod_person": "secondary", "hours_per_person": "exploratory",
    "pattern_J": "exploratory (joint classification)",
}
NEEDS = {"prod_hour": ("gva_real", "hours"), "hours": ("hours",), "ghg": ("ghg",), "persons": ("persons",),
         "gva_real": ("gva_real",), "ghg_intensity": ("ghg", "gva_real"), "prod_person": ("gva_real", "persons"),
         "hours_per_person": ("hours", "persons")}
DERIVED = {"prod_hour": ("gva_real", "hours"), "ghg_intensity": ("ghg", "gva_real"), "prod_person": ("gva_real", "persons"),
           "hours_per_person": ("hours", "persons")}
ESTIMATED_DESIGNS = ("S1", "P1", "B_prime", "B", "B_placebo")
ROBUSTNESS_DESIGNS = ("S3", "C", "A_to2024", "A2_to2024")
TAUS = (0.01, 0.005, 0.02)  # near-zero threshold of the joint classification and its sensitivity values
CATEGORIES = ("up", "near zero", "down")
SCALE = 1000.0  # coefficient per pp -> log points x 100 per 10 pp
KINDS = ("rademacher", "webb")
EXPECTED_S1 = {"n_obs": 302, "n_clusters": 27, "n_industries": 12}


# ---------------------------------------------------------------------------------------------------------------- samples

def units_to_2024(rows: list[dict]) -> tuple[dict, int]:
    """Index the main-sample rows by unit after removing every year after 2024 (no 2025 outcome or exposure can enter)."""
    kept = [r for r in rows if r["year"] <= plan.LAST_YEAR]
    return dr.index_units(kept), len(rows) - len(kept)


def with_extra_outcomes(obs: list[dict]) -> list[dict]:
    for o in obs:
        o["y"]["hours_per_person"] = o["y"]["hours"] - o["y"]["persons"]
    return obs


def build(units: dict, key: str, eligibility: dict, sample: str = "main") -> tuple[dr.Design, list[dict]]:
    spec = plan.design(key)
    plan.require_estimable(spec, "headline", eligibility)
    return spec, with_extra_outcomes(dr.observations(units, spec, "headline", sample))


def own_cases(units: dict, period: dr.Period, outcome: str) -> list[dict]:
    """Units with the exposure and the core changes that this outcome needs (not the four of the common sample)."""
    out = []
    for (country, industry), years in sorted(units.items()):
        x = dr.exposure_value(years, dr.EXPOSURE_COLUMNS["headline"], period.exposure)
        if x is None:
            continue
        core = {name: dr.window_change(years, dr.CORE[name], *period.window) for name in NEEDS[outcome]}
        if any(v is None for v in core.values()):
            continue
        value = core[DERIVED[outcome][0]] - core[DERIVED[outcome][1]] if outcome in DERIVED else core[outcome]
        out.append({"country": country, "industry": industry, "period": period.label, "x": x, "y": {outcome: value}})
    return out


def sample_sha256(obs: list[dict]) -> str:
    lines = sorted(f"{o['country']}|{o['industry']}|{o['period']}" for o in obs)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


_DRAWS: dict[tuple[int, str], np.ndarray] = {}


def cluster_draws(n_clusters: int, kind: str) -> np.ndarray:
    """The same weights for every model, outcome and null value with this number of clusters (seed 20261212)."""
    key = (n_clusters, kind)
    if key not in _DRAWS:
        _DRAWS[key] = bootstrap.draws(n_clusters, bootstrap.REPLICATIONS, kind, bootstrap.SEED)
    return _DRAWS[key]


class Model:
    """One estimation sample with its regressor, fixed effects (country and industry, plus optional controls) and clusters."""

    def __init__(self, key: str, design: str, sample: str, obs: list[dict], extra: tuple = (), controls: str = ""):
        if len(obs) < 3:
            raise est.EstimationError(f"{key}: fewer than three observations")
        self.key, self.design, self.sample, self.obs = key, design, sample, obs
        self.countries = [o["country"] for o in obs]
        self.industries = [o["industry"] for o in obs]
        self.x = [o["x"] for o in obs]
        self.matrix = est.dummies([self.countries, self.industries], len(obs), extra)
        self.fixed_effects = "country, industry" + (f"; control: {controls}" if controls else "")
        self.sha = sample_sha256(obs)

    def y(self, outcome: str) -> list[float]:
        return [o["y"][outcome] for o in self.obs]

    def describe(self) -> dict:
        return {"model": self.key, "design": self.design, "sample": self.sample, "exposure": "headline (E_AI_TANY, pp)",
                "period": " | ".join(sorted({o["period"] for o in self.obs})), "n_obs": len(self.obs),
                "n_units": len({(o["country"], o["industry"]) for o in self.obs}), "n_clusters": len(set(self.countries)),
                "n_industries": len(set(self.industries)), "fixed_effects": self.fixed_effects, "cluster": "country",
                "weights": "none", "sample_sha256": self.sha}


def estimate(model: Model, outcome: str, kinds: tuple[str, ...] = ("rademacher",), variants: bool = True):
    """Coefficient on the exposure with CR1 inference, optional HC1 and two-way variants, and WCR bootstrap p-values at 0."""
    y = model.y(outcome)
    f = est.fit(y, model.x, model.matrix, names=("exposure",))
    g = est.n_clusters(model.countries)
    b = float(f.coef[0])
    cr1 = est.inference(b, float(est.cluster_vcov(f, model.countries)[0, 0]), g - 1)
    row = dict(model.describe(), outcome=outcome, outcome_label=LABEL[outcome], outcome_role=ROLE[outcome],
               fe_rank=f.nuisance.rank, k_parameters=f.k, df_resid=f.df_resid, df_t=g - 1,
               estimate=b, se_cr1=cr1.se, t_cr1=cr1.t, p_cr1=cr1.p_two_sided, ci_low=cr1.ci_low, ci_high=cr1.ci_high,
               estimate_x1000=SCALE * b, se_cr1_x1000=SCALE * cr1.se, ci_low_x1000=SCALE * cr1.ci_low,
               ci_high_x1000=SCALE * cr1.ci_high)
    if variants:
        hc = est.inference(b, float(est.hc1_vcov(f)[0, 0]), f.df_resid)
        df_tw = min(g, len(set(model.industries))) - 1
        tw_var = float(est.twoway_vcov(f, model.countries, model.industries)[0, 0])
        tw = est.inference(b, tw_var, df_tw)
        row |= {"se_hc1": hc.se, "p_hc1": hc.p_two_sided, "ci_low_hc1": hc.ci_low, "ci_high_hc1": hc.ci_high,
                "se_twoway": tw.se, "p_twoway": tw.p_two_sided, "ci_low_twoway": tw.ci_low, "ci_high_twoway": tw.ci_high,
                "df_twoway": df_tw, "twoway_variance_positive": tw_var > 0}
    boots = {}
    for kind in kinds:
        w = bootstrap.WildClusterRestricted(y, model.x, f.nuisance, model.countries, cluster_draws(g, kind))
        if not (math.isclose(w.beta, b, rel_tol=1e-9, abs_tol=1e-14) and math.isclose(w.se, cr1.se, rel_tol=1e-9)):
            raise AssertionError(f"{model.key} {outcome}: bootstrap and CR1 disagree on the estimate or its standard error")
        row |= {f"boot_{kind}_p_two_sided": w.p_value(0.0), f"boot_{kind}_p_greater0": w.p_value(0.0, "greater"),
                f"boot_{kind}_p_less0": w.p_value(0.0, "less")}
        boots[kind] = w
    return row, f, boots


def add_holm(results: dict, outcomes: tuple[str, ...], keys: tuple[str, ...]) -> None:
    for key in keys:
        adjusted = claims.holm([results[o][0][key] for o in outcomes])
        for o, value in zip(outcomes, adjusted):
            results[o][0][f"holm_{key}"] = value


# ---------------------------------------------------------------------------------------------------------------- primary

def primary(units: dict, eligibility: dict) -> dict:
    spec, obs = build(units, "S1", eligibility)
    model = Model("S1", "S1", "common sample (exposure and all four core changes)", obs)
    results = {o: estimate(model, o, kinds=KINDS) for o in OUTCOMES}
    add_holm(results, PRIMARY, ("p_cr1", "boot_rademacher_p_two_sided", "boot_webb_p_two_sided"))
    for o in OUTCOMES:
        row = results[o][0]
        row["design_role"] = spec.role
        if o in PRIMARY:
            row["distinguishable_from_zero"] = claims.distinguishable(row["holm_p_cr1"], row["holm_boot_rademacher_p_two_sided"])
            row["reading"] = ("statistically distinguishable from zero (Holm-adjusted CR1 and bootstrap p < 0.05)"
                              if row["distinguishable_from_zero"] else
                              "not distinguishable from zero: the 95% interval is reported as a bound")
        else:
            row["reading"] = "not part of the primary family: unadjusted, no confirmatory claim"
    return {"spec": spec, "model": model, "obs": obs, "results": results}


def labour(results: dict) -> dict:
    """Labour-input criterion: case table, reliability sensitivity, tipping points and the reliability grid for hours and persons."""
    cases, sensitivity, tipping, grid = [], [], [], []
    for outcome in LABOUR:
        row, _, boots = results[outcome]
        lower, upper = row["ci_low"], row["ci_high"]
        status = ("pre-specified claim: labour input" if outcome == "hours"
                  else "secondary: employment headcount; same rules, no confirmatory claim")
        for kind, w in boots.items():
            role = "claim" if kind == "rademacher" else "sensitivity (Webb weights)"

            def p_of(null: float, w=w) -> float:
                return w.p_value(null, "greater")

            base = {"outcome": outcome, "measure": LABEL[outcome], "status": status, "bootstrap": kind, "bootstrap_role": role}
            for margin in claims.MARGINS:
                key = claims.case(lower, upper, margin)
                p = p_of(-margin)
                cases.append(dict(base, margin=margin, margin_role="proposed" if margin == claims.MARGIN else "sensitivity",
                                  lower_bound=lower, upper_bound=upper, case=key, boot_p_greater_at_minus_margin=p,
                                  reading=claims.case_reading(key, p)))
            for r in claims.reliability_rows(lower, p_of):
                sensitivity.append(dict(base, **r))
            for margin in claims.MARGINS:
                tipping.append(dict(base, **claims.tipping_point(lower, margin, p_of)))
            if kind == "rademacher":
                for margin in claims.MARGINS:
                    for value in claims.GRID:
                        p = p_of(-value * margin)
                        grid.append(dict(base, margin=margin, assumed_reliability=value, threshold=-value * margin,
                                         cr1_condition=lower > -value * margin, boot_p_greater=p,
                                         passes=lower > -value * margin and p < claims.ONE_SIDED_LEVEL))
    return {"cases": cases, "sensitivity": sensitivity, "tipping": tipping, "grid": grid}


def joint(results: dict) -> list[dict]:
    """Joint claim: intersection-union rule on the S1 common sample, at every margin and assumed reliability."""
    prod_row, _, prod_boot = results["prod_hour"]
    ghg_row, _, ghg_boot = results["ghg"]
    hours_row, _, hours_boot = results["hours"]
    rows = []
    for kind in KINDS:
        prod = {"lower": prod_row["ci_low"], "boot_p_greater0": prod_boot[kind].p_value(0.0, "greater")}
        ghg = {"upper": ghg_row["ci_high"], "boot_p_less0": ghg_boot[kind].p_value(0.0, "less")}
        for margin in claims.MARGINS:
            for value in claims.RELIABILITIES:
                threshold = support.observed_threshold(margin, value)
                p = hours_boot[kind].p_value(threshold, "greater")
                hours_pass = support.passes_preservation(hours_row["ci_low"], p, margin, value)
                outcome = claims.joint_claim(prod, hours_pass, ghg)
                if outcome["holds"]:
                    text = "holds on the observed scale" if value == 1.0 else f"passes the sensitivity check assuming lambda = {value:g}"
                else:
                    text = f"not made: fails on {outcome['failing_components']}"
                role = ("pre-specified claim" if margin == claims.MARGIN and kind == "rademacher" and value == 1.0
                        else "reliability qualification" if margin == claims.MARGIN and kind == "rademacher"
                        else "sensitivity")
                rows.append({"bootstrap": kind, "margin": margin, "assumed_reliability": value, "role": role,
                             "prod_lower": prod["lower"], "prod_boot_p_greater0": prod["boot_p_greater0"],
                             "hours_lower": hours_row["ci_low"], "hours_threshold": threshold, "hours_boot_p_greater": p,
                             "ghg_upper": ghg["upper"], "ghg_boot_p_less0": ghg["boot_p_less0"], **outcome, "wording": text})
    return rows


# ---------------------------------------------------------------------------------------------------------------- inference

def variants(units: dict, primary_out: dict) -> list[dict]:
    """Long table of the inference variants and samples for each S1 outcome; only the first row of each outcome is a claim basis."""
    rows = []
    period = primary_out["spec"].periods[0]
    model = primary_out["model"]
    keep = ("outcome", "outcome_label", "outcome_role", "n_obs", "n_clusters", "estimate", "estimate_x1000")
    for outcome in OUTCOMES:
        r = primary_out["results"][outcome][0]
        base = {k: r[k] for k in keep}
        rows.append(dict(base, variant="CR1 by country, t(26) (claims)", se=r["se_cr1"], ci_low=r["ci_low"],
                         ci_high=r["ci_high"], p=r["p_cr1"], note=""))
        rows.append(dict(base, variant="WCR bootstrap, Rademacher (claims)", se=None, ci_low=None, ci_high=None,
                         p=r["boot_rademacher_p_two_sided"], note="two-sided symmetric p-value"))
        rows.append(dict(base, variant="WCR bootstrap, Webb (sensitivity)", se=None, ci_low=None, ci_high=None,
                         p=r["boot_webb_p_two_sided"], note="two-sided symmetric p-value"))
        rows.append(dict(base, variant="HC1, t(N-K) (not for claims)", se=r["se_hc1"], ci_low=r["ci_low_hc1"],
                         ci_high=r["ci_high_hc1"], p=r["p_hc1"], note="ignores within-country dependence"))
        rows.append(dict(base, variant="two-way: country and industry, t(11) (not for claims)", se=r["se_twoway"],
                         ci_low=r["ci_low_twoway"], ci_high=r["ci_high_twoway"], p=r["p_twoway"],
                         note="12 industry clusters" + ("" if r["twoway_variance_positive"] else "; variance not positive")))
        own = own_cases(units, period, outcome)
        own_model = Model(f"S1_own_{outcome}", "S1", f"own complete cases ({outcome})", own)
        o_row, _, _ = estimate(own_model, outcome, kinds=("rademacher",), variants=False)
        rows.append(dict(base, variant="own complete cases, CR1 (supplementary)", n_obs=o_row["n_obs"],
                         n_clusters=o_row["n_clusters"], estimate=o_row["estimate"], estimate_x1000=o_row["estimate_x1000"],
                         se=o_row["se_cr1"], ci_low=o_row["ci_low"], ci_high=o_row["ci_high"], p=o_row["p_cr1"],
                         note=f"WCR p {o_row['boot_rademacher_p_two_sided']:.3f}; {o_row['n_obs'] - len(model.obs):+d} units against the common sample"))
        f = est.fit(model.y(outcome), model.x, np.ones((len(model.obs), 1)))
        d = est.inference(float(f.coef[0]), float(est.cluster_vcov(f, model.countries)[0, 0]), len(set(model.countries)) - 1)
        rows.append(dict(base, variant="descriptive: no fixed effects, CR1 (no claims)",
                         estimate=d.estimate, estimate_x1000=SCALE * d.estimate, se=d.se, ci_low=d.ci_low, ci_high=d.ci_high,
                         p=d.p_two_sided, note="pooled cross-section of changes; intercept only"))
    for r in rows:
        for k in ("se", "ci_low", "ci_high"):
            r[f"{k}_x1000"] = None if r.get(k) is None else SCALE * r[k]
    return rows


def classification_flags(results: dict, hours_kind: str = "rademacher") -> dict:
    """The classifications that leave-one-country-out compares: Holm status of each primary outcome, hours case, joint claim."""
    hours_row, _, hours_boot = results["hours"]
    p_margin = hours_boot[hours_kind].p_value(-claims.MARGIN, "greater")
    hours_case = claims.case(hours_row["ci_low"], hours_row["ci_high"])
    hours_pass = support.passes_preservation(hours_row["ci_low"], p_margin, claims.MARGIN)
    prod_row, _, prod_boot = results["prod_hour"]
    ghg_row, _, ghg_boot = results["ghg"]
    j = claims.joint_claim({"lower": prod_row["ci_low"], "boot_p_greater0": prod_boot[hours_kind].p_value(0.0, "greater")},
                           hours_pass, {"upper": ghg_row["ci_high"], "boot_p_less0": ghg_boot[hours_kind].p_value(0.0, "less")})
    out = {f"distinguishable_{o}": claims.distinguishable(results[o][0]["holm_p_cr1"],
                                                           results[o][0]["holm_boot_rademacher_p_two_sided"]) for o in PRIMARY}
    out |= {"hours_case": hours_case, "hours_reading": claims.case_reading(hours_case, p_margin),
            "hours_boot_p_at_minus_margin": p_margin, "joint_holds": j["holds"]}
    return out


def leave_one_country_out(primary_out: dict) -> list[dict]:
    full = classification_flags(primary_out["results"])
    rows = []
    for country in sorted(set(primary_out["model"].countries)):
        sub = [o for o in primary_out["obs"] if o["country"] != country]
        model = Model(f"S1_without_{country}", "S1", f"common sample without {country}", sub)
        results = {o: estimate(model, o, kinds=("rademacher",), variants=False) for o in PRIMARY}
        add_holm(results, PRIMARY, ("p_cr1", "boot_rademacher_p_two_sided"))
        flags = classification_flags(results)
        changed = [k for k in full if k != "hours_boot_p_at_minus_margin" and flags[k] != full[k]]
        for o in PRIMARY:
            r = results[o][0]
            rows.append({"dropped_country": country, "outcome": o, "n_obs": r["n_obs"], "n_clusters": r["n_clusters"],
                         "estimate": r["estimate"], "estimate_x1000": r["estimate_x1000"], "se_cr1": r["se_cr1"],
                         "ci_low_x1000": r["ci_low_x1000"], "ci_high_x1000": r["ci_high_x1000"], "p_cr1": r["p_cr1"],
                         "boot_p_two_sided": r["boot_rademacher_p_two_sided"], "holm_p_cr1": r["holm_p_cr1"],
                         "holm_boot_p": r["holm_boot_rademacher_p_two_sided"],
                         "distinguishable": flags[f"distinguishable_{o}"],
                         "hours_case": flags["hours_case"] if o == "hours" else None,
                         "hours_reading": flags["hours_reading"] if o == "hours" else None,
                         "joint_holds": flags["joint_holds"], "classification_changed": "; ".join(changed) or "none"})
    return rows


def influence(primary_out: dict, top: int = 5) -> list[dict]:
    """Exact leave-one-observation-out changes of each S1 coefficient, relative to its CR1 standard error."""
    rows = []
    model = primary_out["model"]
    for outcome in OUTCOMES:
        row, f, _ = primary_out["results"][outcome]
        change = est.leave_one_out_change(f)
        lev = est.leverage(f)
        share = f.x_tilde[:, 0] ** 2 / float(f.x_tilde[:, 0] @ f.x_tilde[:, 0])
        order = sorted(range(len(change)), key=lambda i: -abs(change[i]))
        big = int(np.sum(np.abs(change) > 0.5 * row["se_cr1"]))
        for rank, i in enumerate(order[:top], 1):
            o = model.obs[i]
            rows.append({"outcome": outcome, "rank": rank, "country": o["country"], "industry": o["industry"],
                         "exposure_change_pp": o["x"], "outcome_value": o["y"][outcome],
                         "change_in_estimate_x1000": SCALE * change[i], "change_over_se_cr1": change[i] / row["se_cr1"],
                         "estimate_without_x1000": SCALE * (row["estimate"] + change[i]), "leverage": lev[i],
                         "share_of_identifying_variation": share[i], "n_obs_moving_estimate_over_half_se": big,
                         "max_leverage": float(lev.max())})
    return rows


# ------------------------------------------------------------------------------------------------ secondary and falsification

def design_block(units: dict, eligibility: dict, key: str, family: bool) -> dict:
    spec, obs = build(units, key, eligibility)
    model = Model(key, key, "common sample (exposure and all four core changes)", obs)
    results = {o: estimate(model, o, kinds=("rademacher",), variants=False) for o in OUTCOMES}
    if family:
        add_holm(results, PRIMARY, ("p_cr1", "boot_rademacher_p_two_sided"))
    for r, _, _ in results.values():
        r["design_role"] = spec.role
    return {"spec": spec, "model": model, "obs": obs, "results": results}


def falsification_rows(block: dict, sample_note: str = "") -> list[dict]:
    rows = []
    for outcome, (r, _, _) in block["results"].items():
        row = dict(r, sample_note=sample_note)
        if outcome in PRIMARY and "holm_p_cr1" in r:
            warn = r["holm_p_cr1"] < claims.FAMILY_LEVEL or r["holm_boot_rademacher_p_two_sided"] < claims.FAMILY_LEVEL
            row["pretrend_warning"] = warn
            row["reading"] = ("rejects at Holm-adjusted 5% (CR1 or bootstrap): pre-trend warning" if warn
                              else "does not reject at Holm-adjusted 5% (neither CR1 nor bootstrap)")
        else:
            row["reading"] = "outside the falsification family: unadjusted, descriptive"
        rows.append(row)
    return rows


def placebo_without_poland(units: dict, eligibility: dict) -> list[dict]:
    """B-placebo for the GHG outcomes without Polish units (the descriptive analysis found an unflagged Polish GHG pattern in 2017-2019)."""
    spec, obs = build(units, "B_placebo", eligibility)
    sub = [o for o in obs if o["country"] != "PL"]
    model = Model("B_placebo_without_PL", "B_placebo", "B sample without PL (GHG outcomes)", sub)
    rows = []
    for outcome in ("ghg", "ghg_intensity"):
        r, _, _ = estimate(model, outcome, kinds=("rademacher",), variants=False)
        rows.append(dict(r, design_role=spec.role, sample_note="sensitivity: without PL",
                         reading="sensitivity of the falsification test; unadjusted"))
    return rows


def pretrend_control(units: dict, eligibility: dict, outcomes: list[str]) -> list[dict]:
    """R9 for outcomes whose P1 test rejects: S1 with the unit's 2016-2019 average annual growth of the same outcome."""
    _, s1_obs = build(units, "S1", eligibility)
    _, p1_obs = build(units, "P1", eligibility)
    pre = {(o["country"], o["industry"]): o["y"] for o in p1_obs}
    obs = [o for o in s1_obs if (o["country"], o["industry"]) in pre]
    rows = []
    for outcome in outcomes:
        control = [pre[(o["country"], o["industry"])][outcome] for o in obs]
        model = Model(f"S1_R9_{outcome}", "S1", "S1 sample with 2016-2019 changes", obs, extra=(control,),
                      controls=f"2016-2019 average annual change of {outcome}")
        r, _, _ = estimate(model, outcome, kinds=("rademacher",), variants=False)
        rows.append(dict(r, design_role="robustness R9 (triggered by P1)"))
    return rows


# ---------------------------------------------------------------------------------------------------------------- exploratory

def category(value: float, tau: float) -> str:
    return "up" if value > tau else "down" if value < -tau else "near zero"


def joint_classification(primary_out: dict, units: dict) -> tuple[list[dict], list[dict]]:
    """Joint outcome classification: 27 exhaustive cells of productivity, hours and GHG changes 2023->2024; shares; linear probability model of 1{J}."""
    obs = primary_out["obs"]
    weights = {}
    for o in obs:
        value = units[(o["country"], o["industry"])].get(2019, {}).get("hours_ths")
        if value is not None and value > 0:
            weights[(o["country"], o["industry"])] = value
    cells, lpm = [], []
    for tau in TAUS:
        counts, weighted = Counter(), Counter()
        flags = []
        for o in obs:
            cell = tuple(category(o["y"][name], tau) for name in PRIMARY)
            counts[cell] += 1
            unit = (o["country"], o["industry"])
            if unit in weights:
                weighted[cell] += weights[unit]
            flags.append(1.0 if cell[0] == "up" and cell[1] in ("up", "near zero") and cell[2] == "down" else 0.0)
        total_w = sum(weights.values())
        for p in CATEGORIES:
            for h in CATEGORIES:
                for e in CATEGORIES:
                    cell = (p, h, e)
                    cells.append({"tau": tau, "tau_role": "primary" if tau == 0.01 else "sensitivity", "prod_hour": p,
                                  "hours": h, "ghg": e, "pattern_J": p == "up" and h in ("up", "near zero") and e == "down",
                                  "count": counts[cell], "share": counts[cell] / len(obs),
                                  "hours_weighted_share": weighted[cell] / total_w, "n_units": len(obs),
                                  "n_units_weighted": len(weights)})
        copies = [dict(o, y=dict(o["y"], pattern_J=v)) for o, v in zip(obs, flags)]
        model = Model(f"S1_pattern_J_tau{tau:g}", "S1", "S1 common sample", copies)
        r, _, _ = estimate(model, "pattern_J", kinds=("rademacher",), variants=False)
        lpm.append(dict(r, tau=tau, share_J=sum(flags) / len(flags),
                        reading="exploratory linear probability model; no confirmatory claim"))
    return cells, lpm


def heterogeneity(primary_out: dict) -> list[dict]:
    """Heterogeneity by industry class: separate S1 slopes for classes E, M and S with common fixed effects; CR1 Wald test of equality (F(2, G-1))."""
    model = primary_out["model"]
    obs = model.obs
    names = tuple(dr.CLASSES)
    member = {name: [1.0 if o["industry"] in dr.CLASSES[name] else 0.0 for o in obs] for name in names}
    if any(sum(member[n][i] for n in names) != 1.0 for i in range(len(obs))):
        raise AssertionError("every industry must belong to exactly one class")
    X = np.column_stack([[o["x"] * member[n][i] for i, o in enumerate(obs)] for n in names])
    g = len(set(model.countries))
    rows = []
    for outcome in OUTCOMES:
        f = est.fit(model.y(outcome), X, model.matrix, names=names)
        vcov = est.cluster_vcov(f, model.countries)
        wald = est.wald_test(f.coef, vcov, np.array([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]]), g - 1)
        for j, name in enumerate(names):
            inf = est.inference(float(f.coef[j]), float(vcov[j, j]), g - 1)
            rows.append({"outcome": outcome, "outcome_label": LABEL[outcome], "class": name,
                         "industries": " ".join(dr.CLASSES[name]), "n_obs_in_class": int(sum(member[name])),
                         "n_obs": len(obs), "n_clusters": g, "estimate": inf.estimate, "estimate_x1000": SCALE * inf.estimate,
                         "se_cr1": inf.se, "ci_low_x1000": SCALE * inf.ci_low, "ci_high_x1000": SCALE * inf.ci_high,
                         "p_cr1": inf.p_two_sided, "wald_equality_f": wald["f"], "wald_equality_p": wald["p"],
                         "wald_df": f"2, {g - 1}", "reading": "exploratory (slopes by industry class); no confirmatory claim"})
    return rows


# ---------------------------------------------------------------------------------------------------------------- checks

def identity_checks(blocks: dict[str, dict]) -> list[dict]:
    rows = []
    for name, results in blocks.items():
        for derived, (a, b) in DERIVED.items():
            if not all(k in results for k in (derived, a, b)):
                continue
            ra, rb, rd = results[a][0], results[b][0], results[derived][0]
            same = len({ra["sample_sha256"], rb["sample_sha256"], rd["sample_sha256"]}) == 1
            same_fe = len({ra["fixed_effects"], rb["fixed_effects"], rd["fixed_effects"]}) == 1 and ra["weights"] == rb["weights"] == rd["weights"]
            gap = rd["estimate"] - (ra["estimate"] - rb["estimate"])
            rows.append({"model": name, "identity": f"b_{derived} = b_{a} - b_{b}", "b_derived": rd["estimate"],
                         "b_difference": ra["estimate"] - rb["estimate"], "gap": gap, "same_sample": same,
                         "same_regressors_and_weights": same_fe, "n_obs": rd["n_obs"],
                         "result": "pass" if same and same_fe and abs(gap) < 1e-12 else "fail"})
    return rows


def model_support(models: list[Model], root: Path) -> list[dict]:
    with (root / TABLES / "design_exposure_support.csv").open(encoding="utf-8", newline="") as handle:
        diagnostics = {(r["design"], r["sample"], r["exposure"]): r for r in csv.DictReader(handle)}
    rows = []
    for m in models:
        ex = support.exposure_support(m.x, m.countries, support.FixedEffects(m.matrix))
        f = est.fit(m.x, m.x, m.matrix)  # leverage of the design itself (regressand irrelevant)
        lev = est.leverage(f)
        row = dict(m.describe(), **{k: ex.get(k) for k in (
            "fe_rank", "df_resid", "x_mean", "x_sd", "x_identifying_ss", "x_residual_share", "x_residual_sd",
            "clusters_with_variation", "top_cluster", "top_cluster_share", "top3_cluster_share", "max_obs_share",
            "g_star_rho0", "g_star_rho1")}, max_leverage=float(lev.max()), n_leverage_one=int((lev > 1 - 1e-10).sum()))
        row["support_flag"] = dr.support_flag(ex)
        ref = diagnostics.get((m.design, "main", "headline")) if m.key == m.design else None
        if ref is not None:
            same = (int(ref["n_obs"]) == ex["n_obs"] and math.isclose(float(ref["x_identifying_ss"]), ex["x_identifying_ss"], rel_tol=1e-5)
                    and math.isclose(float(ref["g_star_rho0"]), ex["g_star_rho0"], rel_tol=1e-5))
            row["matches_design_diagnostics"] = same
        rows.append(row)
    return rows


def descriptives(blocks: dict[str, dict]) -> list[dict]:
    rows = []
    for name, block in blocks.items():
        obs = block["obs"]
        series = {"exposure": [o["x"] for o in obs]} | {o_name: [o["y"][o_name] for o in obs] for o_name in OUTCOMES}
        for variable, values in series.items():
            v = np.asarray(values, dtype=float)
            scale = 1.0 if variable == "exposure" else 100.0
            q = np.quantile(v, [0.0, 0.25, 0.5, 0.75, 1.0])
            rows.append({"model": name, "variable": variable, "unit": "pp" if variable == "exposure" else "log points x 100",
                         "n": len(v), "mean": scale * v.mean(), "sd": scale * v.std(ddof=1), "min": scale * q[0],
                         "p25": scale * q[1], "median": scale * q[2], "p75": scale * q[3], "max": scale * q[4]})
    return rows


def eligibility_checks(eligibility: dict, units: dict, dropped_2025: int) -> list[dict]:
    refused = []
    for key in eligibility["deferred"]:
        try:
            plan.require_estimable(plan.design(key), "headline", eligibility)
        except plan.IneligibleSpecification:
            refused.append(key)
    try:
        plan.require_estimable(plan.design("S1"), "TAR", eligibility)
        tar = False
    except plan.IneligibleSpecification:
        tar = True
    years = {y for u in units.values() for y in u}
    return [
        {"check": "deferred designs refused by the eligibility guard", "n_checked": len(eligibility["deferred"]),
         "n_failed": len(eligibility["deferred"]) - len(refused), "result": "pass" if len(refused) == len(eligibility["deferred"]) else "fail",
         "detail": "refused: " + " ".join(refused)},
        {"check": "TAR exposure refused by the eligibility guard", "n_checked": 1, "n_failed": 0 if tar else 1,
         "result": "pass" if tar else "fail", "detail": ""},
        {"check": "no year after 2024 in any estimation input (2025 rows removed before samples are built)",
         "n_checked": len(years), "n_failed": sum(y > plan.LAST_YEAR for y in years),
         "result": "pass" if max(years) <= plan.LAST_YEAR else "fail", "detail": f"{dropped_2025} main-sample rows of 2025 removed"},
        {"check": "designs estimated here are eligible; the eligible robustness designs are left to the robustness stage",
         "n_checked": len(ESTIMATED_DESIGNS), "n_failed": sum(k not in eligibility["eligible"] for k in ESTIMATED_DESIGNS),
         "result": "pass" if all(k in eligibility["eligible"] for k in ESTIMATED_DESIGNS) else "fail",
         "detail": "robustness stage: " + " ".join(ROBUSTNESS_DESIGNS)},
    ]


# ---------------------------------------------------------------------------------------------------------------- outputs

def sample_manifest(models: list[Model]) -> list[dict]:
    rows = []
    for m in models:
        for o in sorted(m.obs, key=lambda o: (o["country"], o["industry"], o["period"])):
            rows.append({"model": m.key, "design": m.design, "sample": m.sample, "country": o["country"], "industry": o["industry"],
                         "period": o["period"], "exposure_pp": o["x"], "sample_sha256": m.sha})
    return rows


def _json_safe(value):
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, (np.floating,)):
        return _json_safe(float(value))
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def summaries(blocks: dict[str, dict]) -> dict:
    out = {"units": {
        "estimate": "log points per percentage point of the exposure", "estimate_x1000": "log points x 100 per 10 pp"},
        "inference": {"cr1": "clustered by country, factor G/(G-1)(N-1)/(N-K), K = rank of [x, fixed effects], t(G-1)",
                      "bootstrap": f"wild cluster restricted, {bootstrap.REPLICATIONS} replications, seed {bootstrap.SEED}"},
        "models": []}
    for name, block in blocks.items():
        first = next(iter(block["results"].values()))[0]
        model = {k: first[k] for k in ("model", "design", "sample", "period", "n_obs", "n_units", "n_clusters", "n_industries",
                                        "fixed_effects", "cluster", "weights", "sample_sha256", "fe_rank", "k_parameters", "df_t")}
        model["design_role"] = first.get("design_role")
        model["outcomes"] = {}
        for outcome, (r, _, _) in block["results"].items():
            keep = ("estimate", "se_cr1", "ci_low", "ci_high", "p_cr1", "boot_rademacher_p_two_sided", "boot_webb_p_two_sided",
                    "holm_p_cr1", "holm_boot_rademacher_p_two_sided", "distinguishable_from_zero", "se_hc1", "se_twoway", "reading")
            model["outcomes"][outcome] = {k: _json_safe(r[k]) for k in keep if k in r}
        out["models"].append(model)
    return out


def run_econometrics(config: ProjectConfig, version_id: str | None = None) -> dict:
    root = config.root
    version_rows = verify_inputs(config, version_id)
    version = version_rows[0]["version_id"]
    eligibility = plan.plan_eligibility(root)
    rows = load_sample(config, "main")
    units, dropped = units_to_2024(rows)

    prim = primary(units, eligibility)
    first = prim["results"]["prod_hour"][0]
    s1_ok = all(first[k] == v for k, v in EXPECTED_S1.items())
    lab = labour(prim["results"])
    joint_rows = joint(prim["results"])
    secondary = {key: design_block(units, eligibility, key, family=False) for key in ("B_prime", "B")}
    falsification = {key: design_block(units, eligibility, key, family=True) for key in ("P1", "B_placebo")}
    fals_rows = falsification_rows(falsification["P1"]) + falsification_rows(falsification["B_placebo"])
    fals_rows += placebo_without_poland(units, eligibility)
    triggered = [r["outcome"] for r in fals_rows if r["design"] == "P1" and r.get("pretrend_warning")]
    r9_rows = pretrend_control(units, eligibility, triggered) if triggered else []
    loco = leave_one_country_out(prim)
    infl = influence(prim)
    var_rows = variants(units, prim)
    cells, lpm = joint_classification(prim, units)
    het = heterogeneity(prim)

    blocks = {"S1": prim} | secondary | falsification
    identities = identity_checks({k: v["results"] for k, v in blocks.items()})
    models = [b["model"] for b in blocks.values()]
    support_rows = model_support(models, root)

    checks = [{"check": "data version verified (every recorded file matches its SHA-256)", "n_checked": len(version_rows),
               "n_failed": 0, "result": "pass", "detail": version}]
    checks += eligibility_checks(eligibility, units, dropped)
    checks.append({"check": "S1 common sample is 302 units, 27 country clusters, 12 industries",
                   "n_checked": 3, "n_failed": 0 if s1_ok else 1, "result": "pass" if s1_ok else "fail",
                   "detail": f"{first['n_obs']} units, {first['n_clusters']} clusters, {first['n_industries']} industries"})
    matched = [r for r in support_rows if "matches_design_diagnostics" in r]
    checks.append({"check": "estimated samples reproduce the design diagnostics (n, identifying variation, G*)",
                   "n_checked": len(matched), "n_failed": sum(not r["matches_design_diagnostics"] for r in matched),
                   "result": "pass" if all(r["matches_design_diagnostics"] for r in matched) else "fail",
                   "detail": " ".join(r["model"] for r in matched)})
    checks.append({"check": "accounting identities hold across coefficients from identical samples, regressors and weights",
                   "n_checked": len(identities), "n_failed": sum(r["result"] != "pass" for r in identities),
                   "result": "pass" if all(r["result"] == "pass" for r in identities) else "fail",
                   "detail": f"largest gap {max(abs(r['gap']) for r in identities):.1e}"})
    checks.append({"check": "R9 pre-period control run only for outcomes whose P1 test rejects",
                   "n_checked": len(PRIMARY), "n_failed": 0, "result": "pass",
                   "detail": ("triggered: " + " ".join(triggered)) if triggered else "not triggered"})

    out = {
        "econometrics_primary_models.csv": [prim["results"][o][0] for o in OUTCOMES],
        "econometrics_labour_cases.csv": lab["cases"],
        "econometrics_reliability_sensitivity.csv": lab["sensitivity"],
        "econometrics_reliability_tipping_points.csv": lab["tipping"],
        "econometrics_reliability_grid.csv": lab["grid"],
        "econometrics_joint_claim.csv": joint_rows,
        "econometrics_secondary_designs.csv": [r for b in secondary.values() for r, _, _ in b["results"].values()],
        "econometrics_falsification.csv": fals_rows,
        "econometrics_inference_variants.csv": var_rows,
        "econometrics_leave_one_country_out.csv": loco,
        "econometrics_influence.csv": infl,
        "econometrics_joint_classification.csv": cells,
        "econometrics_joint_classification_lpm.csv": lpm,
        "econometrics_heterogeneity.csv": het,
        "econometrics_identity_checks.csv": identities,
        "econometrics_model_support.csv": support_rows,
        "econometrics_model_samples.csv": sample_manifest(models),
        "econometrics_descriptives.csv": descriptives(blocks),
    }
    if r9_rows:
        out["econometrics_pretrend_control_r9.csv"] = r9_rows
    out["econometrics_checks.csv"] = checks

    common = {"data_version": version,
              "panel_sha256": next(r for r in version_rows if r["item"].endswith(PANEL_FILE))["sha256"],
              "bootstrap_seed": bootstrap.SEED, "bootstrap_replications": bootstrap.REPLICATIONS}
    manifest = []
    for name, table in out.items():
        path = root / TABLES / name
        n = dr.write_table(path, table)
        manifest.append({"file": (TABLES / name).as_posix(), "rows": n, "sha256": sha256_file(path)} | common)
    summary_path = root / SUMMARY
    summary_path.write_text(json.dumps(summaries(blocks), indent=1) + "\n", encoding="utf-8", newline="\n")
    manifest.append({"file": SUMMARY.as_posix(), "rows": "", "sha256": sha256_file(summary_path)} | common)
    dr.write_table(root / MANIFEST, manifest)
    return {"outputs": manifest, "checks": checks, **common}


def verify_outputs(root: Path) -> list[str]:
    """Differences between the econometrics outputs on disk and their manifest (empty when everything matches)."""
    problems = []
    path = root / MANIFEST
    if not path.exists():
        return [f"{MANIFEST.as_posix()} missing"]
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            target = root / row["file"]
            if not target.exists():
                problems.append(f"{row['file']} missing")
            elif sha256_file(target) != row["sha256"]:
                problems.append(f"{row['file']} changed")
    return problems
