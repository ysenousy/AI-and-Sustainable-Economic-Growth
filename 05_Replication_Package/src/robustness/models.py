"""One robustness specification estimated with the econometrics-stage estimators.

A specification is a set of observations (dicts with country, industry, period, exposure x, outcomes y), one sample per
outcome, a fixed-effects structure, and optional weights and controls carried by each observation:
- weights: o["w"][outcome] > 0; weighted least squares scales y, x and every nuisance column by sqrt(w / mean(w)) (R11);
- controls: o["c"][outcome], an extra nuisance column (R9).

Each outcome gets CR1 inference by country with t(G-1) and the wild cluster restricted bootstrap (Rademacher, 9,999
replications, seed 20261212, the draws of `econometrics.run.cluster_draws`) from `econometrics.estimation` and
`econometrics.bootstrap`, unchanged. Every bootstrap t-statistic is checked for finiteness: if any is non-finite
the p-value is reported as invalid (None), beside a conservative value that counts the non-finite draws as extreme.
Optional: HC1, two-way clustering, Webb weights and CV3, the cluster jackknife (MacKinnon, Nielsen and Webb 2023):
CV3 = (G-1)/G sum_g (b_(g) - b)^2, with b_(g) the estimate without cluster g, and t(G-1) critical values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from design import run as dr
from design import support
from econometrics import bootstrap
from econometrics import estimation as est
from econometrics import run as er

SCALE = er.SCALE
OUTCOMES = dr.OUTCOMES  # the seven S1 outcomes (hours per person is not in the grid)
LEVEL = 0.05

EXPOSURE_LABEL = {
    "headline": "E_AI_TANY: % of enterprises (10+ persons employed) using at least one AI technology",
    "among_classified": "E_AI_TANY among enterprises with a classified answer",
    "TTM": "E_AI_TTM: AI for text mining", "TSR": "E_AI_TSR: AI for speech recognition",
    "TNLG": "E_AI_TNLG: AI for natural language generation", "TIR": "E_AI_TIR: AI for image recognition or processing",
    "TML": "E_AI_TML: machine learning for data analysis", "TPA": "E_AI_TPA: AI-based process automation or decision support",
    "TAR": "E_AI_TAR: autonomous robots, vehicles or drones",
}
OUTCOME_DEFINITION = {
    "prod_hour": "Δln real GVA − Δln hours worked", "hours": "Δln hours worked (labour input)", "ghg": "Δln total GHG (t CO2e)",
    "persons": "Δln persons employed (headcount)", "gva_real": "Δln real GVA (chain-linked volumes)",
    "ghg_intensity": "Δln GHG − Δln real GVA", "prod_person": "Δln real GVA − Δln persons employed",
}
FE_LABEL = {
    "country+industry": "country, industry", "country": "country only", "industry": "industry only", "none": "none (intercept)",
    "country*period+industry*period": "country × interval, industry × interval",
    "unit+period": "unit, wave", "unit+country*period+industry*period": "unit, country × wave, industry × wave",
}


def factors(effects: str, obs: list[dict]) -> list[list]:
    country = [o["country"] for o in obs]
    industry = [o["industry"] for o in obs]
    period = [o["period"] for o in obs]
    unit = list(zip(country, industry))
    table = {
        "country+industry": [country, industry], "country": [country], "industry": [industry], "none": [],
        "country*period+industry*period": [list(zip(country, period)), list(zip(industry, period))],
        "unit+period": [unit, period], "unit+country*period+industry*period": [unit, list(zip(country, period)), list(zip(industry, period))],
    }
    return table[effects]


@dataclass
class Spec:
    spec_id: str
    grid_item: str
    variant: str
    design: str
    status: str  # "pre-specified", "exploratory" or "primary (reproduced)"
    reference: str  # basis of the specification (pre-specified grid item or exploratory motivation)
    exposure: str
    sample: str
    samples: dict[str, list[dict]]  # one sample per outcome
    effects: str = "country+industry"
    weights: str = "none"  # label; the values are in o["w"]
    controls: str = ""  # label; the values are in o["c"]
    warning: str = ""
    outcomes: tuple[str, ...] = OUTCOMES
    extra: dict = field(default_factory=dict)

    def common_sample(self) -> bool:
        shas = {er.sample_sha256(self.samples[o]) for o in self.outcomes}
        return len(shas) == 1


@dataclass
class Result:
    row: dict
    fit: est.Fit
    boot: bootstrap.WildClusterRestricted
    countries: list
    industries: list
    obs: list[dict]
    matrix: np.ndarray
    x: np.ndarray
    y: np.ndarray


def matrices(obs: list[dict], effects: str, outcome: str, weighted: bool, controlled: bool):
    extra = [[o["c"][outcome] for o in obs]] if controlled else ()
    D = est.dummies(factors(effects, obs), len(obs), extra)
    y = np.array([o["y"][outcome] for o in obs], dtype=float)
    x = np.array([o["x"] for o in obs], dtype=float)
    if weighted:
        # Weights normalized to mean one within the sample: the WLS estimate, its CR1 standard error and the bootstrap are
        # invariant to the scale of the weights, and the exposure-support measures stay in percentage points.
        w = np.array([o["w"][outcome] for o in obs], dtype=float)
        s = np.sqrt(w / w.mean())
        y, x, D = y * s, x * s, D * s[:, None]
    return y, x, D


def checked_p(w: bootstrap.WildClusterRestricted, null: float, alternative: str = "two-sided") -> dict:
    """Bootstrap p-value with a count of non-finite bootstrap statistics."""
    t = w.t_observed(null)
    tb = w.t_boot(null)
    finite = np.isfinite(tb)
    bad = int((~finite).sum())
    if not math.isfinite(t):
        return {"p": None, "p_conservative": 1.0, "n_nonfinite": bad, "observed_t_finite": False}
    if bad == 0:
        p = w.p_value(null, alternative)
        return {"p": p, "p_conservative": p, "n_nonfinite": 0, "observed_t_finite": True}
    tol = bootstrap.TIE_TOLERANCE * max(1.0, abs(t))
    tf = tb[finite]
    if alternative == "two-sided":
        extreme = np.abs(tf) >= abs(t) - tol
    elif alternative == "greater":
        extreme = tf >= t - tol
    else:
        extreme = tf <= t + tol
    return {"p": None, "p_conservative": float((extreme.sum() + bad) / len(tb)), "n_nonfinite": bad, "observed_t_finite": True}


def cv3(obs: list[dict], effects: str, outcome: str, weighted: bool, controlled: bool, b: float) -> dict:
    """Cluster jackknife: refit without each country; CV3 variance around the full-sample estimate."""
    countries = sorted({o["country"] for o in obs})
    g = len(countries)
    estimates = []
    for c in countries:
        sub = [o for o in obs if o["country"] != c]
        y, x, D = matrices(sub, effects, outcome, weighted, controlled)
        try:
            estimates.append(float(est.fit(y, x, D).coef[0]))
        except est.EstimationError:
            return {"se_cv3": None, "p_cv3": None, "ci_low_cv3": None, "ci_high_cv3": None, "cv3_note": f"not identified without {c}"}
    var = (g - 1) / g * float(np.sum((np.array(estimates) - b) ** 2))
    inf = est.inference(b, var, g - 1)
    return {"se_cv3": inf.se, "p_cv3": inf.p_two_sided, "ci_low_cv3": inf.ci_low, "ci_high_cv3": inf.ci_high, "cv3_note": ""}


def estimate(spec: Spec, outcome: str, kinds: tuple[str, ...] = ("rademacher",), variants: bool = False,
             with_cv3: bool = False) -> Result:
    obs = spec.samples[outcome]
    if len(obs) < 3:
        raise est.EstimationError(f"{spec.spec_id} {outcome}: fewer than three observations")
    weighted, controlled = spec.weights != "none", bool(spec.controls)
    y, x, D = matrices(obs, spec.effects, outcome, weighted, controlled)
    countries = [o["country"] for o in obs]
    industries = [o["industry"] for o in obs]
    f = est.fit(y, x, D, names=("exposure",))
    g = est.n_clusters(countries)
    b = float(f.coef[0])
    cr1 = est.inference(b, float(est.cluster_vcov(f, countries)[0, 0]), g - 1)
    ex = support.exposure_support(x, countries, support.FixedEffects(D))
    periods = sorted({o["period"] for o in obs})
    row = {
        "spec_id": spec.spec_id, "grid_item": spec.grid_item, "variant": spec.variant, "design": spec.design,
        "status": spec.status, "reference": spec.reference, "source": "estimated in the robustness stage",
        "exposure": spec.exposure, "exposure_definition": EXPOSURE_LABEL.get(spec.exposure, spec.exposure),
        "outcome": outcome, "outcome_label": er.LABEL[outcome], "outcome_role": er.ROLE[outcome],
        "outcome_definition": OUTCOME_DEFINITION.get(outcome, ""), "period": " | ".join(periods), "sample": spec.sample,
        "n_obs": len(obs), "n_units": len({(o["country"], o["industry"]) for o in obs}), "n_clusters": g,
        "n_industries": len(set(industries)), "fixed_effects": FE_LABEL[spec.effects], "controls": spec.controls or "none",
        "weights": spec.weights, "cluster": "country", "fe_rank": f.nuisance.rank, "k_parameters": f.k, "df_t": g - 1,
        "x_identifying_ss": ex["x_identifying_ss"], "x_residual_share": ex["x_residual_share"], "x_residual_sd": ex["x_residual_sd"],
        "g_star_rho0": ex.get("g_star_rho0"), "top_cluster": ex.get("top_cluster"), "top_cluster_share": ex.get("top_cluster_share"),
        "max_obs_share": ex.get("max_obs_share"), "support_flag": dr.support_flag(ex), "support_warning": spec.warning,
        "estimate": b, "se_cr1": cr1.se, "ci_low": cr1.ci_low, "ci_high": cr1.ci_high, "t_cr1": cr1.t, "p_cr1": cr1.p_two_sided,
    }
    boots = {}
    for kind in kinds:
        w = bootstrap.WildClusterRestricted(y, x, f.nuisance, countries, er.cluster_draws(g, kind))
        if not (math.isclose(w.beta, b, rel_tol=1e-9, abs_tol=1e-14) and math.isclose(w.se, cr1.se, rel_tol=1e-9)):
            raise AssertionError(f"{spec.spec_id} {outcome}: bootstrap and CR1 disagree on the estimate or its standard error")
        c = checked_p(w, 0.0)
        row |= {f"boot_{kind}_p": c["p"], f"boot_{kind}_p_conservative": c["p_conservative"], f"boot_{kind}_n_nonfinite": c["n_nonfinite"]}
        boots[kind] = w
    row["boot_replications"] = bootstrap.REPLICATIONS
    if variants:
        hc = est.inference(b, float(est.hc1_vcov(f)[0, 0]), f.df_resid)
        df_tw = min(g, len(set(industries))) - 1
        tw_var = float(est.twoway_vcov(f, countries, industries)[0, 0])
        tw = est.inference(b, tw_var, df_tw)
        row |= {"se_hc1": hc.se, "p_hc1": hc.p_two_sided, "se_twoway": tw.se, "p_twoway": tw.p_two_sided, "df_twoway": df_tw,
                "twoway_variance": tw_var, "twoway_variance_positive": tw_var > 0}
    if with_cv3:
        row |= cv3(obs, spec.effects, outcome, weighted, controlled, b)
    for k in ("estimate", "se_cr1", "ci_low", "ci_high"):
        row[f"{k}_x1000"] = SCALE * row[k]
    row["sample_sha256"] = er.sample_sha256(obs)
    return Result(row, f, boots.get("rademacher"), countries, industries, obs, D, x, y)


def scores(result: Result) -> tuple[list, np.ndarray]:
    """Cluster scores s_g = sum over i in g of x~_i e_i (sorted country order), for the CR1 meat."""
    idx, levels = est.codes(result.countries)
    s = np.zeros(len(levels))
    np.add.at(s, idx, result.fit.x_tilde[:, 0] * result.fit.resid)
    return levels, s
