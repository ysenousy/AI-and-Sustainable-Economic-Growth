"""The pre-specified robustness grid and its exploratory additions.

Every specification is built from the design definitions (`design.run`) and passes the eligibility guard
(`econometrics.plan.require_estimable`), which refuses the deferred designs S2, A, A2 and T25 and the TAR exposure. 2025 rows
are removed before this module sees the data. Rows R12, R15 and the B' and B rows of R14 were estimated in the econometrics
stage; they are carried into the grid by reference to the econometrics tables (`reference_rows`).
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
from econometrics import plan
from econometrics import run as er

from . import models
from .models import OUTCOMES, Spec

PRE = "pre-specified"
EXPLORATORY = "exploratory"
PRIMARY = er.PRIMARY
GHG_OUTCOMES = ("ghg", "ghg_intensity")
YEARS_S1 = (2024,)  # the one-year changes that make up the S1 window 2023->2024
FLAG_COLUMN = {name: f"{column}_flags" for name, column in dr.CORE.items()}
WEIGHT_COLUMN = {"hours": "hours_ths", "gva_real": "gva_real_clv20_meur", "ghg": "ghg_t"}
SPECIFIC_WEIGHT = {"prod_hour": "gva_real", "gva_real": "gva_real", "prod_person": "gva_real", "hours": "hours",
                   "persons": "hours", "ghg": "ghg", "ghg_intensity": "ghg"}
PLAN_PROVISIONAL = {"gva_real": {"FR", "DE", "EL", "ES", "LU"}, "hours": {"FR", "DE", "EL", "ES", "LU", "NL"},
                    "persons": {"FR", "DE", "EL", "ES", "LU", "NL"}, "ghg": set()}  # pre-specified provisional ('p') countries
ITEMS = (("TML", "primary technology robustness"), ("TSR", "primary technology robustness"), ("TTM", "supplementary"),
         ("TNLG", "supplementary"), ("TIR", "supplementary; flagged for weak support (G* 9.8, below 10)"), ("TPA", "supplementary"))
A_WARNING = {  # pre-specified support warnings, printed with every result
    "A_to2024": "Flagged as weak (G* 7.3 < 10): Denmark carries 33.1% of the identifying variation; 5.3% of the exposure "
                "variance remains; approximate MDE for productivity 7.7% per 10 pp; no claims",
    "A2_to2024": "Only 2.5% of the exposure variance remains after the unit, country × wave and industry × wave effects; "
                 "approximate MDE for productivity 9.7% per 10 pp; a null result is uninformative; no claims",
}


def same(obs: list[dict], outcomes: tuple[str, ...] = OUTCOMES) -> dict[str, list[dict]]:
    return {o: obs for o in outcomes}


def observations(units: dict, key: str, eligibility: dict, exposure: str = "headline", sample: str = "main") -> list[dict]:
    spec = plan.design(key)
    plan.require_estimable(spec, exposure, eligibility)
    return dr.observations(units, spec, exposure, sample)


def flagged(units: dict, o: dict, column: str, letter: str, years: tuple[int, ...] = YEARS_S1) -> bool:
    return any(letter in (units[(o["country"], o["industry"])].get(y, {}).get(column) or "") for y in years)


def provisional_samples(units: dict, s1: list[dict]) -> tuple[dict[str, list[dict]], dict[str, set]]:
    """R5: drop a unit's outcome when any series the outcome uses has a provisional 2024 change ('p')."""
    countries = {name: {o["country"] for o in s1 if flagged(units, o, FLAG_COLUMN[name], "p")} for name in dr.CORE}
    samples = {}
    for outcome in OUTCOMES:
        series = er.NEEDS[outcome]
        samples[outcome] = [o for o in s1 if not any(flagged(units, o, FLAG_COLUMN[s], "p") for s in series)]
    return samples, countries


def residual_exposure_outliers(s1: list[dict]) -> tuple[list[dict], float, list[str]]:
    """R7b: |x~| above 3 residual SDs of the exposure (design-diagnostics definition sqrt(SS / (N - rank)))."""
    fe = support.FixedEffects(est.dummies(models.factors("country+industry", s1), len(s1)))
    resid = fe.residual([o["x"] for o in s1])
    sd = float((resid @ resid / (len(s1) - fe.rank)) ** 0.5)
    keep = [o for o, r in zip(s1, resid) if abs(r) <= 3 * sd]
    dropped = [f"{o['country']} {o['industry']}" for o, r in zip(s1, resid) if abs(r) > 3 * sd]
    return keep, 3 * sd, dropped


def weight(units: dict, o: dict, series: str) -> float | None:
    value = units[(o["country"], o["industry"])].get(2019, {}).get(WEIGHT_COLUMN[series])
    return value if value is not None and value > 0 else None


def build(units: dict, units_l68: dict, units_detailed: dict, eligibility: dict) -> tuple[list[Spec], dict]:
    """All estimated specifications and the facts the report needs about how their samples were formed."""
    info: dict = {}
    s1 = observations(units, "S1", eligibility)
    specs = [Spec("S1", "S1", "Primary specification S1 (reproduced)", "S1", "primary (reproduced)",
                  "pre-specified primary specification (econometrics_primary_models.csv)", "headline", "common sample (302 units)",
                  same(s1))]

    specs.append(Spec("R1", "R1", "Exposure: share among classified enterprises", "S1", PRE, "pre-specified robustness grid",
                      "among_classified", "common sample with the among-classified exposure",
                      same(observations(units, "S1", eligibility, "among_classified"))))
    for item, role in ITEMS:
        specs.append(Spec(f"R2_{item}", "R2", f"Exposure: technology item {item} ({role})", "S1", PRE,
                          "pre-specified robustness grid; technology items", item,
                          f"units with {item} in 2023 and 2024 and all four core changes",
                          same(observations(units, "S1", eligibility, item)),
                          warning="TIR is flagged in the design diagnostics: G* below 10" if item == "TIR" else ""))
    try:
        observations(units, "S1", eligibility, "TAR")
        raise AssertionError("the eligibility guard must refuse TAR")
    except plan.IneligibleSpecification:
        info["tar_refused"] = True

    specs.append(Spec("R3", "R3", "Sample: without Denmark and Sweden", "S1", PRE, "pre-specified robustness grid", "headline",
                      "common sample without DK and SE", same([o for o in s1 if o["country"] not in ("DK", "SE")])))
    specs.append(Spec("R4", "R4", "Sample: without the Netherlands (GHG imputed)", "S1", PRE, "pre-specified robustness grid", "headline",
                      "common sample without NL", same([o for o in s1 if o["country"] != "NL"], GHG_OUTCOMES),
                      outcomes=GHG_OUTCOMES))
    r5, provisional = provisional_samples(units, s1)
    info["provisional_countries"] = {k: sorted(v) for k, v in provisional.items()}
    info["provisional_matches_plan"] = all(provisional[k] == PLAN_PROVISIONAL[k] for k in dr.CORE)
    specs.append(Spec("R5", "R5", "Flags: without provisional 2024 outcome changes", "S1", PRE, "pre-specified robustness grid", "headline",
                      "common sample without units whose 2024 change in a series used by the outcome is flagged 'p' "
                      "(outcome-specific samples)", r5, warning="outcome-specific samples: the accounting identities are not used"))
    breaks = [o for o in s1 if flagged(units, o, FLAG_COLUMN["ghg"], "b")]
    info["ghg_break_units"] = [f"{o['country']} {o['industry']}" for o in breaks]
    specs.append(Spec("R6", "R6", "Flags: without the GHG break-flagged change", "S1", PRE, "pre-specified robustness grid", "headline",
                      "common sample without " + ", ".join(info["ghg_break_units"]),
                      same([o for o in s1 if o not in breaks], GHG_OUTCOMES), outcomes=GHG_OUTCOMES))
    large = [o for o in s1 if any(abs(o["y"][name]) > 0.5 for name in dr.CORE)]
    info["large_change_units"] = [f"{o['country']} {o['industry']}" for o in large]
    specs.append(Spec("R7a", "R7", "Outliers: without changes above 0.5 log points", "S1", PRE, "pre-specified robustness grid", "headline",
                      f"common sample without {len(large)} units with an absolute 2023→2024 change above 0.5 in a core series",
                      same([o for o in s1 if o not in large])))
    keep, threshold, dropped = residual_exposure_outliers(s1)
    info["r7b_threshold_pp"], info["r7b_dropped"] = threshold, dropped
    specs.append(Spec("R7b", "R7", "Outliers: without residual exposure changes above 3 SD", "S1", PRE, "pre-specified robustness grid",
                      "headline", f"common sample without {len(dropped)} units with |x̃| > {threshold:.2f} pp", same(keep)))

    p1 = {(o["country"], o["industry"]): o["y"] for o in observations(units, "P1", eligibility)}
    r9 = [dict(o, c={name: p1[(o["country"], o["industry"])][name] for name in OUTCOMES})
          for o in s1 if (o["country"], o["industry"]) in p1]
    specs.append(Spec("R9", "R9", "Confounding: control for the unit's 2016–2019 growth of the same outcome", "S1", PRE,
                      "pre-specified robustness grid", "headline", "S1 units with 2016–2019 changes", same(r9),
                      controls="2016–2019 average annual change of the same outcome"))
    specs.append(Spec("R10", "R10", "Shocks: without energy-intensive industries (class E)", "S1", PRE, "pre-specified robustness grid", "headline",
                      "common sample without " + " ".join(dr.CLASSES["E"]),
                      same([o for o in s1 if o["industry"] not in dr.CLASSES["E"]])))

    common = [dict(o, w={name: weight(units, o, "hours") for name in OUTCOMES}) for o in s1]
    common = [o for o in common if o["w"]["hours"] is not None]
    specs.append(Spec("R11a", "R11", "Weights: common 2019 hours", "S1", PRE, "pre-specified robustness grid", "headline",
                      "common sample with 2019 hours", same(common), weights="2019 hours worked (common to all outcomes)"))
    specific = {}
    for outcome in OUTCOMES:
        series = SPECIFIC_WEIGHT[outcome]
        rows = [dict(o, w={outcome: weight(units, o, series)}) for o in s1]
        specific[outcome] = [o for o in rows if o["w"][outcome] is not None]
    specs.append(Spec("R11b", "R11", "Weights: outcome-specific 2019 weights", "S1", PRE, "pre-specified robustness grid", "headline",
                      "common sample with the outcome's 2019 weight", specific,
                      weights="2019 real GVA (productivity, GVA), hours (hours, persons) or GHG (GHG, intensity)",
                      warning="outcome-specific weights: the accounting identities are not used"))

    specs.append(Spec("R13a", "R13", "Grain: national grain with real estate (L68)", "S1", PRE,
                      "pre-specified robustness grid; alternative industry grains",
                      "headline", "national grain, 13 groups", same(observations(units_l68, "S1", eligibility))))
    specs.append(Spec("R13b", "R13", "Grain: detailed grain", "S1", PRE, "pre-specified robustness grid; alternative industry grains", "headline",
                      "detailed grain (finest exactly matched survey groups)", same(observations(units_detailed, "S1", eligibility))))

    for sample in ("main", "no_break"):
        for exposure in ("headline", "among_classified", "TML", "TSR"):
            tag = {"headline": "headline", "among_classified": "among classified", "TML": "TML", "TSR": "TSR"}[exposure]
            specs.append(Spec(f"R14_S3_{exposure}_{sample}", "R14", f"Design S3 (stacked 2021→2023, 2023→2024), {tag}, {sample}",
                              "S3", PRE, "pre-specified robustness grid; secondary designs", exposure,
                              "stacked intervals" + (" without break-crossing changes (FR, SE 2021→2023)" if sample == "no_break" else ""),
                              same(observations(units, "S3", eligibility, exposure, sample)), effects="country*period+industry*period",
                              warning="items TML and TSR in S3: the pre-specified sample is no_break" if exposure in ("TML", "TSR") and sample == "main" else ""))
        for exposure in ("headline", "among_classified"):
            tag = "headline" if exposure == "headline" else "among classified"
            specs.append(Spec(f"R14_C_{exposure}_{sample}", "R14", f"Design C (long difference 2021→2024), {tag}, {sample}", "C", PRE,
                              "pre-specified robustness grid; secondary designs", exposure,
                              "long difference" + (" without break-crossing changes" if sample == "no_break" else ""),
                              same(observations(units, "C", eligibility, exposure, sample))))
    specs.append(Spec("R14_A_to2024", "R14", "Design A_to2024 (AI level, next-year growth, waves 2021 and 2023)", "A_to2024", PRE,
                      "pre-specified robustness grid; secondary designs", "headline", "unit-waves 2021 and 2023",
                      same(observations(units, "A_to2024", eligibility)), effects="unit+period", warning=A_WARNING["A_to2024"]))
    specs.append(Spec("R14_A2_to2024", "R14", "Design A2_to2024 (as A_to2024 with country × wave and industry × wave effects)",
                      "A2_to2024", PRE, "pre-specified robustness grid; secondary designs", "headline", "unit-waves 2021 and 2023",
                      same(observations(units, "A2_to2024", eligibility)), effects="unit+country*period+industry*period",
                      warning=A_WARNING["A2_to2024"]))

    for effects, label in (("country", "country effects only"), ("industry", "industry effects only"), ("none", "no fixed effects")):
        specs.append(Spec(f"E1_{effects}", "E1", f"Fixed effects: {label}", "S1", EXPLORATORY,
                          "exploratory; motivated by the econometrics-stage sign change without fixed effects", "headline",
                          "common sample", same(s1),
                          effects=effects, warning="exploratory; comparisons across, not within, countries or industries"))
    unreliable = [o for o in s1 if flagged(units, o, "ai_tany_flag", "u", (2023, 2024))]
    info["ai_u_units"] = [f"{o['country']} {o['industry']}" for o in unreliable]
    # In the main sample every headline share flagged 'u' in 2023 or 2024 may also be suppressed (no value); such units are
    # outside S1 already, and E3 then removes nothing. The count of flagged values that carry a number is recorded.
    flagged_values = [(k, y) for k, years in units.items() for y in (2023, 2024)
                      if "u" in (years.get(y, {}).get("ai_tany_flag") or "") and years.get(y, {}).get("ai_tany_pct") not in (None, "")]
    flagged_all = [(k, y) for k, years in units.items() for y in (2023, 2024) if "u" in (years.get(y, {}).get("ai_tany_flag") or "")]
    info["ai_u_flagged"] = len(flagged_all)
    info["ai_u_flagged_with_value"] = len(flagged_values)
    e3_warning = (f"removes {len(unreliable)} units" if unreliable else
                  f"removes no unit: the {len(flagged_all)} headline shares flagged 'u' in 2023 or 2024 in the main sample "
                  f"include {len(flagged_values)} with a published value, and none belongs to an S1 unit; the row equals S1")
    specs.append(Spec("E3", "E3", "Flags: without AI shares flagged low reliability ('u') in 2023 or 2024", "S1", EXPLORATORY,
                      "exploratory check of flagged observations; not pre-specified", "headline",
                      f"common sample without {len(unreliable)} units", same([o for o in s1 if o not in unreliable]),
                      warning=e3_warning))
    return specs, info


# Joint-classification eligibility. The pre-specified same-sample intersection-union rule combines the three
# primary outcomes, so it is defined only when they share one design: the same observations in the same order, the same
# exposure vector, fixed-effects structure, additional controls and normalized weights, and valid inference statistics.
# Equal sample hashes are not enough: `econometrics.run.sample_sha256` sorts the unit keys and ignores the exposure values,
# controls and weights (R9 has outcome-specific controls on one sample; R11b outcome-specific weights).
ELIGIBILITY_CRITERIA = (
    ("same_observations", "identical observation membership and ordering"),
    ("same_exposure", "identical exposure vectors"),
    ("same_fixed_effects", "identical fixed-effects structure"),
    ("same_controls", "identical additional control vectors"),
    ("same_weights", "identical normalized numerical weights"),
    ("same_estimated_regressors", "identical regressor matrices as estimated (exposure and nuisance columns after weighting)"),
    ("valid_inference", "valid inference statistics"),
)
WEIGHT_RTOL = 1e-12  # normalized weights may differ by rounding when the raw weights differ only in scale


def _same(vectors: list, compare=None) -> bool:
    first = vectors[0]
    return all((compare(first, v) if compare else first == v) for v in vectors[1:])


def _normalized_weights(spec: Spec, outcome: str) -> np.ndarray | None:
    if spec.weights == "none":
        return None
    w = np.array([o["w"][outcome] for o in spec.samples[outcome]], dtype=float)
    return w / w.mean()


def _weights_equal(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=WEIGHT_RTOL, atol=0.0))


def _inference_problems(results: dict[str, models.Result], outcomes: tuple[str, ...]) -> list[str]:
    """Statistics the joint rule reads: CR1 bounds and p-values, and the bootstrap at 0 and at the hours margin."""
    problems = []
    nulls = {"prod_hour": (0.0, "greater"), "hours": (-claims.MARGIN, "greater"), "ghg": (0.0, "less")}
    for o in outcomes:
        r = results[o].row
        if not (r.get("se_cr1") is not None and math.isfinite(r["se_cr1"]) and r["se_cr1"] > 0):
            problems.append(f"{o}: CR1 standard error not finite and positive")
        if any(r.get(k) is None or not math.isfinite(r[k]) for k in ("ci_low", "ci_high", "p_cr1")):
            problems.append(f"{o}: CR1 interval or p-value not finite")
        if results[o].boot is None or r.get("boot_rademacher_p") is None or (r.get("boot_rademacher_n_nonfinite") or 0) > 0:
            problems.append(f"{o}: bootstrap p-value invalid (non-finite bootstrap statistics)")
        elif o in nulls and models.checked_p(results[o].boot, *nulls[o])["p"] is None:
            problems.append(f"{o}: one-sided bootstrap p-value of the joint rule invalid")
    return problems


def joint_eligibility(spec: Spec, results: dict[str, models.Result], outcomes: tuple[str, ...] = PRIMARY) -> dict:
    """Whether the same-sample intersection-union rule may combine `outcomes` within `spec`.

    Every criterion of ELIGIBILITY_CRITERIA is evaluated and reported; the variant is eligible only if all hold.
    Exposure, controls and fixed-effects levels must be equal exactly (they come from the same panel rows); normalized
    weights, and the estimated regressor matrices (scaled by their square roots), within a relative tolerance of 1e-12.
    """
    missing = [o for o in outcomes if o not in spec.outcomes or o not in results]
    if missing:
        return {"joint_eligible": False, "joint_ineligibility_reason": "outcomes not estimated in this variant: " + " ".join(missing),
                **{f"elig_{key}": None for key, _ in ELIGIBILITY_CRITERIA}}
    samples = [spec.samples[o] for o in outcomes]
    keys = [[(o["country"], o["industry"], o["period"]) for o in s] for s in samples]
    ok = {"same_observations": _same(keys)}
    ok["same_exposure"] = ok["same_observations"] and _same([[float(o["x"]) for o in s] for s in samples])
    fe = [(spec.effects, [tuple(col) for col in models.factors(spec.effects, s)]) for s in samples]
    ok["same_fixed_effects"] = ok["same_observations"] and _same(fe)
    if spec.controls:
        ok["same_controls"] = ok["same_observations"] and _same([[float(o["c"][out]) for o in s] for out, s in zip(outcomes, samples)])
    else:
        ok["same_controls"] = True
    weights = [_normalized_weights(spec, o) for o in outcomes]
    ok["same_weights"] = ok["same_observations"] and _same(weights, _weights_equal)
    ok["same_estimated_regressors"] = ok["same_observations"] and _same(
        [(results[o].x, results[o].matrix) for o in outcomes],
        lambda a, b: a[0].shape == b[0].shape and a[1].shape == b[1].shape
        and bool(np.allclose(a[0], b[0], rtol=WEIGHT_RTOL, atol=0.0)) and bool(np.allclose(a[1], b[1], rtol=WEIGHT_RTOL, atol=0.0)))
    problems = _inference_problems(results, outcomes)
    ok["valid_inference"] = not problems
    reasons = [label for key, label in ELIGIBILITY_CRITERIA if not ok[key]]
    if problems:
        reasons.append("(" + "; ".join(problems) + ")")
    return {"joint_eligible": all(ok.values()), "joint_ineligibility_reason": "; ".join(reasons),
            **{f"elig_{key}": ok[key] for key, _ in ELIGIBILITY_CRITERIA}}


def classify(spec: Spec, results: dict[str, models.Result]) -> dict:
    """The primary claim rules applied within one variant (descriptive).

    Individual-outcome rules are evaluated whenever their statistics are valid: Holm across the three primary outcomes
    (valid under any dependence between the tests, so it needs no common design), the hours case and the labour-input
    criterion. The same-sample intersection-union rule is evaluated only if `joint_eligibility` holds; otherwise the joint
    fields are left empty and the reason is recorded.
    """
    eligibility = joint_eligibility(spec, results)
    rows = {o: results[o].row for o in PRIMARY}
    boot = [rows[o]["boot_rademacher_p"] for o in PRIMARY]
    if any(p is None for p in boot):
        return {"classification": "not evaluated: invalid bootstrap statistics", **eligibility, "joint_claim_holds": None}
    holm_cr1 = claims.holm([rows[o]["p_cr1"] for o in PRIMARY])
    holm_boot = claims.holm(boot)
    out = {}
    for o, hc, hb in zip(PRIMARY, holm_cr1, holm_boot):
        out[f"holm_p_cr1_{o}"], out[f"holm_p_boot_{o}"] = hc, hb
        out[f"distinguishable_{o}"] = claims.distinguishable(hc, hb)
    hours = rows["hours"]
    p_margin = models.checked_p(results["hours"].boot, -claims.MARGIN, "greater")["p"]
    out["hours_case"] = claims.case(hours["ci_low"], hours["ci_high"])
    out["hours_reading"] = claims.case_reading(out["hours_case"], p_margin)
    passes = support.passes_preservation(hours["ci_low"], p_margin, claims.MARGIN) if p_margin is not None else None
    out["labour_input_preserved"] = passes
    out |= eligibility
    if eligibility["joint_eligible"]:
        prod = {"lower": rows["prod_hour"]["ci_low"], "boot_p_greater0": models.checked_p(results["prod_hour"].boot, 0.0, "greater")["p"]}
        ghg = {"upper": rows["ghg"]["ci_high"], "boot_p_less0": models.checked_p(results["ghg"].boot, 0.0, "less")["p"]}
        out["joint_claim_holds"] = claims.joint_claim(prod, passes, ghg)["holds"]
        out["joint_rule_status"] = "evaluated (eligible)"
    else:
        out["joint_claim_holds"] = None
        out["joint_rule_status"] = "not evaluated: ineligible for the same-sample intersection–union rule"
    return out


PRIMARY_CLASSIFICATION = {"distinguishable_prod_hour": False, "distinguishable_hours": False, "distinguishable_ghg": False,
                          "hours_case": "c", "labour_input_preserved": False, "joint_claim_holds": False}  # econometrics stage, S1


def changed(flags: dict) -> str:
    """Quantities that differ from the S1 classification; a rule not evaluated (None) is not a change."""
    return "; ".join(k for k, v in PRIMARY_CLASSIFICATION.items() if flags.get(k) is not None and flags[k] != v) or "none"


EXPECTED_INELIGIBLE = {  # variants whose design makes the joint rule undefined, and the criterion that must fail
    "R5": "same_observations", "R9": "same_controls", "R11b": "same_observations",
}


def eligibility_table(specs: list[Spec], results: dict[str, dict[str, models.Result]]) -> list[dict]:
    """Eligibility of every S1 variant that estimates the three primary outcomes (robustness_joint_eligibility.csv)."""
    rows = []
    for spec in specs:
        if spec.design != "S1" or not all(o in spec.outcomes for o in PRIMARY):
            continue
        e = joint_eligibility(spec, results[spec.spec_id])
        n = sorted({len(spec.samples[o]) for o in PRIMARY})
        rows.append({"spec_id": spec.spec_id, "variant": spec.variant, "status": spec.status,
                     "n_obs": " / ".join(str(k) for k in n), "weights": spec.weights, "controls": spec.controls or "none",
                     "sample_hashes_equal": spec.common_sample(), **e,
                     "in_classification_table": spec.common_sample(),
                     "joint_rule": "evaluated" if e["joint_eligible"] and spec.common_sample() else
                                   "not evaluated (ineligible)" if not e["joint_eligible"] else "not evaluated"})
    return rows


def leave_one_out(s1: list[dict]) -> tuple[list[dict], list[dict]]:
    """R8 (pre-specified) and leave one industry out (exploratory), seven outcomes, with the primary rules."""
    rows, classes = [], []
    for dimension, key, status in (("country", "country", PRE), ("industry", "industry", EXPLORATORY)):
        for value in sorted({o[key] for o in s1}):
            sub = [o for o in s1 if o[key] != value]
            spec = Spec(f"LOO_{dimension}_{value}", "R8" if dimension == "country" else "E2", f"without {dimension} {value}", "S1",
                        status, "pre-specified robustness grid" if dimension == "country" else "exploratory; not pre-specified", "headline",
                        f"common sample without {value}", same(sub))
            results = {o: models.estimate(spec, o) for o in OUTCOMES}
            flags = classify(spec, results)
            for o in OUTCOMES:
                r = results[o].row
                rows.append({"dimension": dimension, "dropped": value, "status": status, "outcome": o, "n_obs": r["n_obs"],
                             "n_clusters": r["n_clusters"], "estimate_x1000": r["estimate_x1000"], "se_cr1_x1000": r["se_cr1_x1000"],
                             "ci_low_x1000": r["ci_low_x1000"], "ci_high_x1000": r["ci_high_x1000"], "p_cr1": r["p_cr1"],
                             "boot_p": r["boot_rademacher_p"], "boot_n_nonfinite": r["boot_rademacher_n_nonfinite"]})
            classes.append({"dimension": dimension, "dropped": value, "status": status, **flags,
                            "classification_changed": changed(flags)})
    return rows, classes


def reference_rows(root: Path) -> list[dict]:
    """R12, R14 (B', B) and R15 rows from the econometrics tables, not re-estimated."""
    tables = root / "results" / "tables"

    def read(name: str) -> list[dict]:
        with (tables / name).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    out = []
    keep = set(OUTCOMES)

    def base(r: dict, grid_item: str, variant: str, design: str, status: str, reference: str, source: str) -> dict:
        return {"spec_id": f"{grid_item}_{design}_{variant}", "grid_item": grid_item, "variant": variant, "design": design,
                "status": status, "reference": reference, "source": f"econometrics table {source}, not re-estimated",
                "exposure": "headline", "exposure_definition": models.EXPOSURE_LABEL["headline"], "outcome": r["outcome"],
                "outcome_label": er.LABEL[r["outcome"]], "outcome_role": er.ROLE[r["outcome"]],
                "outcome_definition": models.OUTCOME_DEFINITION.get(r["outcome"], ""), "period": r.get("period", ""),
                "sample": r.get("sample", ""), "n_obs": r.get("n_obs"), "n_clusters": r.get("n_clusters"),
                "fixed_effects": r.get("fixed_effects", "country, industry"), "weights": "none", "cluster": "country"}

    for r in read("econometrics_secondary_designs.csv") + read("econometrics_falsification.csv"):
        if r["outcome"] not in keep:
            continue
        design = r["design"]
        item = "R15" if design in ("P1", "B_placebo") else "R14"
        variant = r.get("sample_note") or "main"
        row = base(r, item, variant if design == "B_placebo" else "main", design,
                   "falsification (pre-specified)" if item == "R15" else "secondary (pre-specified)",
                   "pre-specified robustness grid", "econometrics_secondary_designs.csv" if item == "R14" else "econometrics_falsification.csv")
        row |= {k: float(r[k]) if r.get(k) not in (None, "") else None for k in (
            "estimate", "se_cr1", "ci_low", "ci_high", "p_cr1", "estimate_x1000", "se_cr1_x1000", "ci_low_x1000", "ci_high_x1000")}
        row["boot_rademacher_p"] = float(r["boot_rademacher_p_two_sided"])
        row["sample_sha256"] = r.get("sample_sha256")
        row["spec_id"] = f"{item}_{design}" + ("_without_PL" if "without PL" in (r.get("sample_note") or "") else "")
        out.append(row)
    for r in read("econometrics_inference_variants.csv"):
        if r["outcome"] not in keep:
            continue
        variant = r["variant"]
        if not variant.startswith(("WCR bootstrap, Webb", "HC1", "two-way")):
            continue
        row = base(r, "R12", variant, "S1", "inference variant (pre-specified; not for claims)", "pre-specified robustness grid",
                   "econometrics_inference_variants.csv")
        row["spec_id"] = "R12_" + ("webb" if "Webb" in variant else "hc1" if "HC1" in variant else "twoway")
        row["n_obs"], row["n_clusters"] = r["n_obs"], r["n_clusters"]
        row["estimate"] = float(r["estimate"])
        row["estimate_x1000"] = float(r["estimate_x1000"])
        # The variant's own standard error, interval and p-value go to the *_variant columns; the CR1 columns stay empty
        # so a reader cannot mistake an HC1 or two-way standard error for the claim-bearing CR1 one.
        for k in ("se", "ci_low", "ci_high"):
            value = r.get(f"{k}_x1000")
            row[f"{k}_variant_x1000"] = float(value) if value not in (None, "") else None
        if "Webb" in variant:
            row["boot_webb_p"] = float(r["p"])
        else:
            row["p_variant"] = float(r["p"])
        row["note"] = r.get("note", "")
        out.append(row)
    return out


def loo_summary(loo_rows: list[dict], loo_classes: list[dict], primary: dict[str, float]) -> list[dict]:
    """One grid row per outcome and dimension: the range of leave-one-out estimates and classification changes."""
    out = []
    for dimension, item, status in (("country", "R8", PRE), ("industry", "E2", EXPLORATORY)):
        sub = [r for r in loo_rows if r["dimension"] == dimension]
        changes = [c for c in loo_classes if c["dimension"] == dimension and c["classification_changed"] != "none"]
        for outcome in OUTCOMES:
            rs = [r for r in sub if r["outcome"] == outcome]
            lo = min(rs, key=lambda r: r["estimate_x1000"])
            hi = max(rs, key=lambda r: r["estimate_x1000"])
            out.append({"spec_id": f"{item}_summary", "grid_item": item, "variant": f"leave one {dimension} out ({len(rs)} re-estimates)",
                        "design": "S1", "status": status,
                        "reference": "pre-specified robustness grid" if item == "R8" else "exploratory; not pre-specified",
                        "source": "estimated in the robustness stage (robustness_leave_one_out.csv)", "outcome": outcome,
                        "outcome_label": er.LABEL[outcome],
                        "outcome_role": er.ROLE[outcome], "estimate_x1000": primary[outcome],
                        "loo_min_x1000": lo["estimate_x1000"], "loo_min_without": lo["dropped"],
                        "loo_max_x1000": hi["estimate_x1000"], "loo_max_without": hi["dropped"],
                        "loo_sign_changes": sum((r["estimate_x1000"] > 0) != (primary[outcome] > 0) for r in rs),
                        "loo_cr1_rejections": sum(r["p_cr1"] < 0.05 for r in rs),
                        "loo_boot_rejections": sum(r["boot_p"] is not None and r["boot_p"] < 0.05 for r in rs),
                        "loo_classification_changes": "; ".join(f"{c['dropped']}: {c['classification_changed']}" for c in changes) or "none"})
    return out
