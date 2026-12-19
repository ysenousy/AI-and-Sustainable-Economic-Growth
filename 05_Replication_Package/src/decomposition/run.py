"""Decomposition (`python -m aise decomposition`): the two-factor accounting decomposition C = (C/Y) * Y.

Order of work:
1. Verify the data version and the econometrics outputs against their manifest. Remove every 2025 row; rebuild the S1
   common sample with the econometrics code and check its sample hash against the econometrics outputs.
2. Feasibility: endpoints, positivity, NACE boundaries, consistency of stored log changes with levels, flags and coverage.
3. Descriptive decomposition of observed 2023->2024 GHG changes, per unit and summed over units, for the S1 common sample
   (primary) and for every unit with positive GHG endpoints and a real GVA change (coverage sensitivity). No AI variable is
   used. Decoupling classes per unit and for each aggregate.
4. Coefficient accounting split: the S1 coefficients for GHG, real GVA and GHG intensity (same sample, regressor,
   fixed effects and weights), their CR1 covariance, the variance identity and a joint confidence region. Associations only.
5. Joint outcome classification: the econometrics-stage cells are reused; unit classes are recomputed with the econometrics
   function only to tabulate by industry class and industry, with 2023-GHG weights, a headcount variant and a missingness
   table.
Nothing here re-estimates a robustness model or changes an econometrics specification.
"""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from aise.config import ProjectConfig
from design import run as dr
from aise.inputs import PANEL_FILE, load_sample, sha256_file, verify_inputs
from econometrics import estimation as est
from econometrics import plan
from econometrics import run as er

from . import lmdi

TABLES = Path("results") / "tables"
MANIFEST = Path("results") / "decomposition_outputs_manifest.csv"
START, END = 2023, 2024
TAUS = er.TAUS
CLASS_OF = {industry: name for name, industries in dr.CLASSES.items() for industry in industries}
COMPONENTS = ("ghg", "gva_real", "ghg_intensity")  # GHG = real GVA + GHG intensity, in log changes and in S1 coefficients
IDENTITY_TOLERANCE = 1e-12
REPRODUCTION_TOLERANCE = 5e-6  # econometrics CSV values carry six significant digits


class DecompositionStageError(RuntimeError):
    """An input could not be verified or a check that must hold before any output is written failed."""


# ---------------------------------------------------------------- inputs


def econometrics_table(root: Path, name: str) -> list[dict]:
    with (root / er.TABLES / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load(config: ProjectConfig, version_id: str | None):
    root = config.root
    version_rows = verify_inputs(config, version_id)
    problems = er.verify_outputs(root)
    if problems:
        raise DecompositionStageError("econometrics outputs do not match their manifest: " + "; ".join(problems[:5]))
    units, dropped = er.units_to_2024(load_sample(config, "main"))
    spec, obs = er.build(units, "S1", plan.plan_eligibility(root))
    reference_sha = next(r["sample_sha256"] for r in econometrics_table(root, "econometrics_model_support.csv") if r["model"] == "S1")
    if er.sample_sha256(obs) != reference_sha:
        raise DecompositionStageError("the rebuilt S1 sample differs from the econometrics-stage S1 sample")
    return version_rows, units, dropped, obs


def endpoint(units: dict, key: tuple, year: int) -> dict:
    return units[key].get(year, {})


# ---------------------------------------------------------------- feasibility


def _divisions(codes: str | None) -> frozenset | None:
    """NACE divisions of a code string; None when the codes are missing or unreadable (counted as a boundary mismatch)."""
    try:
        return lmdi.divisions(codes or "")
    except lmdi.DecompositionError:
        return None


def feasibility(units: dict, s1: set) -> tuple[list[dict], list[tuple]]:
    keys = sorted(units)
    ghg_present = [k for k in keys if all(endpoint(units, k, t).get("ghg_t") is not None for t in (START, END))]
    ghg_positive = [k for k in ghg_present if all(endpoint(units, k, t)["ghg_t"] > 0 for t in (START, END))]
    gva_change = [k for k in ghg_positive if endpoint(units, k, END).get("dln_gva_real") is not None]
    gva_positive = [k for k in gva_change if (endpoint(units, k, END).get("gva_pyp_meur") or 0) > 0
                    and (endpoint(units, k, START).get("gva_cp_meur") or 0) > 0]
    boundary = [k for k in gva_positive if all(
        _divisions(endpoint(units, k, t).get("ghg_codes")) == _divisions(endpoint(units, k, t).get("gva_cp_codes"))
        == lmdi.divisions(k[1]) for t in (START, END))]
    feasible = boundary
    labour = [k for k in feasible if all((endpoint(units, k, t).get(c) or 0) > 0 for t in (START, END) for c in ("hours_ths", "persons_ths"))]

    def gap_ghg(k):
        a, b = endpoint(units, k, END), endpoint(units, k, START)
        return abs(a["dln_ghg"] - math.log(a["ghg_t"] / b["ghg_t"]))

    def gap_gva(k):
        a, b = endpoint(units, k, END), endpoint(units, k, START)
        return abs(a["dln_gva_real"] - math.log(a["gva_pyp_meur"] / b["gva_cp_meur"]))

    flagged = defaultdict(set)
    for k in feasible:
        for t in (START, END):
            for f in endpoint(units, k, t).get("ghg_flags") or "":
                flagged[("GHG", f)].add(k)
        for f in endpoint(units, k, END).get("dln_gva_real_flags") or "":
            flagged[("real GVA change", f)].add(k)

    def tonnes(sample, year):
        return sum(endpoint(units, k, year)["ghg_t"] for k in sample)

    def row(item, n, passed, detail="", result=None, sample="main sample", value=None):
        failed = n - passed
        return {"item": item, "sample": sample, "n_units": n, "n_pass": passed, "n_fail": failed, "value": value,
                "result": result or ("pass" if failed == 0 else "excluded"), "detail": detail}

    def missing(all_keys, kept):
        return " ".join(f"{c}:{i}" for c, i in sorted(set(all_keys) - set(kept)))

    rows = [
        row("main-sample units (27 member states x 12 industry groups)", len(keys), len(keys)),
        row("GHG level reported at both endpoints (2023, 2024)", len(keys), len(ghg_present), missing(keys, ghg_present)),
        row("GHG level positive at both endpoints", len(ghg_present), len(ghg_positive), missing(ghg_present, ghg_positive)),
        row("real GVA log change 2023->2024 available", len(ghg_positive), len(gva_change), missing(ghg_positive, gva_change)),
        row("real GVA positive at both endpoints (2024 at previous-year prices, 2023 at current prices)", len(gva_change),
            len(gva_positive), missing(gva_change, gva_positive)),
        row("GHG and GVA cover the same NACE divisions as the group at both endpoints", len(gva_positive), len(boundary),
            missing(gva_positive, boundary)),
        row("decomposition-feasible units (coverage-sensitivity sample)", len(keys), len(feasible), missing(keys, feasible),
            result="information"),
        row("S1 common sample within the feasible units", len(s1), len(s1 & set(feasible)), missing(s1, feasible), sample="S1"),
        row("stored GHG log change equals ln(GHG 2024 / GHG 2023); largest gap (storage precision 1e-8)", len(feasible),
            sum(gap_ghg(k) <= 1e-8 for k in feasible), value=max(gap_ghg(k) for k in feasible),
            result="pass" if all(gap_ghg(k) <= 1e-8 for k in feasible) else "fail"),
        row("stored real GVA log change against ln(PYP 2024 / CP 2023); largest gap (rounding of published CLV20)",
            len(feasible), len(feasible), value=max(gap_gva(k) for k in feasible), result="information"),
        row("hours and persons positive at both endpoints (needed only for a four-factor LMDI, not used)",
            len(feasible), len(labour), missing(feasible, labour), result="information"),
    ]
    for (variable, flag), members in sorted(flagged.items()):
        countries = sorted({k[0] for k in members})
        rows.append(row(f"{variable} flag '{flag}' at an endpoint (retained)", len(feasible), len(members),
                        " ".join(countries), result="information"))
    main_2023, main_2024 = tonnes(keys, START), tonnes(keys, END)
    for name, sample in (("S1", sorted(s1)), ("feasible", feasible)):
        for year, total in ((START, main_2023), (END, main_2024)):
            rows.append(row(f"share of main-sample GHG {year} (tonnes) covered", len(keys), len(sample), sample=name,
                            value=tonnes(sample, year) / total, result="information"))
    for r in rows:
        if r["result"] == "excluded" and r["item"].startswith("S1"):
            raise DecompositionStageError("an S1 unit is not decomposition-feasible")
    return rows, feasible


# ---------------------------------------------------------------- descriptive decomposition


def unit_rows(units: dict, feasible: list[tuple], s1: set) -> list[dict]:
    out = []
    for key in feasible:
        a, b = endpoint(units, key, END), endpoint(units, key, START)
        parts = lmdi.two_factor(b["ghg_t"], a["ghg_t"], a["dln_gva_real"])
        out.append({
            "country": key[0], "industry": key[1], "industry_class": CLASS_OF[key[1]], "in_s1_sample": key in s1,
            "ghg_2023_t": b["ghg_t"], "ghg_2024_t": a["ghg_t"], **parts,
            "stored_dln_ghg": a["dln_ghg"], "gva_cp_2023_meur": b["gva_cp_meur"], "gva_pyp_2024_meur": a["gva_pyp_meur"],
            "decoupling_tau0.01": lmdi.decoupling_class(parts["dln_gva_real"], parts["dln_ghg"], 0.01),
            "ghg_flags": "".join(sorted(set((b["ghg_flags"] or "") + (a["ghg_flags"] or "")))),
            "gva_change_flags": a["dln_gva_real_flags"] or "",
        })
    return out


def _aggregate(rows: list[dict]) -> dict:
    c0 = sum(r["ghg_2023_t"] for r in rows)
    c1 = sum(r["ghg_2024_t"] for r in rows)
    scale = sum(r["scale_t"] for r in rows)
    intensity = sum(r["intensity_t"] for r in rows)
    change = c1 - c0
    residual = scale + intensity - change
    if abs(residual) > lmdi.TOLERANCE * c1:
        raise DecompositionStageError(f"aggregate contributions do not reconstruct the change (residual {residual} t)")
    g = math.log(sum(r["gva_pyp_2024_meur"] for r in rows) / sum(r["gva_cp_2023_meur"] for r in rows))
    e = math.log(c1 / c0)
    return {"n_units": len(rows), "ghg_2023_t": c0, "ghg_2024_t": c1, "change_t": change, "scale_t": scale,
            "intensity_t": intensity, "residual_t": residual, "change_pct_of_2023": 100 * change / c0,
            "scale_pct_of_2023": 100 * scale / c0, "intensity_pct_of_2023": 100 * intensity / c0,
            "aggregate_dln_ghg": e, "aggregate_dln_gva_real": g, "aggregate_dln_ghg_intensity": e - g,
            "aggregate_decoupling_tau0.01": lmdi.decoupling_class(g, e, 0.01)}


def aggregates(rows: list[dict]) -> list[dict]:
    out = []
    for sample, members in (("S1", [r for r in rows if r["in_s1_sample"]]), ("feasible", rows)):
        groups = [("total", "all units", members)]
        groups += [("industry class", c, [r for r in members if r["industry_class"] == c]) for c in dr.CLASSES]
        groups += [("industry", i, [r for r in members if r["industry"] == i]) for i in sorted({r["industry"] for r in members})]
        groups += [("country", c, [r for r in members if r["country"] == c]) for c in sorted({r["country"] for r in members})]
        for kind, name, part in groups:
            out.append({"sample": sample, "group_type": kind, "group": name, **_aggregate(part)})
    return out


def decoupling(rows: list[dict]) -> list[dict]:
    out = []
    for sample, members in (("S1", [r for r in rows if r["in_s1_sample"]]), ("feasible", rows)):
        for tau in TAUS:
            for group in ("all units",) + tuple(dr.CLASSES):
                part = members if group == "all units" else [r for r in members if r["industry_class"] == group]
                classes = Counter(lmdi.decoupling_class(r["dln_gva_real"], r["dln_ghg"], tau) for r in part)
                weights = Counter()
                for r in part:
                    weights[lmdi.decoupling_class(r["dln_gva_real"], r["dln_ghg"], tau)] += r["ghg_2023_t"]
                total_w = sum(r["ghg_2023_t"] for r in part)
                for code, (kind, label) in lmdi.DECOUPLING.items():
                    out.append({"sample": sample, "tau": tau, "tau_role": "primary" if tau == 0.01 else "sensitivity",
                                "group": group, "class": code, "decoupling_type": kind, "label": label,
                                "count": classes[code], "n_units": len(part), "share_units": classes[code] / len(part),
                                "share_ghg_2023": weights[code] / total_w})
    return out


# ---------------------------------------------------------------- coefficient accounting split


def _scores(f: est.Fit, labels: list[str]) -> np.ndarray:
    index = {g: i for i, g in enumerate(sorted(set(labels)))}
    scores = np.zeros((len(index), f.x_tilde.shape[1]))
    np.add.at(scores, [index[g] for g in labels], f.x_tilde * f.resid[:, None])
    return scores


def coefficient_split(root: Path, obs: list[dict]) -> tuple[list[dict], dict]:
    reference = {r["outcome"]: r for r in econometrics_table(root, "econometrics_primary_models.csv")}
    model = er.Model("S1", "S1", "S1 common sample", obs)
    fits, rows = {}, {}
    for outcome in COMPONENTS:
        r, f, _ = er.estimate(model, outcome, kinds=("rademacher",), variants=False)
        a = reference[outcome]
        for column in ("estimate", "se_cr1", "boot_rademacher_p_two_sided"):
            ref = float(a[column])
            if not math.isclose(r[column], ref, rel_tol=REPRODUCTION_TOLERANCE, abs_tol=1e-12):
                raise DecompositionStageError(f"{outcome} {column}: {r[column]!r} differs from the econometrics-stage value {ref!r}")
        fits[outcome], rows[outcome] = f, r
    g = est.n_clusters(model.countries)
    f_y = fits["gva_real"]
    factor = g / (g - 1) * (f_y.n - 1) / (f_y.n - f_y.k)
    scores = {o: _scores(fits[o], model.countries) for o in COMPONENTS}
    bread = float(f_y.bread[0, 0])
    if any(not math.isclose(float(fits[o].bread[0, 0]), bread, rel_tol=1e-12) or fits[o].k != f_y.k for o in COMPONENTS):
        raise DecompositionStageError("the component fits do not share the regressor and fixed effects")

    def cov(a, b):
        return factor * bread * float(scores[a][:, 0] @ scores[b][:, 0]) * bread

    for o in COMPONENTS:
        if not math.isclose(cov(o, o), rows[o]["se_cr1"] ** 2, rel_tol=1e-10):
            raise DecompositionStageError(f"{o}: score-based CR1 variance differs from the econometrics-stage estimator")
    b = {o: rows[o]["estimate"] for o in COMPONENTS}
    v_y, v_i, c_yi, v_c = cov("gva_real", "gva_real"), cov("ghg_intensity", "ghg_intensity"), cov("gva_real", "ghg_intensity"), cov("ghg", "ghg")
    vcov = np.array([[v_y, c_yi], [c_yi, v_i]])
    wald = est.wald_test(np.array([b["gva_real"], b["ghg_intensity"]]), vcov, np.eye(2), g - 1)
    identity_gap = b["ghg"] - (b["gva_real"] + b["ghg_intensity"])
    variance_gap = v_c - (v_y + v_i + 2 * c_yi)
    out = []
    for o in COMPONENTS:
        r, a = rows[o], reference[o]
        out.append({"row_type": "coefficient", "item": er.LABEL[o], "outcome": o, "n_obs": r["n_obs"], "n_clusters": r["n_clusters"],
                    "sample_sha256": r["sample_sha256"], "estimate_x1000": r["estimate_x1000"], "se_cr1_x1000": r["se_cr1_x1000"],
                    "ci_low_x1000": r["ci_low_x1000"], "ci_high_x1000": r["ci_high_x1000"], "p_cr1": r["p_cr1"],
                    "p_boot_rademacher": r["boot_rademacher_p_two_sided"], "econometrics_estimate_x1000": float(a["estimate_x1000"]),
                    "matches_econometrics": True})
    corr = c_yi / math.sqrt(v_y * v_i)
    extra = [
        ("coefficient identity: GHG minus (real GVA + GHG intensity)", identity_gap * 1000, abs(identity_gap) <= IDENTITY_TOLERANCE,
         "same 302 units, regressor, country and industry effects, no weights"),
        ("CR1 covariance of the real GVA and GHG intensity coefficients (x 10^6)", c_yi * 1e6, None,
         "from the country cluster scores of the same fit"),
        ("CR1 correlation of the real GVA and GHG intensity coefficients", corr, None, "not assumed zero"),
        ("variance identity: Var(GHG) minus [Var(GVA) + Var(intensity) + 2 Cov] (x 10^6)", variance_gap * 1e6,
         abs(variance_gap) <= 1e-10 * v_c, "CR1; holds exactly because the residuals add up"),
        ("CR1 Wald test that both components are zero: F(2, 26)", wald["f"], None, f"p = {wald['p']:.4g}; exploratory"),
    ]
    for item, value, ok, note in extra:
        out.append({"row_type": "check" if ok is not None else "statistic", "item": item, "value": value,
                    "result": "" if ok is None else ("pass" if ok else "fail"), "note": note,
                    "wald_p": wald["p"] if item.startswith("CR1 Wald") else None})
    detail = {"b": b, "vcov": vcov, "df": g - 1, "wald": wald, "corr": corr, "identity_gap": identity_gap,
              "variance_gap": variance_gap, "rows": rows}
    return out, detail


# ---------------------------------------------------------------- joint outcome classification


def _weights(units: dict, obs: list[dict], year: int, column: str) -> dict:
    out = {}
    for o in obs:
        value = units[(o["country"], o["industry"])].get(year, {}).get(column)
        if value is not None and value > 0:
            out[(o["country"], o["industry"])] = value
    return out


def _is_j(cell: tuple) -> bool:
    return cell[0] == "up" and cell[1] in ("up", "near zero") and cell[2] == "down"


def joint_outcomes(root: Path, units: dict, obs: list[dict]) -> tuple[dict, list[dict]]:
    hours_w, ghg_w = _weights(units, obs, 2019, "hours_ths"), _weights(units, obs, START, "ghg_t")
    labour = {"hours": "hours", "persons": "persons"}
    cells = {(tau, var): {(o["country"], o["industry"]): tuple(er.category(o["y"][n], tau) for n in ("prod_hour", var, "ghg"))
                          for o in obs} for tau in TAUS for var in labour}
    # Consistency with the econometrics-stage cells (hours, all units).
    reference = econometrics_table(root, "econometrics_joint_classification.csv")
    mismatches = 0
    for r in reference:
        cell = (r["prod_hour"], r["hours"], r["ghg"])
        count = sum(1 for c in cells[(float(r["tau"]), "hours")].values() if c == cell)
        mismatches += count != int(r["count"])
    groups = [("all units", "all", None)] + [("industry class", c, set(dr.CLASSES[c])) for c in dr.CLASSES]
    groups += [("industry", i, {i}) for i in sorted({o["industry"] for o in obs})]
    by_group = []
    for tau in TAUS:
        for kind, name, members in groups:
            keys = [k for k in cells[(tau, "hours")] if members is None or k[1] in members]
            hours_cells = [cells[(tau, "hours")][k] for k in keys]
            j = [k for k in keys if _is_j(cells[(tau, "hours")][k])]
            j_head = [k for k in keys if _is_j(cells[(tau, "persons")][k])]
            hw = [k for k in keys if k in hours_w]
            by_group.append({
                "tau": tau, "tau_role": "primary" if tau == 0.01 else "sensitivity", "group_type": kind, "group": name,
                "n_units": len(keys), "productivity_up": sum(c[0] == "up" for c in hours_cells),
                "productivity_near_zero": sum(c[0] == "near zero" for c in hours_cells),
                "productivity_down": sum(c[0] == "down" for c in hours_cells),
                "all_three_near_zero": sum(c == ("near zero",) * 3 for c in hours_cells),
                "pattern_J": len(j), "share_J_units": len(j) / len(keys),
                "share_J_hours_2019": sum(hours_w[k] for k in j if k in hours_w) / sum(hours_w[k] for k in hw) if hw else None,
                "n_units_hours_weighted": len(hw),
                "share_J_ghg_2023": sum(ghg_w[k] for k in j) / sum(ghg_w[k] for k in keys),
                "pattern_J_headcount": len(j_head), "share_J_headcount_units": len(j_head) / len(keys),
            })
    by_class, headcount = [], []
    for tau in TAUS:
        for name in dr.CLASSES:
            keys = [k for k in cells[(tau, "hours")] if k[1] in dr.CLASSES[name]]
            counts = Counter(cells[(tau, "hours")][k] for k in keys)
            for cell in _all_cells():
                by_class.append({"tau": tau, "industry_class": name, "prod_hour": cell[0], "hours": cell[1], "ghg": cell[2],
                                 "pattern_J": _is_j(cell), "count": counts[cell], "n_units": len(keys),
                                 "share": counts[cell] / len(keys)})
        counts = Counter(cells[(tau, "persons")].values())
        weights = Counter()
        for k, c in cells[(tau, "persons")].items():
            weights[c] += ghg_w[k]
        for cell in _all_cells():
            headcount.append({"tau": tau, "prod_hour": cell[0], "persons": cell[1], "ghg": cell[2], "pattern_J_headcount": _is_j(cell),
                              "count": counts[cell], "n_units": len(obs), "share": counts[cell] / len(obs),
                              "share_ghg_2023": weights[cell] / sum(ghg_w.values())})
    missing = missingness(units)
    return {"by_group": by_group, "by_class": by_class, "headcount": headcount, "missing": missing,
            "econometrics_mismatches": mismatches, "econometrics_rows": len(reference)}, missing


def _all_cells():
    return [(p, h, e) for p in er.CATEGORIES for h in er.CATEGORIES for e in er.CATEGORIES]


def missingness(units: dict) -> list[dict]:
    """Which 2023->2024 inputs of the classification exist for each main-sample unit (324 units)."""
    patterns = defaultdict(list)
    for key in sorted(units):
        a, b = endpoint(units, key, END), endpoint(units, key, START)
        have = {
            "exposure_change": a.get("ai_tany_pct") is not None and b.get("ai_tany_pct") is not None,
            "real_gva_change": a.get("dln_gva_real") is not None, "hours_change": a.get("dln_hours") is not None,
            "persons_change": a.get("dln_persons") is not None, "ghg_change": a.get("dln_ghg") is not None,
        }
        patterns[tuple(have.items())].append(key)
    out = []
    for pattern, keys in sorted(patterns.items(), key=lambda kv: -len(kv[1])):
        have = dict(pattern)
        classifiable = have["real_gva_change"] and have["hours_change"] and have["ghg_change"]
        out.append({**have, "n_units": len(keys), "classifiable_hours": classifiable,
                    "classifiable_headcount": have["real_gva_change"] and have["persons_change"] and have["ghg_change"],
                    "in_s1_sample": classifiable and have["exposure_change"] and have["persons_change"],
                    "units": " ".join(f"{c}:{i}" for c, i in keys) if len(keys) <= 40 else f"{len(keys)} units"})
    return out


# ---------------------------------------------------------------- run and verification


def run_decomposition(config: ProjectConfig, version_id: str | None = None) -> dict:
    root = config.root
    version_rows, units, dropped, obs = load(config, version_id)
    s1 = {(o["country"], o["industry"]) for o in obs}
    feas_rows, feasible = feasibility(units, s1)
    units_out = unit_rows(units, feasible, s1)
    agg = aggregates(units_out)
    dec = decoupling(units_out)
    split_rows, split = coefficient_split(root, obs)
    joint, missing = joint_outcomes(root, units, obs)

    worst_unit = max(abs(r["residual_t"]) / max(r["ghg_2023_t"], r["ghg_2024_t"]) for r in units_out)
    worst_agg = max(abs(r["residual_t"]) / r["ghg_2024_t"] for r in agg)
    years = {t for k in units for t in units[k]}
    checks = [
        {"check": "data version verified", "n_checked": len(version_rows), "n_failed": 0, "result": "pass",
         "detail": version_rows[0]["version_id"]},
        {"check": "econometrics outputs match results/econometrics_outputs_manifest.csv", "n_checked": 1, "n_failed": 0,
         "result": "pass", "detail": ""},
        {"check": "no year after 2024 in any input (2025 rows removed)", "n_checked": len(years), "n_failed": sum(t > 2024 for t in years),
         "result": "pass" if max(years) <= 2024 else "fail", "detail": f"{dropped} rows of 2025 removed"},
        {"check": "rebuilt S1 sample identical to the econometrics-stage S1 sample (sample hash)", "n_checked": len(obs), "n_failed": 0,
         "result": "pass", "detail": er.sample_sha256(obs)},
        {"check": "unit contributions reconstruct the observed GHG change (relative to the larger endpoint, tolerance 1e-9)",
         "n_checked": len(units_out), "n_failed": 0, "result": "pass", "detail": f"largest relative residual {worst_unit:.1e}"},
        {"check": "summed contributions reconstruct every aggregate change", "n_checked": len(agg), "n_failed": 0, "result": "pass",
         "detail": f"largest relative residual {worst_agg:.1e}"},
        {"check": "re-estimated S1 coefficients and bootstrap p-values equal the econometrics-stage values", "n_checked": 3 * 3,
         "n_failed": 0, "result": "pass", "detail": "estimate, CR1 SE, bootstrap p for GHG, real GVA, GHG intensity"},
        {"check": "coefficient identity GHG = real GVA + GHG intensity (same sample, regressor, effects, weights)", "n_checked": 1,
         "n_failed": int(abs(split["identity_gap"]) > IDENTITY_TOLERANCE),
         "result": "pass" if abs(split["identity_gap"]) <= IDENTITY_TOLERANCE else "fail", "detail": f"gap {split['identity_gap']:.1e}"},
        {"check": "CR1 variance identity Var(GHG) = Var(GVA) + Var(intensity) + 2 Cov", "n_checked": 1,
         "n_failed": int(abs(split["variance_gap"]) > 1e-10 * split["rows"]["ghg"]["se_cr1"] ** 2),
         "result": "pass" if abs(split["variance_gap"]) <= 1e-10 * split["rows"]["ghg"]["se_cr1"] ** 2 else "fail",
         "detail": f"gap {split['variance_gap']:.1e}"},
        {"check": "recomputed joint classification reproduces the econometrics-stage cell counts",
         "n_checked": joint["econometrics_rows"], "n_failed": joint["econometrics_mismatches"],
         "result": "pass" if joint["econometrics_mismatches"] == 0 else "fail", "detail": ""},
        {"check": "decoupling classes exhaustive and exclusive (counts sum to units in every group and threshold)",
         "n_checked": len(dec) // len(lmdi.DECOUPLING), "n_failed": _class_sum_failures(dec), "result":
         "pass" if _class_sum_failures(dec) == 0 else "fail", "detail": ""},
    ]
    failed = [c for c in checks if c["result"] != "pass"]
    if failed:
        raise DecompositionStageError("checks failed: " + "; ".join(c["check"] for c in failed))

    out = {
        "decomposition_feasibility.csv": feas_rows,
        "decomposition_lmdi_components.csv": units_out,
        "decomposition_lmdi_aggregates.csv": agg,
        "decomposition_decoupling.csv": dec,
        "decomposition_coefficient_split.csv": split_rows,
        "decomposition_joint_outcomes_by_group.csv": joint["by_group"],
        "decomposition_joint_outcomes_by_class.csv": joint["by_class"],
        "decomposition_joint_outcomes_headcount.csv": joint["headcount"],
        "decomposition_joint_outcomes_missing.csv": missing,
        "decomposition_checks.csv": checks,
    }
    common = {"data_version": version_rows[0]["version_id"],
              "panel_sha256": next(r for r in version_rows if r["item"].endswith(PANEL_FILE))["sha256"],
              "econometrics_manifest_sha256": sha256_file(root / er.MANIFEST)}
    manifest = []
    for name, table in out.items():
        path = root / TABLES / name
        n = dr.write_table(path, table)
        manifest.append({"file": (TABLES / name).as_posix(), "rows": n, "sha256": sha256_file(path)} | common)
    dr.write_table(root / MANIFEST, manifest)
    return {"outputs": manifest, "checks": checks, **common}


def _class_sum_failures(dec: list[dict]) -> int:
    totals = defaultdict(int)
    n = {}
    for r in dec:
        key = (r["sample"], r["tau"], r["group"])
        totals[key] += r["count"]
        n[key] = r["n_units"]
    return sum(totals[k] != n[k] for k in totals)


def verify_outputs(root: Path) -> list[str]:
    """Differences between the decomposition outputs on disk and their manifest (empty when everything matches)."""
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
    if rows and rows[0]["econometrics_manifest_sha256"] != sha256_file(root / er.MANIFEST):
        problems.append("econometrics manifest changed since the run")
    return problems
