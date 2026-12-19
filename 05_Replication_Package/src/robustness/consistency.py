"""Internal consistency checks run by `aise robustness`.

- The S1, B', B, P1 and B-placebo estimates, Holm values and the joint classification are re-estimated with the robustness
  estimator and compared with the econometrics outputs (formatted values must be equal).
- Accounting identities between coefficients estimated on identical samples, and the CR1 variance identity of the
  coefficient split (GHG = real GVA + GHG intensity).
- An audit of non-finite bootstrap statistics in the primary bootstraps.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from design import run as dr
from econometrics import claims
from econometrics import run as er

from . import models


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _fmt(value) -> str:
    return dr._format(value)


def compare_rows(label: str, ours: dict, reference: dict, keys: dict[str, str]) -> list[dict]:
    out = []
    for mine, theirs in keys.items():
        a, b = _fmt(ours.get(mine)), reference.get(theirs, "")
        out.append({"check": label, "quantity": theirs, "this_run": a, "reference_value": b, "result": "pass" if a == b else "fail"})
    return out


KEYS = {"estimate": "estimate", "se_cr1": "se_cr1", "ci_low": "ci_low", "ci_high": "ci_high", "p_cr1": "p_cr1",
        "boot_rademacher_p": "boot_rademacher_p_two_sided", "n_obs": "n_obs", "sample_sha256": "sample_sha256"}


def econometrics_reproduction(root: Path, s1: dict[str, models.Result], webb: dict[str, float], others: dict[str, dict[str, models.Result]]) -> list[dict]:
    tables = root / "results" / "tables"
    rows = []
    reference = {r["outcome"]: r for r in read(tables / "econometrics_primary_models.csv")}
    for outcome, res in s1.items():
        rows += compare_rows(f"S1 {outcome}", res.row, reference[outcome], KEYS)
        rows += compare_rows(f"S1 {outcome}", {"webb": webb[outcome]}, reference[outcome], {"webb": "boot_webb_p_two_sided"})
    holm_c = claims.holm([s1[o].row["p_cr1"] for o in er.PRIMARY])
    holm_b = claims.holm([s1[o].row["boot_rademacher_p"] for o in er.PRIMARY])
    for o, hc, hb in zip(er.PRIMARY, holm_c, holm_b):
        rows += compare_rows(f"S1 {o} Holm", {"hc": hc, "hb": hb}, reference[o], {"hc": "holm_p_cr1", "hb": "holm_boot_rademacher_p_two_sided"})
    secondary = read(tables / "econometrics_secondary_designs.csv") + [r for r in read(tables / "econometrics_falsification.csv") if not r.get("sample_note")]
    for design, results in others.items():
        for outcome, res in results.items():
            ref = next(r for r in secondary if r["design"] == design and r["outcome"] == outcome)
            rows += compare_rows(f"{design} {outcome}", res.row, ref, KEYS)
    return rows


def joint_classification_reproduction(root: Path, units: dict, s1_obs: list[dict]) -> list[dict]:
    model = er.Model("S1", "S1", "common sample (exposure and all four core changes)", s1_obs)
    cells, _ = er.joint_classification({"obs": s1_obs, "model": model}, units)
    reference = read(root / "results" / "tables" / "econometrics_joint_classification.csv")
    rows = []
    for mine, theirs in zip(cells, reference):
        same = all(_fmt(mine[k]) == theirs[k] for k in theirs)
        rows.append({"check": "joint classification cell", "quantity": f"tau {theirs['tau']}: {theirs['prod_hour']}/{theirs['hours']}/{theirs['ghg']}",
                     "this_run": _fmt(mine["count"]), "reference_value": theirs["count"], "result": "pass" if same else "fail"})
    if len(cells) != len(reference):
        rows.append({"check": "joint classification cells", "quantity": "number of cells", "this_run": len(cells),
                     "reference_value": len(reference), "result": "fail"})
    return rows


def identity_rows(spec: models.Spec, results: dict[str, models.Result]) -> list[dict]:
    """b_prod_hour = b_gva - b_hours, b_ghg_intensity = b_ghg - b_gva, b_prod_person = b_gva - b_persons (same sample)."""
    if not spec.common_sample() or spec.controls or spec.weights.startswith("2019 real GVA"):
        return []
    rows = []
    for derived, (a, b) in dr.DERIVED.items():
        if not all(k in results for k in (derived, a, b)):
            continue
        gap = results[derived].row["estimate"] - (results[a].row["estimate"] - results[b].row["estimate"])
        rows.append({"check": f"identity {spec.spec_id}", "quantity": f"b_{derived} = b_{a} - b_{b}", "this_run": f"{gap:.2e}",
                     "reference_value": "0 (tolerance 1e-12)", "result": "pass" if abs(gap) < 1e-12 else "fail"})
    return rows


def variance_identity(s1: dict[str, models.Result], root: Path) -> list[dict]:
    """Var(b_GHG) = Var(b_GVA) + Var(b_intensity) + 2 Cov, all CR1 from the cluster scores of one fit design."""
    _, s_ghg = models.scores(s1["ghg"])
    _, s_gva = models.scores(s1["gva_real"])
    _, s_int = models.scores(s1["ghg_intensity"])
    f = s1["ghg"].fit
    g = len(s_ghg)
    factor = g / (g - 1) * (f.n - 1) / (f.n - f.k) * float(f.bread[0, 0]) ** 2
    var = {k: factor * float(s @ s) for k, s in (("ghg", s_ghg), ("gva", s_gva), ("int", s_int))}
    cov = factor * float(s_gva @ s_int)
    gap = var["ghg"] - (var["gva"] + var["int"] + 2 * cov)
    split = {r["outcome"]: r for r in read(root / "results" / "tables" / "decomposition_coefficient_split.csv") if r["row_type"] == "coefficient"}
    rows = [{"check": "CR1 variance identity (GHG = GVA + intensity)", "quantity": "Var - (Var + Var + 2 Cov)",
             "this_run": f"{gap:.2e}", "reference_value": "0 (tolerance 1e-12 relative)",
             "result": "pass" if abs(gap) <= 1e-12 * var["ghg"] else "fail"},
            {"check": "CR1 correlation of the GVA and intensity components", "quantity": "correlation",
             "this_run": f"{cov / (var['gva'] * var['int']) ** 0.5:.4f}", "reference_value": "−0.48 (decomposition)", "result": "recorded"}]
    for outcome in ("ghg", "gva_real", "ghg_intensity"):
        rows += compare_rows(f"decomposition coefficient split {outcome}", {"e": models.SCALE * s1[outcome].row["estimate"]},
                             split[outcome], {"e": "estimate_x1000"})
    return rows


def bootstrap_audit(results: dict[str, dict[str, models.Result]], webb: dict[str, models.Result]) -> list[dict]:
    """Non-finite bootstrap statistics at the null 0 and, for hours and persons, at every null of the reliability grid."""
    rows = []
    for model, by_outcome in results.items():
        for outcome, res in by_outcome.items():
            for kind, w in (("rademacher", res.boot), ("webb", webb.get(outcome) if model == "S1" else None)):
                if w is None:
                    continue
                nulls = [0.0]
                if model == "S1" and outcome in er.LABOUR:
                    nulls += [-g * m for m in claims.MARGINS for g in claims.GRID]
                bad = sum(int((~np.isfinite(w.t_boot(n))).sum()) for n in nulls)
                rows.append({"model": model, "outcome": outcome, "weights": kind, "n_nulls": len(nulls),
                             "n_statistics": len(nulls) * w.replications, "n_nonfinite": bad, "result": "pass" if bad == 0 else "flag"})
    return rows
