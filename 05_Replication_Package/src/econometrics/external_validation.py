"""Validation of the estimators against established implementations (optional; separate environment).

The analysis needs numpy only. This script also needs statsmodels, scipy and wildboottest (pinned in
requirements-validation.txt), so it is run with a separate interpreter:

    <python with requirements-validation.txt> -I src/econometrics/external_validation.py [--real]

It writes results/tables/econometrics_validation_external.csv with the package versions. Checks:
- a synthetic panel (seeded, in memory): coefficient, CR1, HC1 and two-way standard errors against statsmodels OLS
  with explicit dummies; WCR bootstrap t statistics and p-values against wildboottest (WildboottestCL, "11" type, null
  imposed) under full enumeration of Rademacher weights, at several null values (by shifting y);
- Petersen's public test data (optional; place test_data.txt in data/benchmarks/petersen/): coefficient and clustered
  standard errors against the published four-decimal values and statsmodels;
- Holm adjustments against statsmodels.stats.multitest; t and F tail probabilities against scipy.stats;
- with --real (after `python -m aise econometrics`): the S1 coefficients and standard errors against statsmodels on the
  analysis sample, and the bootstrap p-values against wildboottest with its own random draws (agreement within Monte
  Carlo error, since the draws differ).
"""

from __future__ import annotations

import csv
import importlib.metadata as md
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import scipy.stats as st  # noqa: E402
from statsmodels.regression import linear_model as sm  # noqa: E402  (statsmodels.api loads an extension blocked here)
from statsmodels.stats.multitest import multipletests  # noqa: E402
from wildboottest.wildboottest import WildboottestCL  # noqa: E402

from design import support  # noqa: E402
from econometrics import bootstrap, claims  # noqa: E402
from econometrics import estimation as est  # noqa: E402

OUT = ROOT / "results" / "tables" / "econometrics_validation_external.csv"
PETERSEN = ROOT / "data" / "benchmarks" / "petersen" / "test_data.txt"
PETERSEN_PUBLISHED = {"coef_x": 1.0348, "se_ols_x": 0.0286, "se_firm_x": 0.0506, "se_year_x": 0.0334, "se_twoway_x": 0.0536,
                      "coef_const": 0.0297, "se_firm_const": 0.0670, "se_year_const": 0.0234, "se_twoway_const": 0.0651}
ROWS: list[dict] = []


def record(check: str, reference: str, quantity: str, ours: float, theirs: float, tolerance: float, kind: str = "abs") -> None:
    diff = abs(ours - theirs)
    limit = tolerance if kind == "abs" else tolerance * max(abs(theirs), 1e-300)
    ROWS.append({"check": check, "reference": reference, "quantity": quantity, "ours": ours, "reference_value": theirs,
                 "abs_difference": diff, "tolerance": f"{tolerance:g} ({kind})", "result": "pass" if diff <= limit else "fail"})


def synthetic(g: int, j: int, seed: int):
    """Seeded synthetic panel (in memory) with a known data-generating process."""
    rng = np.random.default_rng(seed)
    countries = np.repeat(np.arange(g), j)
    industries = np.tile(np.arange(j), g)
    ca, ib, shock = rng.normal(size=g), rng.normal(size=j), rng.normal(size=g)
    x = ca[countries] + ib[industries] + rng.normal(size=g * j)
    y = 0.4 * x + 2 * ca[countries] - ib[industries] + shock[countries] + rng.normal(size=g * j) * (1 + 0.5 * (industries % 2))
    return countries, industries, x, y


def full_design(countries, industries, x):
    cols = [x, np.ones(len(x))]
    cols += [(countries == c).astype(float) for c in np.unique(countries)[1:]]
    cols += [(industries == i).astype(float) for i in np.unique(industries)[1:]]
    return np.column_stack(cols)


def check_ols(label: str, countries, industries, x, y) -> None:
    z = full_design(countries, industries, x)
    ols = sm.OLS(y, z)
    f = est.fit(y, x, est.dummies([list(countries), list(industries)], len(x)))
    cl = ols.fit(cov_type="cluster", cov_kwds={"groups": countries})
    hc = ols.fit(cov_type="HC1")
    tw = ols.fit(cov_type="cluster", cov_kwds={"groups": np.column_stack([countries, industries])})
    record(label, "statsmodels OLS with dummies", "coefficient", float(f.coef[0]), float(cl.params[0]), 1e-10, "rel")
    record(label, "statsmodels cluster (use_correction)", "CR1 SE", math.sqrt(est.cluster_vcov(f, list(countries))[0, 0]),
           float(cl.bse[0]), 1e-9, "rel")
    record(label, "statsmodels HC1", "HC1 SE", math.sqrt(est.hc1_vcov(f)[0, 0]), float(hc.bse[0]), 1e-9, "rel")
    record(label, "statsmodels two-way cluster", "two-way SE",
           math.sqrt(est.twoway_vcov(f, list(countries), list(industries))[0, 0]), float(tw.bse[0]), 1e-9, "rel")


def wildboot(z, y, clusters, b, weights_type="rademacher", seed=1, null=0.0, x=None):
    """wildboottest WCR ("11", null imposed) for H0: coefficient on column 0 = null, by shifting y."""
    shifted = y - null * x if null else y
    r = np.zeros(z.shape[1])
    r[0] = 1.0
    wb = WildboottestCL(X=z, Y=shifted, cluster=clusters, R=r, B=b, seed=seed, parallel=False)
    wb.get_scores(bootstrap_type="11", impose_null=True)
    wb.get_weights(weights_type=weights_type)
    wb.get_numer()
    wb.get_denom()
    wb.get_tboot()
    wb.get_vcov()
    wb.get_tstat()
    out = {}
    for kind in ("two-tailed", ">", "<"):
        wb.get_pvalue(pval_type=kind)
        out[kind] = float(wb.pvalue)
    return float(np.ravel(wb.t_stat)[0]), np.sort(np.ravel(wb.t_boot)), out


def check_enumeration() -> None:
    g = 10
    countries, industries, x, y = synthetic(g, 5, 3)
    z = full_design(countries, industries, x)
    f = est.fit(y, x, est.dummies([list(countries), list(industries)], len(x)))
    ours = bootstrap.WildClusterRestricted(y, x, f.nuisance, list(countries), bootstrap.enumeration(g))
    for null in (0.0, 0.3, -0.5):
        t, tb, p = wildboot(z, y, countries, 9999, null=null, x=x)
        mine = np.sort(ours.t_boot(null))
        label = f"WCR full enumeration (2^{g} draws), H0: b = {null:g}"
        record(label, "wildboottest 0.3 WildboottestCL", "observed t", ours.t_observed(null), t, 1e-9, "rel")
        record(label, "wildboottest 0.3 WildboottestCL", "max |sorted t* difference|", float(np.max(np.abs(mine - tb))), 0.0, 1e-8)
        tie = 2 / 2**g  # the two sign vectors +-1 reproduce |t| exactly: counted by us ("at least as extreme"), not by wildboottest
        record(label, "wildboottest p (strict inequality)", "p two-sided", ours.p_value(null), p["two-tailed"], tie + 1e-12)
        record(label, "wildboottest p (strict inequality)", "p greater", ours.p_value(null, "greater"), p[">"], tie + 1e-12)
        record(label, "wildboottest p (strict inequality)", "p less", ours.p_value(null, "less"), p["<"], tie + 1e-12)


def check_petersen() -> None:
    if not PETERSEN.exists():
        ROWS.append({"check": "Petersen benchmark", "reference": "file missing", "quantity": "", "result": "not run"})
        return
    data = np.loadtxt(PETERSEN)
    firm, year, x, y = data[:, 0].astype(int), data[:, 1].astype(int), data[:, 2], data[:, 3]
    z = np.column_stack([x, np.ones(len(x))])
    f = est.fit(y, z, np.zeros((len(x), 1)), names=("x", "const"))
    ses = {"firm": est.cluster_vcov(f, list(firm)), "year": est.cluster_vcov(f, list(year)),
           "twoway": est.twoway_vcov(f, list(firm), list(year))}
    ols = sm.OLS(y, z)
    plain = ols.fit()
    record("Petersen (2009) test data", "published, 4 decimals", "coefficient x", round(float(f.coef[0]), 4), PETERSEN_PUBLISHED["coef_x"], 1e-12)
    record("Petersen (2009) test data", "published, 4 decimals", "coefficient constant", round(float(f.coef[1]), 4), PETERSEN_PUBLISHED["coef_const"], 1e-12)
    record("Petersen (2009) test data", "statsmodels OLS", "OLS SE x", math.sqrt(f.bread[0, 0] * float(f.resid @ f.resid) / f.df_resid),
           float(plain.bse[0]), 1e-9, "rel")
    for name, cov, sm_cov in (("firm", ses["firm"], ols.fit(cov_type="cluster", cov_kwds={"groups": firm})),
                              ("year", ses["year"], ols.fit(cov_type="cluster", cov_kwds={"groups": year})),
                              ("twoway", ses["twoway"], ols.fit(cov_type="cluster", cov_kwds={"groups": np.column_stack([firm, year])}))):
        for j, coef in ((0, "x"), (1, "const")):
            se = math.sqrt(cov[j, j])
            record("Petersen (2009) test data", "published, 4 decimals", f"SE {coef}, clustered by {name}", round(se, 4),
                   PETERSEN_PUBLISHED[f"se_{name}_{coef}"], 1e-12)
            record("Petersen (2009) test data", "statsmodels", f"SE {coef}, clustered by {name}", se, float(sm_cov.bse[j]), 1e-9, "rel")


def check_scalar_functions() -> None:
    rng = np.random.default_rng(8)
    for trial in range(5):
        p = list(rng.uniform(0, 0.2, size=3))
        mine = claims.holm(p)
        theirs = multipletests(p, method="holm")[1]
        record("Holm adjustment", "statsmodels multipletests", f"max difference, draw {trial}",
               float(np.max(np.abs(np.array(mine) - theirs))), 0.0, 1e-12)
    for df in (11, 26, 263):
        record("t quantile 0.975", "scipy.stats.t.ppf", f"df {df}", support.t_quantile(0.975, df), float(st.t.ppf(0.975, df)), 1e-8)
        for value in (0.5, 2.0, 4.0):
            record("t tail", "scipy.stats.t.sf", f"df {df}, t {value}", 1 - support.t_cdf(value, df), float(st.t.sf(value, df)), 1e-9)
    for f_value in (0.4, 2.5, 6.0):
        out = est.wald_test(np.array([math.sqrt(f_value), math.sqrt(f_value)]), np.eye(2), np.eye(2), 26)
        record("F(2, 26) tail", "scipy.stats.f.sf", f"F {f_value}", out["p"], float(st.f.sf(f_value, 2, 26)), 1e-12)


def check_real() -> None:
    from econometrics import plan
    from econometrics import run as er
    from aise.config import load_config
    from aise.inputs import load_sample

    config = load_config(ROOT)
    eligibility = plan.plan_eligibility(ROOT)
    units, _ = er.units_to_2024(load_sample(config, "main"))
    _, obs = er.build(units, "S1", eligibility)
    with (ROOT / "results" / "tables" / "econometrics_primary_models.csv").open(encoding="utf-8", newline="") as handle:
        table = {r["outcome"]: r for r in csv.DictReader(handle)}
    countries = np.array([o["country"] for o in obs])
    industries = np.array([o["industry"] for o in obs])
    c_codes = np.unique(countries, return_inverse=True)[1]
    i_codes = np.unique(industries, return_inverse=True)[1]
    x = np.array([o["x"] for o in obs])
    z = full_design(c_codes, i_codes, x)
    for outcome in er.OUTCOMES:
        y = np.array([o["y"][outcome] for o in obs])
        ols = sm.OLS(y, z)
        cl = ols.fit(cov_type="cluster", cov_kwds={"groups": c_codes})
        r = table[outcome]
        label = f"S1 real data: {outcome}"
        record(label, "statsmodels OLS with dummies", "coefficient", float(r["estimate"]), float(cl.params[0]), 1e-5, "rel")
        record(label, "statsmodels cluster", "CR1 SE", float(r["se_cr1"]), float(cl.bse[0]), 1e-5, "rel")
        record(label, "statsmodels HC1", "HC1 SE", float(r["se_hc1"]), float(ols.fit(cov_type="HC1").bse[0]), 1e-5, "rel")
        record(label, "statsmodels two-way", "two-way SE", float(r["se_twoway"]),
               float(ols.fit(cov_type="cluster", cov_kwds={"groups": np.column_stack([c_codes, i_codes])}).bse[0]), 1e-5, "rel")
        _, _, p = wildboot(z, y, c_codes, 9999, seed=20261212)
        ours = float(r["boot_rademacher_p_two_sided"])
        mc = 4 * math.sqrt(max(ours * (1 - ours), 1e-4) / 9999) * math.sqrt(2) + 1e-4
        record(label, "wildboottest, own random draws (B = 9999)", "WCR p two-sided (Monte Carlo agreement)", ours, p["two-tailed"], mc)
    primary = [float(table[o]["p_cr1"]) for o in er.PRIMARY]
    record("S1 real data: Holm (CR1)", "statsmodels multipletests", "max difference",
           max(abs(float(table[o]["holm_p_cr1"]) - v) for o, v in zip(er.PRIMARY, multipletests(primary, method="holm")[1])), 0.0, 1e-6)


def main() -> int:
    countries, industries, x, y = synthetic(12, 6, 21)
    check_ols("synthetic panel (12 clusters x 6 industries)", countries, industries, x, y)
    check_enumeration()
    check_petersen()
    check_scalar_functions()
    if "--real" in sys.argv:
        check_real()
    versions = "; ".join(f"{p} {md.version(p)}" for p in ("numpy", "scipy", "statsmodels", "wildboottest"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = ["check", "reference", "quantity", "ours", "reference_value", "abs_difference", "tolerance", "result", "packages"]
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in ROWS:
            row["packages"] = versions + f"; Python {sys.version.split()[0]}"
            writer.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in row.items()})
    failed = [r for r in ROWS if r["result"] == "fail"]
    print(f"{len(ROWS)} checks, {len(failed)} failed; written to {OUT.relative_to(ROOT).as_posix()}")
    for r in failed:
        print("FAIL", r)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
