"""Design diagnostics (`python -m aise design`): support, precision and minimum detectable effects of the candidate
specifications, before any estimation.

For each candidate design, estimation sample and exposure measure, the run computes:
- exposure-only statistics: identifying variation under the design's fixed effects, rank and degrees of freedom, cluster
  leverage and the effective number of clusters (`design_exposure_support.csv`);
- outcome-only statistics: residual SD of each outcome under the same fixed effects (`design_outcome_precision.csv`);
- their scalar combination: predicted standard errors, minimum detectable effects and the power of the labour
  non-inferiority criterion at a true slope of zero (`design_mde.csv`);
- exposure-only noise bounds from consecutive survey changes, for the diagnostic sample and for its overlap with the S1
  sample (`design_exposure_reliability.csv`);
- what the assumed exposure reliability implies for the S1 preservation thresholds, the approximate power of the
  preservation test and the approximate minimum detectable underlying associations (`design_reliability_sensitivity.csv`).
Rows that describe a design carry its estimation status. Diagnostics of a deferred design document its support; they do not
authorize its estimation. No statistic relates exposure values to outcome values.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aise.config import ProjectConfig
from aise.inputs import PANEL_FILE, load_sample, sha256_file, verify_inputs

from . import support

TABLES = Path("results") / "tables"
MANIFEST = Path("results") / "design_outputs_manifest.csv"

# One-year log changes in the panel. Window changes are sums of consecutive one-year changes.
CORE = {"gva_real": "dln_gva_real", "hours": "dln_hours", "persons": "dln_persons", "ghg": "dln_ghg"}
DERIVED = {"prod_hour": ("gva_real", "hours"), "prod_person": ("gva_real", "persons"), "ghg_intensity": ("ghg", "gva_real")}
OUTCOMES = ("prod_hour", "hours", "ghg", "persons", "gva_real", "ghg_intensity", "prod_person")
LABOUR_OUTCOMES = ("hours", "persons")
PRIMARY_OUTCOMES = ("prod_hour", "hours", "ghg")

# Labour non-inferiority margins in log points per percentage point of adoption: the proposed margin (0.0005) and its
# pre-specified sensitivity values. They apply to hours; persons are reported at the same values.
MARGINS = (0.00025, 0.0005, 0.001)
# Design effects for the predicted standard error: 1 (independent errors) and 2 (an allowance for heteroskedasticity and
# residual within-country dependence that cannot be estimated without relating exposure to outcomes).
DESIGN_EFFECTS = (1.0, 2.0)
# Assumed reliabilities of the residualized S1 exposure change for the preservation and joint claims. 1 is the
# observed scale; 0.495 is the upper bound estimated in the 288-unit diagnostic sample, not a lower bound.
RELIABILITY_GRID = (1.0, 0.495, 0.4, 0.3, 0.2, 0.1)
# Support flag: G*(rho = 0) below the first value or one observation above the second.
FLAG_G_STAR, FLAG_OBS_SHARE = 10.0, 0.20
PLANNING_BASIS = "approximate planning value: predicted SE and central t; not the clustered-bootstrap inference"

# Estimation status. A design that needs 2025 outcomes or a 2025 exposure is deferred.
ELIGIBLE = "eligible"
DEFERRED = "deferred (diagnostic only)"
NOT_ESTIMATED = "not estimated (weak support)"
NOT_ESTIMATED_EXPOSURES = ("TAR",)  # one observation carries 26% of its identifying variation

CLASSES = {  # industry classes of the heterogeneity analysis, defined from NACE content only
    "E": ("C19-C23", "C24_C25", "D_E", "H"),
    "M": ("C10-C18", "C26-C33"),
    "S": ("F", "G", "I", "J", "M", "N"),
}

ITEMS = ("TTM", "TSR", "TNLG", "TIR", "TML", "TPA", "TAR")  # the seven technologies of 2021-2024 (items a-g)
STABLE_ITEMS = ("TSR", "TML", "TAR")  # worded identically 2021-2025
EXPOSURE_COLUMNS = {"headline": "ai_tany_pct", "among_classified": "ai_tany_among_classified_pct"} | {
    item: f"ai_{item.lower()}_pct" for item in ITEMS
}
FLAG_COLUMNS = {"headline": "ai_tany_flag", "among_classified": "ai_tany_flag"} | {item: f"ai_{item.lower()}_flag" for item in ITEMS}
AI_WAVES = (2021, 2023, 2024, 2025)


@dataclass(frozen=True)
class Period:
    """One exposure-outcome pairing. exposure: ("level", w) or ("change", w0, w1); window: outcome start and end years."""

    label: str
    exposure: tuple
    window: tuple[int, int]
    annualize: bool = False
    also_require: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class Design:
    key: str
    role: str
    description: str
    effects: str
    periods: tuple[Period, ...]
    exposures: tuple[str, ...] = ("headline",)
    samples: tuple[str, ...] = ("main",)
    classes: bool = False
    estimation: str = ELIGIBLE

    def status(self, exposure: str) -> str:
        return NOT_ESTIMATED if self.estimation == ELIGIBLE and exposure in NOT_ESTIMATED_EXPOSURES else self.estimation

    def needs_2025(self) -> bool:
        return any(p.window[1] >= 2025 or 2025 in p.exposure[1:] for p in self.periods)


S1_PERIOD = Period("dAI 2023-2024; outcome 2023-2024", ("change", 2023, 2024), (2023, 2024))

DESIGNS = (
    Design("S1", "primary", "First difference on the 2023-2024 interval (level model differenced): change in log outcome "
           "2023->2024 on change in AI share 2023->2024, country and industry effects", "country+industry", (S1_PERIOD,),
           exposures=("headline", "among_classified") + ITEMS, classes=True),
    Design("P1", "falsification of S1", "S1 exposure change against average annual outcome growth 2016->2019, on the S1 sample",
           "country+industry", (Period("dAI 2023-2024; outcome 2016-2019 (annual average)", ("change", 2023, 2024), (2016, 2019),
                                       annualize=True, also_require=((2023, 2024),)),)),
    Design("S2", "deferred secondary", "S1 exposure change against the next outcome change 2024->2025 (provisional)",
           "country+industry", (Period("dAI 2023-2024; outcome 2024-2025", ("change", 2023, 2024), (2024, 2025)),), estimation=DEFERRED),
    Design("S3", "robustness", "Stacked first differences 2021->2023 and 2023->2024 (outcome changes over the same "
           "intervals, not annualized), country x interval and industry x interval effects", "country*period+industry*period",
           (Period("dAI 2021-2023; outcome 2021-2023", ("change", 2021, 2023), (2021, 2023)), S1_PERIOD),
           exposures=("headline", "among_classified") + STABLE_ITEMS, samples=("main", "no_break")),
    Design("A", "deferred continuity robustness (baseline specification)", "Outcome growth w->w+1 on the AI level of wave w, waves 2021, "
           "2023, 2024; unit and wave effects", "unit+period",
           tuple(Period(f"AI {w}; outcome {w}-{w + 1}", ("level", w), (w, w + 1)) for w in (2021, 2023, 2024)), estimation=DEFERRED),
    Design("A_to2024", "robustness (baseline specification)", "As A, waves 2021 and 2023 only (outcomes to 2024)", "unit+period",
           tuple(Period(f"AI {w}; outcome {w}-{w + 1}", ("level", w), (w, w + 1)) for w in (2021, 2023))),
    Design("A2", "deferred continuity robustness (alternative specification)", "As A with unit, country x wave and industry x wave effects",
           "unit+country*period+industry*period",
           tuple(Period(f"AI {w}; outcome {w}-{w + 1}", ("level", w), (w, w + 1)) for w in (2021, 2023, 2024)), estimation=DEFERRED),
    Design("A2_to2024", "robustness (alternative specification)", "As A2, waves 2021 and 2023 only", "unit+country*period+industry*period",
           tuple(Period(f"AI {w}; outcome {w}-{w + 1}", ("level", w), (w, w + 1)) for w in (2021, 2023))),
    Design("B", "secondary", "Baseline adoption: cumulative outcome change 2021->2024 on the 2021 AI level; country and industry effects",
           "country+industry", (Period("AI 2021; outcome 2021-2024", ("level", 2021), (2021, 2024)),),
           exposures=("headline", "among_classified")),
    Design("B_placebo", "falsification of B", "2021 AI level against the cumulative outcome change 2016->2019, on the B sample",
           "country+industry", (Period("AI 2021; outcome 2016-2019", ("level", 2021), (2016, 2019), also_require=((2021, 2024),)),)),
    Design("B_prime", "principal secondary", "Baseline adoption: outcome change 2023->2024 on the 2023 AI level; country and industry effects",
           "country+industry", (Period("AI 2023; outcome 2023-2024", ("level", 2023), (2023, 2024)),)),
    Design("C", "robustness (alternative specification)", "Long difference 2021->2024: change in log outcome on change in AI share; country and "
           "industry effects", "country+industry", (Period("dAI 2021-2024; outcome 2021-2024", ("change", 2021, 2024), (2021, 2024)),),
           exposures=("headline", "among_classified"), samples=("main", "no_break")),
    Design("T25", "deferred exploratory", "Change 2024->2025 in a technology item worded identically in 2024 and 2025 against "
           "the outcome change 2024->2025 (provisional)", "country+industry",
           (Period("dItem 2024-2025; outcome 2024-2025", ("change", 2024, 2025), (2024, 2025)),),
           exposures=STABLE_ITEMS, samples=("main", "no_break_no_DE"), estimation=DEFERRED),
)


def index_units(rows: list[dict]) -> dict[tuple[str, str], dict[int, dict]]:
    units: dict[tuple[str, str], dict[int, dict]] = defaultdict(dict)
    for row in rows:
        units[(row["country"], row["group"])][row["year"]] = row
    return units


def window_change(years: dict[int, dict], column: str, start: int, end: int) -> float | None:
    """Log change from `start` to `end`: the sum of the one-year changes of every year after `start`; None if any is missing."""
    total = 0.0
    for year in range(start + 1, end + 1):
        value = years.get(year, {}).get(column)
        if value is None:
            return None
        total += value
    return total


def exposure_value(years: dict[int, dict], column: str, spec: tuple) -> float | None:
    if spec[0] == "level":
        return years.get(spec[1], {}).get(column)
    start = years.get(spec[1], {}).get(column)
    end = years.get(spec[2], {}).get(column)
    return None if start is None or end is None else end - start


def crosses_break(years: dict[int, dict], flag_column: str, spec: tuple) -> bool:
    """True if a survey value after the first wave and up to the last wave of an exposure change carries a break flag."""
    if spec[0] == "level":
        return False
    return any("b" in (years.get(w, {}).get(flag_column) or "") for w in AI_WAVES if spec[1] < w <= spec[2])


def observations(units: dict, design: Design, exposure: str, sample: str) -> list[dict]:
    """Estimation sample: exposure present and all four core outcome changes present for the window (the common sample)."""
    column, flag = EXPOSURE_COLUMNS[exposure], FLAG_COLUMNS[exposure]
    out = []
    for (country, industry), years in sorted(units.items()):
        if sample == "no_break_no_DE" and country == "DE":
            continue
        for period in design.periods:
            x = exposure_value(years, column, period.exposure)
            if x is None:
                continue
            if sample in ("no_break", "no_break_no_DE") and crosses_break(years, flag, period.exposure):
                continue
            core = {name: window_change(years, col, *period.window) for name, col in CORE.items()}
            if any(v is None for v in core.values()):
                continue
            if any(window_change(years, col, *w) is None for w in period.also_require for col in CORE.values()):
                continue
            if period.annualize:
                core = {name: v / (period.window[1] - period.window[0]) for name, v in core.items()}
            outcomes = dict(core)
            for name, (a, b) in DERIVED.items():
                outcomes[name] = core[a] - core[b]
            out.append({"country": country, "industry": industry, "period": period.label, "x": x, "y": outcomes})
    return out


def fixed_effects(effects: str, obs: list[dict], extra: list[list[float]] | None = None) -> support.FixedEffects:
    unit = [(o["country"], o["industry"]) for o in obs]
    country_period = [(o["country"], o["period"]) for o in obs]
    industry_period = [(o["industry"], o["period"]) for o in obs]
    factors = {
        "country+industry": [[o["country"] for o in obs], [o["industry"] for o in obs]],
        "country*period+industry*period": [country_period, industry_period],
        "unit+period": [unit, [o["period"] for o in obs]],
        "unit+country*period+industry*period": [unit, country_period, industry_period],
    }[effects]
    matrix = support.dummy_matrix(factors, len(obs))
    if extra:
        matrix = np.hstack([matrix, np.column_stack(extra)])
    return support.FixedEffects(matrix)


def support_flag(row: dict) -> str:
    """"weak" when the pre-specified support rule is met. A result from such a sample is reported with a warning and without claims."""
    if row.get("collinear"):
        return "not identified"
    return "weak" if row["g_star_rho0"] < FLAG_G_STAR or row["max_obs_share"] > FLAG_OBS_SHARE else "not flagged"


def _mde_rows(key: dict, ex: dict, op: dict, outcome: str) -> dict:
    row = dict(key, outcome=outcome, n_obs=ex["n_obs"], n_clusters=ex["n_clusters"], df_t=ex["n_clusters"] - 1)
    if ex["collinear"] or op["y_residual_sd"] is None:
        return row
    moulton = support.moulton_factor(ex.get("block_index"), op["icc_block"])
    base = max(1.0, moulton) if moulton is not None else 1.0
    row["moulton_factor"] = moulton
    df = ex["n_clusters"] - 1
    for effect in DESIGN_EFFECTS:
        tag = f"d{effect:g}"
        se = support.predicted_se(op["y_residual_sd"], ex["x_identifying_ss"], base * effect)
        mde = support.minimum_detectable_effect(se, df)
        row[f"se_{tag}"] = se
        row[f"mde_per_pp_{tag}"] = mde
        row[f"mde_per_10pp_{tag}"] = 10 * mde
        row[f"mde_per_resid_sd_{tag}"] = mde * ex["x_residual_sd"]
        if outcome in LABOUR_OUTCOMES:
            for margin in MARGINS:
                row[f"ni_power_{margin:g}_{tag}"] = support.noninferiority_power(margin, se, df)
    row["basis"] = PLANNING_BASIS
    return row


def diagnose(units: dict) -> tuple[list[dict], list[dict], list[dict]]:
    exposure_rows, outcome_rows, mde_rows = [], [], []
    for design in DESIGNS:
        for sample in design.samples:
            for exposure in design.exposures:
                obs = observations(units, design, exposure, sample)
                key = {"design": design.key, "estimation_status": design.status(exposure), "sample": sample, "exposure": exposure}
                if len(obs) < 3:
                    exposure_rows.append(dict(key, n_obs=len(obs), collinear=True))
                    continue
                effects = fixed_effects(design.effects, obs)
                clusters = [o["country"] for o in obs]
                blocks = [(o["country"], o["period"]) for o in obs]
                ex = support.exposure_support([o["x"] for o in obs], clusters, effects, blocks)
                counts = {"n_units": len({(o["country"], o["industry"]) for o in obs}), "n_industries": len({o["industry"] for o in obs}),
                          "n_periods": len({o["period"] for o in obs})}
                exposure_rows.append(dict(key, support_flag=support_flag(ex), **counts, **ex))
                precision = {}
                for outcome in OUTCOMES:
                    op = support.outcome_precision([o["y"][outcome] for o in obs], effects, blocks)
                    precision[outcome] = op
                    outcome_rows.append(dict(key, outcome=outcome, **op))
                    mde_rows.append(_mde_rows(key, ex, op, outcome))
                if design.classes and exposure == "headline":
                    for name, members in CLASSES.items():
                        inside = [1.0 if o["industry"] in members else 0.0 for o in obs]
                        others = [[o["x"] if o["industry"] in m else 0.0 for o in obs] for k, m in CLASSES.items() if k != name]
                        class_effects = fixed_effects(design.effects, obs, others)
                        x_class = [o["x"] * d for o, d in zip(obs, inside)]
                        class_key = dict(key, exposure=f"headline_class_{name}")
                        cx = support.exposure_support(x_class, clusters, class_effects, blocks)
                        cx["n_obs"] = int(sum(inside))  # observations that carry this class's slope
                        exposure_rows.append(dict(class_key, support_flag=support_flag(cx), n_units=cx["n_obs"], n_industries=len(members), n_periods=1, **{
                            k: v for k, v in cx.items() if k != "x_residual_share"}))
                        for outcome in PRIMARY_OUTCOMES:
                            mde_rows.append(_mde_rows(class_key, dict(cx, n_clusters=ex["n_clusters"]), precision[outcome], outcome))
    return exposure_rows, outcome_rows, mde_rows


def reliability(units: dict) -> list[dict]:
    """Noise bounds for exposure changes from consecutive intervals (exposure values only).

    The bound needs three consecutive waves without a break, so it is estimated on a diagnostic sample that differs from the S1
    sample (two waves and complete outcomes). For the 2021-2023-2024 waves the rows also give the bound for the diagnostic
    units that are in S1 and the share of S1's identifying variation they cover. Outcomes enter only through S1 membership.
    """
    s1 = next(d for d in DESIGNS if d.key == "S1")
    rows = []
    plans = [("headline", (2021, 2023, 2024)), ("among_classified", (2021, 2023, 2024))]
    plans += [(item, (2021, 2023, 2024)) for item in ITEMS]
    plans += [(item, (2023, 2024, 2025)) for item in STABLE_ITEMS]
    for exposure, (w0, w1, w2) in plans:
        column, flag = EXPOSURE_COLUMNS[exposure], FLAG_COLUMNS[exposure]
        changes: dict[tuple[str, str], tuple[float, float]] = {}
        for unit, years in sorted(units.items()):
            if w2 == 2025 and unit[0] == "DE":  # Germany's 2025 unit change is not flagged
                continue
            a = exposure_value(years, column, ("change", w0, w1))
            b = exposure_value(years, column, ("change", w1, w2))
            if a is None or b is None or crosses_break(years, flag, ("change", w0, w2)):
                continue
            changes[unit] = (a, b)
        samples = [("diagnostic sample", changes, {})]
        if w2 == 2024:
            obs = observations(units, s1, exposure, "main")
            resid = fixed_effects(s1.effects, obs).residual([o["x"] for o in obs])
            variation = {(o["country"], o["industry"]): float(r * r) for o, r in zip(obs, resid)}
            shared = {unit: pair for unit, pair in changes.items() if unit in variation}
            coverage = {"n_s1_units": len(variation), "n_s1_units_covered": len(shared),
                        "s1_variation_covered": sum(variation[u] for u in shared) / sum(variation.values())}
            samples = [("diagnostic sample", changes, coverage), ("diagnostic units in S1", shared, coverage)]
        for name, members, coverage in samples:
            first = [pair[0] for pair in members.values()]
            second = [pair[1] for pair in members.values()]
            base = {"exposure": exposure, "waves": f"{w0}-{w1}-{w2}", "sample": name,
                    "excluded": "break-crossing changes" + ("; Germany" if w2 == 2025 else "")}
            rows.append(dict(base, fixed_effects="none", **support.change_reliability(first, second), **coverage))
            effects = support.FixedEffects(support.dummy_matrix([[u[0] for u in members], [u[1] for u in members]], len(members)))
            rows.append(dict(base, fixed_effects="country+industry",
                             **support.change_reliability(effects.residual(first), effects.residual(second)), **coverage))
    return rows


def reliability_sensitivity(mde_rows: list[dict]) -> list[dict]:
    """S1 headline: thresholds, approximate preservation power and underlying minimum detectable associations by reliability."""
    rows = []
    for row in mde_rows:
        if (row["design"], row["sample"], row["exposure"]) != ("S1", "main", "headline"):
            continue
        if row["outcome"] not in PRIMARY_OUTCOMES + ("persons",):
            continue
        for effect in DESIGN_EFFECTS:
            se, mde = row[f"se_d{effect:g}"], row[f"mde_per_pp_d{effect:g}"]
            for value in RELIABILITY_GRID:
                entry = {k: row[k] for k in ("design", "estimation_status", "sample", "exposure", "outcome")}
                entry |= {"design_effect": effect, "assumed_reliability": value, "se_observed": se,
                          "mde_underlying_per_pp": mde / value, "mde_underlying_per_10pp": 10 * mde / value}
                if row["outcome"] in LABOUR_OUTCOMES:
                    for margin in MARGINS:
                        threshold = support.observed_threshold(margin, value)
                        entry[f"threshold_{margin:g}"] = threshold
                        entry[f"power_{margin:g}"] = support.noninferiority_power(-threshold, se, row["df_t"])
                rows.append(entry | {"basis": PLANNING_BASIS + "; conditional on classical measurement error"})
    return rows


def design_table() -> list[dict]:
    return [{"design": d.key, "role": d.role, "estimation_status": d.estimation, "fixed_effects": d.effects, "periods": " | ".join(p.label for p in d.periods),
             "exposures": " ".join(d.exposures), "samples": " ".join(d.samples), "description": d.description} for d in DESIGNS]


def checks(rows: list[dict], exposure_rows: list[dict], version_rows: list[dict]) -> list[dict]:
    out = [{"check": "data version verified (every recorded file matches its SHA-256)", "n_checked": len(version_rows),
            "n_failed": 0, "result": "pass", "detail": version_rows[0]["version_id"]}]
    n_units = len({(r["country"], r["group"]) for r in rows})
    out.append({"check": "main sample is 27 countries x 12 groups x 11 years", "n_checked": len(rows),
                "n_failed": 0 if (len(rows), n_units) == (3564, 324) else 1,
                "result": "pass" if (len(rows), n_units) == (3564, 324) else "fail", "detail": f"{n_units} units"})
    for derived, (a, b) in (("dln_prod_hour", ("dln_gva_real", "dln_hours")), ("dln_prod_person", ("dln_gva_real", "dln_persons")),
                            ("dln_ghg_intensity", ("dln_ghg", "dln_gva_real"))):
        gaps = [abs(r[derived] - (r[a] - r[b])) for r in rows if None not in (r[derived], r[a], r[b])]
        bad = sum(g > 1e-6 for g in gaps)
        out.append({"check": f"{derived} = {a} - {b} (so window changes can be derived from the four core changes)",
                    "n_checked": len(gaps), "n_failed": bad, "result": "pass" if bad == 0 else "fail",
                    "detail": f"largest gap {max(gaps):.1e}"})
    headline = [r for r in exposure_rows if r["exposure"] == "headline" and r["sample"] == "main"]
    collinear = [r["design"] for r in headline if r.get("collinear")]
    out.append({"check": "headline exposure keeps identifying variation under each design's fixed effects", "n_checked": len(headline),
                "n_failed": len(collinear), "result": "pass" if not collinear else "fail", "detail": " ".join(collinear)})
    misfiled = [d.key for d in DESIGNS if (d.estimation == DEFERRED) != d.needs_2025()]
    out.append({"check": "designs needing 2025 outcomes or a 2025 exposure are deferred, and no others", "n_checked": len(DESIGNS),
                "n_failed": len(misfiled), "result": "pass" if not misfiled else "fail",
                "detail": " ".join(misfiled) or "deferred: " + " ".join(d.key for d in DESIGNS if d.estimation == DEFERRED)})
    return out


def _format(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, tuple):
        return " ".join(map(str, value))
    return str(value)


def write_table(path: Path, rows: list[dict]) -> int:
    fields: list[str] = []
    for row in rows:
        fields.extend(k for k in row if k not in fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _format(row.get(k)) for k in fields})
    return len(rows)


def run_design_diagnostics(config: ProjectConfig, version_id: str | None = None) -> dict:
    version_rows = verify_inputs(config, version_id)
    version = version_rows[0]["version_id"]
    rows = load_sample(config, "main")
    units = index_units(rows)
    exposure_rows, outcome_rows, mde_rows = diagnose(units)
    tables = {
        "design_candidates.csv": design_table(),
        "design_exposure_support.csv": exposure_rows,
        "design_outcome_precision.csv": outcome_rows,
        "design_mde.csv": mde_rows,
        "design_exposure_reliability.csv": reliability(units),
        "design_reliability_sensitivity.csv": reliability_sensitivity(mde_rows),
        "design_checks.csv": checks(rows, exposure_rows, version_rows),
    }
    root = config.root
    panel = next(r for r in version_rows if r["item"].endswith(PANEL_FILE))
    common = {"data_version": version, "panel_sha256": panel["sha256"]}
    manifest = []
    for name, table in tables.items():
        path = root / TABLES / name
        n = write_table(path, table)
        manifest.append({"file": (TABLES / name).as_posix(), "rows": n, "sha256": sha256_file(path)} | common)
    write_table(root / MANIFEST, manifest)
    return {"outputs": manifest, "checks": tables["design_checks.csv"], **common}
