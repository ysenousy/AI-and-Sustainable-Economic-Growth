"""Validation checks, coverage, attrition and feasibility tables for the analysis panel.

Everything here counts availability or checks arithmetic. No AI measure is related to any outcome
value: outcomes enter only as "available or not" (and, in the large-change review, on their own).
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable

from .crosswalk import DECOMPOSITIONS, Cell, resolve
from .outcomes import ADDITIVE, ESTIMATE_FLAGS
from .panel import Sample

CORE_CHANGES = ("dln_gva_real", "dln_hours", "dln_persons", "dln_ghg")
OUTCOME_CHANGES = (*CORE_CHANGES, "dln_prod_hour", "dln_prod_person", "dln_ghg_intensity")
ALIGNMENTS = {"pre": -1, "contemporaneous": 0, "lead1": 1, "lead2": 2, "lead3": 3, "lead4": 4}
ADDITIVITY_TOLERANCE = 0.005  # relative; components are rounded, so tiny differences are expected
CHAIN_TOLERANCE = 0.001  # log points
AI_TOLERANCE = 0.1  # percentage points; shares are published with two decimals


def _pct(n: int, d: int) -> float | None:
    return None if d == 0 else round(100.0 * n / d, 2)


def decimals(value: float) -> int:
    """Decimal places of a published value as Eurostat sent it (trailing zeros are not transmitted)."""
    text = repr(float(value))
    if "e" in text or "E" in text:
        return 0
    return len(text.partition(".")[2].rstrip("0"))


def series_precision(cells: dict) -> dict[tuple[str, str], int]:
    """Typical (modal) decimal places per (series, country): the rounding unit of that country's series.
    The mode is robust to the few values a country publishes with an extra decimal and to values whose
    last digit is zero (sent without it). Used only to bound rounding error in the arithmetic checks."""
    counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for (series, geo, _code, _year), cell in cells.items():
        if cell.value is not None:
            counts[(series, geo)][decimals(cell.value)] += 1
    return {key: max(c.items(), key=lambda kv: (kv[1], kv[0]))[0] for key, c in counts.items()}


def _half_unit(precision: dict[tuple[str, str], int], series: str, geo: str) -> float:
    return 0.5 * 10.0 ** -precision.get((series, geo), 0)


# --- Validation checks on real data ------------------------------------------------------------


def additivity_checks(get_cell: Callable[[str, str, str, int], Cell | None], countries: list[str], years: list[int],
                      precision: dict[tuple[str, str], int]):
    """Published parent versus the sum of its published (or exactly resolved) parts, additive series.

    A difference passes if it is within ADDITIVITY_TOLERANCE (relative) or within the rounding bound:
    half a rounding unit of the country's series for the parent and for every published cell summed."""
    results, worst_cases = [], []
    for series in ADDITIVE:
        diffs = []
        for geo in countries:
            half = _half_unit(precision, series, geo)
            for year in years:
                get = lambda code, s=series, g=geo, y=year: get_cell(s, g, code, y)  # noqa: E731
                for parent, alternatives in DECOMPOSITIONS.items():
                    cell = get(parent)
                    if cell is None or cell.value is None:
                        continue
                    for parts in alternatives:
                        resolved = [resolve(get, p, (parent,)) for p in parts]
                        if any(r.value is None for r in resolved):
                            continue
                        total = sum(r.value for r in resolved)
                        absolute = abs(total - cell.value)
                        rel = absolute / abs(cell.value) if cell.value else (0.0 if total == 0 else math.inf)
                        bound = half * (1 + sum(len(r.components) for r in resolved))
                        diffs.append((rel, geo, parent, year, cell.value, total, absolute, bound))
        outside = [d for d in diffs if d[0] > ADDITIVITY_TOLERANCE]
        beyond = [d for d in outside if d[6] > d[7] + 1e-9]
        worst = max(beyond or outside or diffs, default=None)
        results.append({
            "check": "additivity_parent_equals_parts",
            "scope": series,
            "n_checked": len(diffs),
            "n_outside_tolerance": len(beyond),
            "tolerance": f"relative difference <= {ADDITIVITY_TOLERANCE} or absolute difference within the rounding bound",
            "max_value": None if worst is None else round(worst[0], 6),
            "detail": "" if worst is None else (
                f"{len(outside)} beyond the relative tolerance, {len(outside) - len(beyond)} of them within rounding; "
                f"largest {'beyond rounding' if beyond else 'difference'}: {worst[1]} {worst[2]} {worst[3]} published {worst[4]} vs parts {round(worst[5], 3)}"),
            "result": "pass" if diffs and not beyond else ("review" if diffs else "not checked"),
        })
        worst_cases += [
            {"series": series, "country": d[1], "parent": d[2], "year": d[3], "published": d[4], "sum_of_parts": round(d[5], 6),
             "relative_difference": round(d[0], 6), "absolute_difference": round(d[6], 6), "rounding_bound": round(d[7], 6),
             "within_rounding": d[6] <= d[7] + 1e-9}
            for d in sorted(outside, reverse=True)
        ]
    return results, worst_cases


CHAIN_INPUTS = (("gva_clv20", 0), ("gva_clv20", -1), ("gva_pyp", 0), ("gva_cp", -1))


def chain_link_check(get_cell, countries, codes, years, precision: dict[tuple[str, str], int]):
    """Published CLV growth versus previous-year prices over current prices of the year before (the
    annual-overlap identity used to chain groups without published volumes). A difference passes if it
    is within CHAIN_TOLERANCE or within the rounding bound: the sum over the four inputs of half a
    rounding unit divided by the value (first-order bound on the log error)."""
    diffs = []
    for geo in countries:
        for code in codes:
            for y in years[1:]:
                cells = [get_cell(s, geo, code, y + lag) for s, lag in CHAIN_INPUTS]
                if any(c is None or c.value is None or c.value <= 0 for c in cells):
                    continue
                clv, clv_prev, pyp, cp_prev = (c.value for c in cells)
                gap = abs(math.log(clv / clv_prev) - math.log(pyp / cp_prev))
                bound = sum(_half_unit(precision, s, geo) / c.value for (s, _), c in zip(CHAIN_INPUTS, cells))
                diffs.append((gap, geo, code, y, bound, clv_prev, clv, cp_prev, pyp))
    outside = [d for d in diffs if d[0] > CHAIN_TOLERANCE]
    beyond = sorted((d for d in outside if d[0] > d[4]), reverse=True)
    worst = beyond[0] if beyond else max(diffs, default=None)
    review = [{"country": d[1], "code": d[2], "year": d[3], "log_gap": round(d[0], 6), "rounding_bound": round(d[4], 6),
               "within_rounding": d[0] <= d[4], "clv20_previous": d[5], "clv20": d[6], "cp_previous": d[7], "pyp": d[8]}
              for d in sorted(outside, reverse=True)]
    return {
        "check": "chain_link_growth_equals_pyp_over_cp",
        "scope": "B1G, all published industry codes",
        "n_checked": len(diffs),
        "n_outside_tolerance": len(beyond),
        "tolerance": f"absolute log difference <= {CHAIN_TOLERANCE} or within the rounding bound",
        "max_value": None if worst is None else round(worst[0], 6),
        "detail": "" if worst is None else (
            f"{len(outside)} beyond {CHAIN_TOLERANCE}, {len(outside) - len(beyond)} of them within rounding; beyond rounding: "
            + (", ".join(f"{d[1]} {d[2]} {d[3]}" for d in beyond[:10]) or "none")),
        "result": "pass" if diffs and not beyond else ("review" if diffs else "not checked"),
    }, review


def ghg_unit_check(get_cell, countries, codes, years):
    diffs = []
    for geo in countries:
        for code in codes:
            for y in years:
                t, ths = get_cell("ghg", geo, code, y), get_cell("ghg_ths_t", geo, code, y)
                if t is None or ths is None or t.value is None or ths.value is None or ths.value == 0:
                    continue
                diffs.append(abs(t.value - 1000.0 * ths.value) / abs(1000.0 * ths.value))
    n_bad = sum(1 for d in diffs if d > 0.001)
    return {
        "check": "ghg_tonnes_equal_1000_x_thousand_tonnes",
        "scope": "GHG, all industry codes",
        "n_checked": len(diffs),
        "n_outside_tolerance": n_bad,
        "tolerance": "relative difference <= 0.001",
        "max_value": round(max(diffs, default=0.0), 6),
        "detail": "",
        "result": "pass" if diffs and n_bad == 0 else "review",
    }


UNCLASSIFIED_NOTABLE = 1.0  # percentage points


def ai_consistency_checks(ai_rows, headline_col, none_col, tech_cols, new_tech_cols):
    """Exposure-only internal checks: 'any' >= each single technology; 'any' + 'none' <= 100; and how
    many enterprises are counted in neither share (the unclassified remainder)."""
    any_ge_tech = any_ge_tech_bad = sum_checked = over_100 = new_ok = new_bad = 0
    excess, gaps = [], []
    for row in ai_rows:
        head = row[headline_col]
        if head is None:
            continue
        for col in tech_cols:
            if row[col] is not None:
                any_ge_tech += 1
                any_ge_tech_bad += row[col] > head + AI_TOLERANCE
        for col in new_tech_cols:
            if row[col] is not None:
                new_ok += 1
                new_bad += row[col] > head + AI_TOLERANCE
        if row[none_col] is not None:
            sum_checked += 1
            gap = 100.0 - head - row[none_col]
            gaps.append((gap, row["country"], row["ai_group"], row["wave"]))
            if gap < -AI_TOLERANCE:
                over_100 += 1
                excess.append((-gap, row["country"], row["ai_group"], row["wave"]))
    base = {"tolerance": f"{AI_TOLERANCE} percentage points", "max_value": None, "detail": ""}
    worst_excess = max(excess, default=None)
    worst_gap = max(gaps, default=None)
    n_notable = sum(1 for g in gaps if g[0] > UNCLASSIFIED_NOTABLE)
    return [
        {"check": "ai_any_at_least_each_technology", "scope": "7 technologies in all waves", "n_checked": any_ge_tech, "n_outside_tolerance": any_ge_tech_bad, **base,
         "result": "pass" if any_ge_tech_bad == 0 else "review"},
        {"check": "ai_any_plus_none_at_most_100", "scope": "headline and 'no AI' shares", "n_checked": sum_checked, "n_outside_tolerance": over_100, **base,
         "max_value": None if worst_excess is None else round(worst_excess[0], 2),
         "detail": "" if worst_excess is None else "excess over 100: " + ", ".join(f"{c} {g} {w} ({round(e, 2)})" for e, c, g, w in sorted(excess, reverse=True)),
         "result": "pass" if over_100 == 0 else "review"},
        {"check": "ai_unclassified_share", "scope": "100 - headline - 'no AI': enterprises counted in neither share", "n_checked": sum_checked,
         "n_outside_tolerance": n_notable, "tolerance": f"descriptive; count of rows above {UNCLASSIFIED_NOTABLE} pp",
         "max_value": None if worst_gap is None else round(worst_gap[0], 2),
         "detail": "" if worst_gap is None else f"largest: {worst_gap[1]} {worst_gap[2]} {worst_gap[3]}; see ai_unclassified_by_country_wave.csv",
         "result": "review" if n_notable else "pass"},
        {"check": "ai_any_at_least_new_technology", "scope": "E_AI_TPVSG (2025 only)", "n_checked": new_ok, "n_outside_tolerance": new_bad, **base,
         "result": "pass" if new_bad == 0 else "review"},
    ]


def ai_unclassified_by_country_wave(ai_rows, grains):
    """Distribution of the unclassified remainder (ai_unclassified_pp) by country and wave, per grain."""
    grouped = defaultdict(list)
    for row in ai_rows:
        if row["ai_unclassified_pp"] is None:
            continue
        for grain, groups in grains.items():
            if row["ai_group"] in groups:
                grouped[(grain, row["country"], row["wave"])].append(row["ai_unclassified_pp"])
    return [{"grain": g, "country": c, "wave": w, "n_groups": len(v), "median_pp": round(statistics.median(v), 2),
             "max_pp": round(max(v), 2), "n_above_1pp": sum(1 for x in v if x > UNCLASSIFIED_NOTABLE)}
            for (g, c, w), v in sorted(grouped.items())]


def nonpositive_check(outcome_rows):
    """Levels must be positive for ratios and log changes; non-positive values are kept and give none."""
    columns = ("gva_cp_meur", "gva_real_clv20_meur", "persons_ths", "hours_ths", "ghg_t")
    checked, units = Counter(), defaultdict(Counter)
    for row in outcome_rows:
        for c in columns:
            if row[c] is not None:
                checked[(row["grain"], c)] += 1
                if row[c] <= 0:
                    units[(row["grain"], c)][f"{row['country']} {row['group']}"] += 1
    out = []
    for grain, c in sorted(checked, key=lambda k: (k[0], columns.index(k[1]))):
        bad = units[(grain, c)]
        out.append({
            "check": "positive_levels_for_ratios_and_logs", "scope": f"{grain} grain: {c}", "n_checked": checked[(grain, c)],
            "n_outside_tolerance": sum(bad.values()), "tolerance": "value > 0", "max_value": None,
            "detail": ("non-positive (kept; no ratio or log change): " + ", ".join(f"{u} ({n} years)" for u, n in sorted(bad.items()))) if bad else "",
            "result": "pass" if not bad else "review",
        })
    return out


def large_changes(outcome_rows, threshold):
    """Outcome-only review list: one-year log changes beyond the threshold (kept, never removed)."""
    out = []
    for row in outcome_rows:
        for var in OUTCOME_CHANGES:
            value = row[var]
            if value is not None and abs(value) > threshold:
                flags = row.get(f"{var}_flags", "")
                out.append({"grain": row["grain"], "country": row["country"], "group": row["group"], "year": row["year"],
                            "variable": var, "log_change": round(value, 6), "flags": flags})
    return out


# --- Coverage -------------------------------------------------------------------------------------


OUTCOME_LEVELS = {"gva_real": "gva_real_clv20_meur", "persons": "persons_ths", "hours": "hours_ths", "ghg": "ghg_t"}
SOURCE_COLUMN = {"gva_real": "gva_cp_source", "persons": "persons_source", "hours": "hours_source", "ghg": "ghg_source"}


def outcome_coverage_by_unit(outcome_rows):
    grouped = defaultdict(list)
    for row in outcome_rows:
        grouped[(row["grain"], row["country"], row["group"])].append(row)
    out = []
    for (grain, country, group), rows in sorted(grouped.items()):
        rows.sort(key=lambda r: r["year"])
        for name, col in OUTCOME_LEVELS.items():
            have = [r["year"] for r in rows if r[col] is not None]
            sources = Counter(r[SOURCE_COLUMN[name]].split(":")[0] for r in rows)
            out.append({
                "grain": grain, "country": country, "group": group, "variable": name,
                "n_years_with_value": len(have), "years_missing": " ".join(str(r["year"]) for r in rows if r[col] is None),
                "n_published": sources.get("published", 0), "n_from_components": sources.get("components", 0),
                "missing_reasons": " | ".join(sorted({r[SOURCE_COLUMN[name]] for r in rows if r[col] is None and r[SOURCE_COLUMN[name]].startswith("missing")})),
                "gva_real_method": rows[0]["gva_real_method"] if name == "gva_real" else "",
            })
        for var in OUTCOME_CHANGES:
            have = [r["year"] for r in rows if r[var] is not None]
            out.append({
                "grain": grain, "country": country, "group": group, "variable": var,
                "n_years_with_value": len(have), "years_missing": " ".join(str(r["year"]) for r in rows if r[var] is None and r["year"] > rows[0]["year"]),
                "n_published": "", "n_from_components": "", "missing_reasons": "", "gva_real_method": "",
            })
    return out


def outcome_coverage_by_year(outcome_rows):
    grid = defaultdict(lambda: [0, 0, set()])
    for row in outcome_rows:
        for var in (*OUTCOME_LEVELS.values(), *OUTCOME_CHANGES):
            cell = grid[(row["grain"], row["year"], var)]
            cell[1] += 1
            if row[var] is not None:
                cell[0] += 1
                cell[2].add(row["country"])
    return [{"grain": g, "year": y, "variable": v, "n_units_with_value": n, "n_units": total, "n_countries_with_value": len(cs)}
            for (g, y, v), (n, total, cs) in sorted(grid.items())]


def ai_coverage(ai_rows, indicators_cols, grains):
    by_unit, by_wave = [], defaultdict(Counter)
    grouped = defaultdict(list)
    for row in ai_rows:
        grouped[(row["country"], row["ai_group"])].append(row)
    for (country, group), rows in sorted(grouped.items()):
        rows.sort(key=lambda r: r["wave"])
        for col in indicators_cols:
            status = {r["wave"]: r[f"{col}_status"] for r in rows}
            by_unit.append({
                "country": country, "ai_group": group, "indicator": col, "grains": rows[0]["grains"],
                "waves_with_value": " ".join(str(w) for w, s in status.items() if s == "value"),
                "waves_suppressed": " ".join(f"{w}({r[f'{col}_flag']})" for r in rows for w in [r["wave"]] if status[w] == "suppressed"),
                "waves_not_published": " ".join(str(w) for w, s in status.items() if s == "not published"),
            })
    for row in ai_rows:
        scopes = ["all survey groups"] + [f"{g} grain" for g, groups in grains.items() if row["ai_group"] in groups]
        for col in indicators_cols:
            for scope in scopes:
                by_wave[(scope, row["wave"], col)][row[f"{col}_status"]] += 1
                if row[f"{col}_status"] == "value":
                    by_wave[(scope, row["wave"], col)][("country", row["country"])] += 1
    by_wave_rows = []
    for (scope, wave, col), c in sorted(by_wave.items()):
        by_wave_rows.append({"scope": scope, "wave": wave, "indicator": col, "n_value": c["value"], "n_suppressed": c["suppressed"],
                             "n_not_published": c["not published"], "n_countries_with_value": sum(1 for k in c if isinstance(k, tuple))})
    return by_unit, by_wave_rows


# --- Samples, attrition and feasibility -----------------------------------------------------------


def _sample_index(panel_rows, sample: Sample):
    return {(r["country"], r["group"], r["year"]): r for r in panel_rows if sample.includes_unit(r["grain"], r["country"], r["group"])}


def _units(index):
    return sorted({(c, g) for (c, g, _) in index})


def _outcome_year_ok(year: int, sample: Sample, years: list[int]) -> str:
    if year < years[0] + 1:
        return "before outcome history (first change is %d)" % (years[0] + 1)
    if year > (sample.max_outcome_year or years[-1]):
        return "not yet published" if year > years[-1] else "excluded by sample"
    return ""


def _estimated(row) -> bool:
    return any(flag in ESTIMATE_FLAGS for var in CORE_CHANGES for flag in (row.get(f"{var}_flags") or "").split(";") if flag)


def feasibility(panel_rows, samples: list[Sample], waves: list[int], years: list[int], comparable_waves: list[int], headline_col: str):
    matrix, attrition, structure = [], [], []
    for sample in samples:
        index = _sample_index(panel_rows, sample)
        units = _units(index)
        ai_at = {(c, g, w): index[(c, g, w)][headline_col] for (c, g) in units for w in waves}
        for wave in waves:
            with_ai = [(c, g) for (c, g) in units if ai_at[(c, g, wave)] is not None]
            for alignment, offset in ALIGNMENTS.items():
                year = wave + offset
                note = _outcome_year_ok(year, sample, years)
                rows = [index[(c, g, year)] for (c, g) in with_ai] if not note else []
                joint = [r for r in rows if all(r[v] is not None for v in CORE_CHANGES)]
                per_country = Counter(r["country"] for r in joint)
                per_group = Counter(r["group"] for r in joint)
                record = {
                    "sample": sample.name, "wave": wave, "headline_provisionally_comparable": wave in comparable_waves, "alignment": alignment,
                    "outcome_year": year, "outcome_change": f"{year - 1}->{year}", "note": note,
                    "n_units": len(units), "n_with_ai": len(with_ai),
                }
                for var in OUTCOME_CHANGES:
                    record[f"n_ai_and_{var}"] = sum(1 for r in rows if r[var] is not None)
                record.update({
                    "n_ai_and_all_core": len(joint),
                    "n_countries_all_core": len(per_country),
                    "n_groups_all_core": len(per_group),
                    "n_countries_with_2plus_groups": sum(1 for n in per_country.values() if n >= 2),
                    "n_groups_with_2plus_countries": sum(1 for n in per_group.values() if n >= 2),
                    "n_all_core_with_estimated_inputs": sum(1 for r in joint if _estimated(r)),
                    "n_ai_and_prod_person_without_hours": sum(1 for r in rows if r["dln_prod_person"] is not None and r["dln_hours"] is None),
                })
                matrix.append(record)

            # Attrition for the contemporaneous alignment, overall and by country and group
            year = wave
            if _outcome_year_ok(year, sample, years):
                continue
            stages = [("units in sample", lambda c, g: True),
                      ("AI headline value", lambda c, g: ai_at[(c, g, wave)] is not None)]
            for var in CORE_CHANGES:
                stages.append((f"+ {var}", lambda c, g, v=var: index[(c, g, year)][v] is not None))
            for breakdown in ("all", "country", "group"):
                keys = ["all"] if breakdown == "all" else sorted({u[0] if breakdown == "country" else u[1] for u in units})
                for key in keys:
                    remaining = [u for u in units if breakdown == "all" or (u[0] if breakdown == "country" else u[1]) == key]
                    before = len(remaining)
                    for stage, test in stages:
                        remaining = [u for u in remaining if test(*u)]
                        attrition.append({"sample": sample.name, "wave": wave, "alignment": "contemporaneous", "breakdown": breakdown,
                                          "key": key, "stage": stage, "n_remaining": len(remaining), "n_lost": before - len(remaining)})
                        before = len(remaining)

        # Panel structure over waves (AI headline and contemporaneous joint availability)
        def joint_at(c, g, w):
            r = index.get((c, g, w))
            return (ai_at[(c, g, w)] is not None and not _outcome_year_ok(w, sample, years)
                    and r is not None and all(r[v] is not None for v in CORE_CHANGES))

        comp = [w for w in waves if w in comparable_waves]
        n_ai_comp = Counter(sum(ai_at[(c, g, w)] is not None for w in comp) for (c, g) in units)
        n_ai_all = Counter(sum(ai_at[(c, g, w)] is not None for w in waves) for (c, g) in units)
        n_joint_comp = Counter(sum(joint_at(c, g, w) for w in comp) for (c, g) in units)
        joint_units = [(c, g) for (c, g) in units if any(joint_at(c, g, w) for w in comp)]
        metrics = [
            ("units (country x group)", len(units)),
            ("countries", len({c for c, _ in units})),
            ("groups", len({g for _, g in units})),
        ]
        metrics += [(f"units with AI headline in {k} of the {len(comp)} provisionally comparable waves", n_ai_comp.get(k, 0)) for k in range(len(comp) + 1)]
        metrics += [(f"units with AI headline in {k} of all {len(waves)} waves", n_ai_all.get(k, 0)) for k in range(len(waves) + 1)]
        metrics += [(f"units with AI and all core contemporaneous changes in {k} of the {len(comp)} provisionally comparable waves", n_joint_comp.get(k, 0)) for k in range(len(comp) + 1)]
        metrics += [
            ("countries (clusters) in the contemporaneous joint sample of the provisionally comparable waves", len({c for c, _ in joint_units})),
            ("groups in the contemporaneous joint sample of the provisionally comparable waves", len({g for _, g in joint_units})),
        ]
        structure += [{"sample": sample.name, "metric": m, "value": v} for m, v in metrics]
    return matrix, attrition, structure


def ai_within_variation(panel_rows, samples, waves, comparable_waves, headline_col):
    """Exposure-only: how much the headline AI share varies within country-group units over waves."""
    out = []
    flag_col = headline_col.removesuffix("_pct") + "_flag"
    for sample in samples:
        index = _sample_index(panel_rows, sample)
        units = _units(index)
        for label, wave_set in (("provisionally comparable waves " + "/".join(map(str, comparable_waves)), list(comparable_waves)),
                                ("all waves incl. 2025 (headline not comparable)", list(waves))):
            series = {u: [(w, index[(*u, w)][headline_col]) for w in wave_set if index[(*u, w)][headline_col] is not None] for u in units}
            series = {u: s for u, s in series.items() if len(s) >= 2}
            values = [v for s in series.values() for _, v in s]
            if len(values) < 2:
                continue
            grand = statistics.fmean(values)
            means = {u: statistics.fmean(v for _, v in s) for u, s in series.items()}
            within_ss = sum((v - means[u]) ** 2 for u, s in series.items() for _, v in s)
            total_ss = sum((v - grand) ** 2 for v in values)
            changes, breaks = defaultdict(list), Counter()
            for u, s in series.items():
                for (w0, v0), (w1, v1) in zip(s, s[1:]):
                    changes[f"{w0}->{w1}"].append(v1 - v0)
                    breaks[f"{w0}->{w1}"] += "b" in (index[(*u, w1)].get(flag_col) or "")
            record = {"sample": sample.name, "waves": label, "pair": "all units (levels)", "n_units": len(series), "n_obs": len(values),
                      "mean_pct": round(grand, 3), "sd_total_pp": round(math.sqrt(total_ss / len(values)), 3),
                      "sd_within_pp": round(math.sqrt(within_ss / len(values)), 3),
                      "within_share_of_variance": round(within_ss / total_ss, 4) if total_ss else None}
            out.append(record)
            for pair, diffs in sorted(changes.items()):
                q = statistics.quantiles(diffs, n=10) if len(diffs) >= 2 else [None] * 9
                out.append({"sample": sample.name, "waves": label, "pair": pair, "n_units": len(diffs), "n_obs": len(diffs),
                            "mean_pct": None, "sd_total_pp": None, "sd_within_pp": None, "within_share_of_variance": None,
                            "change_mean_pp": round(statistics.fmean(diffs), 3),
                            "change_sd_pp": round(statistics.pstdev(diffs), 3),
                            "change_p10_pp": None if q[0] is None else round(q[0], 3),
                            "change_p50_pp": round(statistics.median(diffs), 3),
                            "change_p90_pp": None if q[-1] is None else round(q[-1], 3),
                            "share_abs_change_below_1pp": round(sum(abs(d) < 1 for d in diffs) / len(diffs), 3),
                            "n_crossing_break_in_series": breaks[pair]})
    return out
