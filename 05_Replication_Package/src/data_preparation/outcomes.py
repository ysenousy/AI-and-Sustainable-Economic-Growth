"""Annual outcome panel: country x industry group x calendar year, levels and one-year changes.

Additive series (GVA at current and previous-year prices, persons, hours, GHG tonnes) are taken from
the published cell or from an exact sum of components (crosswalk.resolve). Real GVA is:
- "published CLV20": Eurostat's chain-linked volumes (reference year 2020) when the group is itself a
  published code with a value in every year that has current prices; otherwise
- "chained from PYP/CP": volume growth of the group = sum of previous-year-price GVA in year t divided
  by sum of current-price GVA in year t-1 (the annual-overlap method behind Eurostat's chain-linked
  series), chained to a level equal to current-price GVA in the reference year. A chained level carries
  the flags of every input it depends on (reference-year current prices and each intervening link);
  a growth rate carries the flags of its own link only.
Chain-linked levels are never summed. Changes are log differences between consecutive calendar years
(elapsed time one year) and require positive values in both years.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from .crosswalk import Cell, Resolved, resolve

ADDITIVE = ("gva_cp", "gva_pyp", "persons", "hours", "ghg")
ESTIMATE_FLAGS = frozenset({"p", "e", "i"})  # provisional, estimated, imputed by Eurostat


def flags_text(flags) -> str:
    return ";".join(sorted(flags))


def method_text(resolved: Resolved) -> str:
    return resolved.method if resolved.value is not None else f"missing: {resolved.reason}"


def _log_change(now: float | None, before: float | None) -> float | None:
    if now is None or before is None or now <= 0 or before <= 0:
        return None
    return math.log(now / before)


def _real_gva(cp: dict[int, Resolved], pyp: dict[int, Resolved], clv: dict[int, Cell | None], years: list[int], ref_year: int):
    """(method, level by year, log change by year, level flags by year, change flags by year)."""
    cp_years = [y for y in years if cp[y].value is not None]
    published = bool(cp_years) and all(clv[y] is not None and clv[y].value is not None for y in cp_years)
    level: dict[int, float | None] = {y: None for y in years}
    change: dict[int, float | None] = {y: None for y in years}
    level_flags: dict[int, frozenset] = {y: frozenset() for y in years}
    change_flags: dict[int, frozenset] = {y: frozenset() for y in years}
    if published:
        for y in years:
            cell = clv[y]
            if cell is not None and cell.value is not None:
                level[y] = cell.value
                level_flags[y] = frozenset({cell.flag}) if cell.flag else frozenset()
        for y in years[1:]:
            change[y] = _log_change(level[y], level[y - 1])
            if change[y] is not None:
                change_flags[y] = level_flags[y] | level_flags[y - 1]
        return "published CLV20", level, change, level_flags, change_flags

    factor: dict[int, float | None] = {y: None for y in years}
    for y in years[1:]:
        now, before = pyp[y].value, cp[y - 1].value
        if now is not None and before is not None and now > 0 and before > 0:
            factor[y] = now / before
            change[y] = math.log(factor[y])
            change_flags[y] = pyp[y].flags | cp[y - 1].flags
    # A chained level depends on current prices in the reference year and on every annual link between
    # the reference year and its own year, so it carries the flags of all of them. Growth flags stay
    # specific to the two inputs of that year's link.
    if ref_year in level and cp[ref_year].value is not None and cp[ref_year].value > 0:
        level[ref_year] = cp[ref_year].value
        level_flags[ref_year] = cp[ref_year].flags
        for y in (y for y in years if y > ref_year):
            if level[y - 1] is None or factor[y] is None:
                break
            level[y] = level[y - 1] * factor[y]
            level_flags[y] = level_flags[y - 1] | change_flags[y]
        for y in sorted((y for y in years if y < ref_year), reverse=True):
            if level[y + 1] is None or factor[y + 1] is None:
                break
            level[y] = level[y + 1] / factor[y + 1]
            level_flags[y] = level_flags[y + 1] | change_flags[y + 1]
    return "chained from PYP/CP", level, change, level_flags, change_flags


def _ratio(numerator: float | None, denominator: float | None, scale: float = 1.0) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return scale * numerator / denominator


def _diff(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def build_outcomes(
    get_cell: Callable[[str, str, str, int], Cell | None],
    grains: dict[str, list[str]],
    countries: list[str],
    years: list[int],
    ref_year: int,
) -> list[dict]:
    rows: list[dict] = []
    for grain, groups in grains.items():
        for geo in countries:
            for group in groups:
                res = {
                    series: {y: resolve(lambda code, s=series, y=y: get_cell(s, geo, code, y), group) for y in years}
                    for series in ADDITIVE
                }
                clv = {y: get_cell("gva_clv20", geo, group, y) for y in years}
                method, real, d_real, real_flags, d_real_flags = _real_gva(res["gva_cp"], res["gva_pyp"], clv, years, ref_year)
                for y in years:
                    value = {s: res[s][y].value for s in ADDITIVE}
                    prev = {s: res[s][y - 1].value if y - 1 in res[s] else None for s in ADDITIVE}
                    row = {"grain": grain, "country": geo, "group": group, "year": y}
                    for series, unit_name in (("gva_cp", "gva_cp_meur"), ("persons", "persons_ths"), ("hours", "hours_ths"), ("ghg", "ghg_t")):
                        r = res[series][y]
                        row[unit_name] = value[series]
                        row[f"{series}_source"] = method_text(r)
                        row[f"{series}_codes"] = "+".join(r.components)
                        row[f"{series}_flags"] = flags_text(r.flags)
                    row["gva_pyp_meur"] = value["gva_pyp"]
                    row["gva_pyp_flags"] = flags_text(res["gva_pyp"][y].flags)
                    row["gva_real_clv20_meur"] = real[y]
                    row["gva_real_method"] = method
                    row["gva_real_flags"] = flags_text(real_flags[y])
                    row["prod_hour_eur"] = _ratio(real[y], value["hours"], 1000.0)
                    row["prod_person_eur"] = _ratio(real[y], value["persons"], 1000.0)
                    row["ghg_intensity_t_per_meur"] = _ratio(value["ghg"], real[y])
                    row["change_elapsed_years"] = 1 if y - 1 in res["gva_cp"] else None
                    row["dln_gva_real"] = d_real[y]
                    row["dln_gva_real_flags"] = flags_text(d_real_flags[y])
                    for series in ("persons", "hours", "ghg"):
                        d = _log_change(value[series], prev[series])
                        row[f"dln_{series}"] = d
                        both = res[series][y].flags | (res[series][y - 1].flags if y - 1 in res[series] else frozenset())
                        row[f"dln_{series}_flags"] = flags_text(both) if d is not None else ""
                    row["dln_prod_hour"] = _diff(row["dln_gva_real"], row["dln_hours"])
                    row["dln_prod_person"] = _diff(row["dln_gva_real"], row["dln_persons"])
                    row["dln_ghg_intensity"] = _diff(row["dln_ghg"], row["dln_gva_real"])
                    rows.append(row)
    return rows
