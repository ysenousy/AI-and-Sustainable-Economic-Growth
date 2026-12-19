"""AI survey panel: country x survey industry group x wave, kept separate from the annual outcomes.

Shares are published percentages of enterprises (10+ persons employed) in the group. They are
never averaged or aggregated across groups, and absent waves are never filled. Each indicator keeps
its value, Eurostat flag and status: "value", "suppressed" (status only, e.g. confidential or low
reliability) or "not published".
"""

from __future__ import annotations

from collections.abc import Callable

from .crosswalk import Cell, ai_group_status

REFERENCE_PERIOD = "current situation in the survey period (fieldwork in the first months of the wave year)"
RELEASE_TIMING = "weeks 49-51 of the wave year or January of the following year"
# The 2025 composition is documented by Eurostat (Statistics Explained, 2025 data). For 2021-2024 it is
# inferred from the indicator codes published in those waves; the model questionnaires have not been
# checked, so unchanged wording and coverage across 2021-2024 are treated as provisional.
TANY_DEFINITION = {
    "7": "any of the 7 technology codes published in every wave (TTM, TSR, TNLG, TIR, TML, TPA, TAR); inferred from published codes, questionnaire wording and coverage not verified",
    "8": "any of 8 technologies (the 7 plus TPVSG: generating pictures, video, sound), as listed by Eurostat for 2025",
}


def column(code: str) -> str:
    """E_AI_TANY -> ai_tany."""
    return "ai_" + code.removeprefix("E_AI_").lower()


def build_ai_panel(
    get_cell: Callable[[str, str, str, int], Cell | None],
    countries: list[str],
    ai_groups: dict[str, str],  # code -> label
    waves: list[int],
    indicators: list[str],
    seven_technologies: list[str],
    headline: str,
    comparable_waves: list[int],
    grains: dict[str, list[str]],
    no_ai: str | None = None,
) -> list[dict]:
    rows: list[dict] = []
    for geo in countries:
        for code, label in ai_groups.items():
            crosswalk = ai_group_status(code, grains)
            previous: tuple[int, float] | None = None
            for wave in waves:
                row = {
                    "country": geo,
                    "ai_group": code,
                    "ai_group_label": label,
                    "wave": wave,
                    "crosswalk_match": crosswalk["match"],
                    "grains": crosswalk["grains"],
                    "reference_period": REFERENCE_PERIOD,
                    "release_timing": RELEASE_TIMING,
                }
                for indicator in indicators:
                    cell = get_cell(indicator, geo, code, wave)
                    name = column(indicator)
                    row[f"{name}_pct"] = None if cell is None else cell.value
                    row[f"{name}_flag"] = "" if cell is None or not cell.flag else cell.flag
                    row[f"{name}_status"] = "not published" if cell is None else ("value" if cell.value is not None else "suppressed")
                head = row[f"{column(headline)}_pct"]
                comparable = wave in comparable_waves
                row["ai_tany_definition"] = TANY_DEFINITION["7" if comparable else "8"]
                row["ai_tany_provisionally_comparable"] = comparable
                none = row.get(f"{column(no_ai)}_pct") if no_ai else None
                # Enterprises counted in neither share (item non-response or national questionnaire routing);
                # the share among classified enterprises assumes the unclassified resemble the classified.
                row["ai_unclassified_pp"] = None if head is None or none is None else round(100.0 - head - none, 4)
                row["ai_tany_among_classified_pct"] = (
                    None if head is None or none is None or head + none <= 0 else round(100.0 * head / (head + none), 4))
                techs = [row[f"{column(t)}_pct"] for t in seven_technologies]
                row["ai_any7_lower_bound_pct"] = max(techs) if all(t is not None for t in techs) else None
                if head is not None and previous is not None:
                    row["ai_tany_change_pp"] = head - previous[1]
                    row["ai_tany_change_from_wave"] = previous[0]
                    row["ai_tany_change_elapsed_years"] = wave - previous[0]
                    row["ai_tany_change_provisionally_comparable"] = comparable and previous[0] in comparable_waves
                    # Eurostat flags "b" on the first value after a break in series
                    row["ai_tany_change_break_free"] = "b" not in row[f"{column(headline)}_flag"]
                else:
                    row["ai_tany_change_pp"] = None
                    row["ai_tany_change_from_wave"] = None
                    row["ai_tany_change_elapsed_years"] = None
                    row["ai_tany_change_provisionally_comparable"] = None
                    row["ai_tany_change_break_free"] = None
                if head is not None:
                    previous = (wave, head)
                rows.append(row)
    return rows
