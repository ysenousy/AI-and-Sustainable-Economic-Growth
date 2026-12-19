"""Industry crosswalk between the ICT enterprise survey groups and NACE Rev. 2 codes in the
national accounts and air emissions accounts.

Every decomposition below is an exact NACE Rev. 2 identity: the listed codes are non-overlapping
and together cover exactly the parent. They are used only for ADDITIVE series (current prices,
previous-year prices, persons, hours, tonnes of emissions). Chain-linked volumes are never summed;
they are rebuilt from previous-year and current prices (see outcomes.py). AI adoption shares are
never aggregated at all: a survey group is matched to an outcome group only when its boundaries are
exactly those of a NACE code or of one of these sums.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

# parent -> alternative exact decompositions, tried in order
DECOMPOSITIONS: dict[str, tuple[tuple[str, ...], ...]] = {
    "C": (("C10-C12", "C13-C15", "C16-C18", "C19", "C20", "C21", "C22_C23", "C24_C25", "C26", "C27", "C28", "C29_C30", "C31-C33"),),
    "C10-C18": (("C10-C12", "C13-C15", "C16-C18"),),
    "C16-C18": (("C16", "C17", "C18"),),
    "C19-C23": (("C19", "C20", "C21", "C22_C23"),),
    "C22_C23": (("C22", "C23"),),
    "C24_C25": (("C24", "C25"),),
    "C26-C33": (("C26", "C27", "C28", "C29_C30", "C31-C33"),),
    "C27_C28": (("C27", "C28"),),
    "C29_C30": (("C29", "C30"),),
    "C31-C33": (("C31_C32", "C33"),),
    "C-E": (("C", "D", "E"),),
    "C-F": (("C", "D", "E", "F"),),
    "D_E": (("D", "E"),),
    "D": (("D35",),),  # section D consists of division 35 only
    "D35": (("D",),),
    "E": (("E36", "E37-E39"),),
    "G": (("G45", "G46", "G47"),),
    "H": (("H49", "H50", "H51", "H52", "H53"),),
    "J": (("J58-J60", "J61", "J62_J63"),),
    "J58-J60": (("J58", "J59_J60"),),
    "L": (("L68",),),  # section L consists of division 68 only
    "L68": (("L",),),
    "L_M": (("L", "M"),),
    "M": (("M69-M71", "M72", "M73-M75"),),
    "M69-M71": (("M69_M70", "M71"),),
    "M73-M75": (("M73", "M74_M75"),),
    "N": (("N77", "N78", "N79", "N80-N82"),),
    "N77-N82_X_N79": (("N77", "N78", "N80-N82"),),
}

# Survey groups with no exact counterpart in the national accounts or emissions accounts.
UNMATCHED_AI_GROUPS: dict[str, str] = {
    "C10-S951_X_K": "survey total: includes NACE group 95.1 and excludes K; no exact national accounts aggregate",
    "G45-S951_X_K": "survey services total: includes NACE group 95.1; no exact national accounts aggregate",
    "ICT": "ICT sector (NACE groups 26.1-26.4, 26.8, 46.5, 58.2, 61, 62, 63.1, 95.1): not published by industry accounts",
    "I55": "NACE division 55: national accounts publish only I (divisions 55-56)",
    "S951": "NACE group 95.1: national accounts publish only S95 (groups 95.1 and 95.2)",
}

# Survey groups whose boundaries match a target that overlaps the grains (kept for reference only).
OVERLAPPING_AI_GROUPS = frozenset({"C", "C-E", "C-F", "C27_C28", "D", "L", "L_M"})


@dataclass(frozen=True)
class Cell:
    """One published cell: value None means a status-only cell (confidential, low reliability...)."""

    value: float | None
    flag: str | None = None


@dataclass(frozen=True)
class Resolved:
    value: float | None
    flags: frozenset[str]
    method: str  # "published", "components" or "missing"
    components: tuple[str, ...]
    reason: str = ""  # for "missing": why the published cell is unusable


def resolve(get: Callable[[str], Cell | None], code: str, _seen: tuple[str, ...] = ()) -> Resolved:
    """Value of an additive series for `code`: the published cell if it has a value, otherwise the
    sum of an exact decomposition whose parts all resolve. Partial sums are never returned."""
    cell = get(code)
    if cell is not None and cell.value is not None:
        return Resolved(cell.value, frozenset({cell.flag}) if cell.flag else frozenset(), "published", (code,))
    first_failure: list[tuple[str, Resolved]] = []
    for parts in DECOMPOSITIONS.get(code, ()):
        if any(part in _seen or part == code for part in parts):
            continue
        resolved = [resolve(get, part, _seen + (code,)) for part in parts]
        if all(part.value is not None for part in resolved):
            return Resolved(
                sum(part.value for part in resolved),
                frozenset().union(*(part.flags for part in resolved)),
                "components",
                tuple(c for part in resolved for c in part.components),
            )
        if not first_failure:
            first_failure = [(p, r) for p, r in zip(parts, resolved) if r.value is None]
    if cell is None:
        reason = "not published"
    else:
        reason = f"suppressed ({cell.flag})" if cell.flag else "no value"
    if first_failure:  # name the parts that block the exact sum (their own status only)
        reason += "; components incomplete: " + ", ".join(f"{p} {r.reason.split(';')[0]}" for p, r in first_failure)
    return Resolved(None, frozenset({cell.flag}) if cell is not None and cell.flag else frozenset(), "missing", (), reason)


def leaf_components(code: str, _seen: tuple[str, ...] = ()) -> tuple[str, ...]:
    """The first decomposition expanded fully (used for documentation and additivity checks)."""
    for parts in DECOMPOSITIONS.get(code, ()):
        if len(parts) == 1 and (parts[0] in _seen or parts[0] == code):
            continue
        out: list[str] = []
        for part in parts:
            out += leaf_components(part, _seen + (code,)) if part not in _seen else [part]
        return tuple(out)
    return (code,)


def ai_group_status(code: str, grains: dict[str, list[str]]) -> dict[str, str]:
    """Crosswalk record for one survey industry group."""
    in_grains = [name for name, groups in grains.items() if code in groups]
    if code in UNMATCHED_AI_GROUPS:
        return {"match": "no exact match", "target": "", "grains": "", "note": UNMATCHED_AI_GROUPS[code]}
    note = "matched; overlaps the analysis grains (reference only)" if code in OVERLAPPING_AI_GROUPS and not in_grains else "matched"
    return {"match": "exact", "target": code, "grains": " ".join(in_grains), "note": note}
