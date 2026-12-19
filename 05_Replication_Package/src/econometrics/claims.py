"""Pre-specified claim rules (labour input, joint claim, multiple testing), applied to estimates already computed.

Nothing here estimates anything. The threshold, criterion and tipping-point primitives are defined in `design.support`
(observed_threshold, passes_preservation, tipping_point_from_bound, tipping_point_from_grid); this module applies them and
adds Holm's adjustment, the exhaustive table of labour-input cases and the intersection-union rule.

Inequalities are strict where the rules state them strictly: L > -lambda * margin, bootstrap p < 0.025, Holm p < 0.05. In
particular the CR1 condition fails at the exact CR1 tipping value -L / margin, so the reported tipping point is the smallest
grid value strictly above it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from design import support

FAMILY_LEVEL = 0.05
ONE_SIDED_LEVEL = 0.025
MARGIN = 0.0005
MARGINS = (0.0005, 0.00025, 0.001)  # proposed margin first, then the pre-specified sensitivity margins
RELIABILITIES = (1.0, 0.495, 0.4, 0.3, 0.2, 0.1)
GRID = tuple(k / 100 for k in range(1, 101))

CASE_WORDING = {  # labour-input cases, observed scale
    "a": "meaningful decline associated with adoption",
    "b": "decline; a meaningful size is not excluded",
    "c": "inconclusive: compatible with stability and with a meaningful decline",
    "d": "small decline; meaningful decline excluded on the observed scale (non-inferior)",
    "e": "non-inferior on the observed scale",
    "f": "increase; non-inferior",
}
NON_INFERIOR_CASES = ("d", "e", "f")


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values: sorted ascending, adj_(j) = max over i <= j of min(1, (m - i + 1) p_(i))."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def distinguishable(holm_cr1: float, holm_boot: float) -> bool:
    """Distinguishable from zero: both Holm-adjusted p-values (CR1 and wild bootstrap) below 0.05."""
    return holm_cr1 < FAMILY_LEVEL and holm_boot < FAMILY_LEVEL


def case(lower: float, upper: float, margin: float = MARGIN) -> str:
    """Exhaustive labour-input case from the two-sided 95% CR1 bounds (observed scale)."""
    if lower <= -margin:
        if upper < -margin:
            return "a"
        return "b" if upper < 0 else "c"
    if lower > 0:
        return "f"
    return "d" if upper < 0 else "e"


def case_reading(case_key: str, boot_p_at_margin: float) -> str:
    """Cases d, e and f need the bootstrap condition as well; if CR1 and the bootstrap disagree: not established."""
    if case_key in NON_INFERIOR_CASES and not boot_p_at_margin < ONE_SIDED_LEVEL:
        return "not established: CR1 and the bootstrap disagree"
    return CASE_WORDING[case_key]


def wording(reliability: float, passes: bool) -> str:
    if not passes:
        return "fails at this assumed reliability" if reliability < 1.0 else "fails on the observed scale"
    if reliability == 1.0:
        return "non-inferior on the observed scale"
    return f"passes the sensitivity check assuming lambda = {reliability:g}"


def reliability_rows(lower: float, boot_p: Callable[[float], float], margins: Sequence[float] = MARGINS,
                     reliabilities: Sequence[float] = RELIABILITIES) -> list[dict]:
    """Reliability sensitivity table: for each margin and assumed reliability, the CR1 and bootstrap conditions and the wording.

    `boot_p(null)` is the one-sided ("greater") restricted-bootstrap p-value of H0: b = null.
    """
    rows = []
    for margin in margins:
        for value in reliabilities:
            threshold = support.observed_threshold(margin, value)
            p = boot_p(threshold)
            cr1 = lower > threshold
            passes = support.passes_preservation(lower, p, margin, value)
            rows.append({"margin": margin, "assumed_reliability": value, "threshold": threshold, "lower_bound": lower,
                         "cr1_condition": cr1, "boot_p_greater": p, "boot_condition": p < ONE_SIDED_LEVEL,
                         "passes": passes, "wording": wording(value, passes)})
    return rows


def tipping_point(lower: float, margin: float, boot_p: Callable[[float], float] | None) -> dict:
    """Reliability tipping point on the grid 0.01, ..., 1.00 (same bootstrap draws at every value).

    Returns the unrounded CR1 value max(0, -L / margin); the CR1 grid value (smallest grid value from which every larger one
    satisfies L > -lambda * margin, which is strictly above the CR1 value); the bootstrap grid value; the reported value
    (the larger of the two grid values); and the same quantity computed directly from the full criterion on the grid, which
    must coincide when the bootstrap pass region is an interval.
    """
    cr1_value = support.tipping_point_from_bound(lower, margin)
    cr1_grid, _ = support.tipping_point_from_grid([(g, lower > -g * margin) for g in GRID])
    out = {"margin": margin, "lower_bound": lower, "cr1_value": cr1_value, "cr1_grid": cr1_grid}
    if boot_p is None:
        out |= {"boot_grid": None, "reported": cr1_grid, "monotone": None, "status": (
            "CR1 tipping point only: bootstrap not computable" if cr1_grid is not None else "fails on the observed scale (CR1); no tipping point")}
        return out
    boot = [(g, boot_p(-g * margin) < ONE_SIDED_LEVEL) for g in GRID]
    full = [(g, lower > -g * margin and passes) for g, passes in boot]
    boot_grid, boot_monotone = support.tipping_point_from_grid(boot)
    full_grid, full_monotone = support.tipping_point_from_grid(full)
    reported = None if cr1_grid is None or boot_grid is None else max(cr1_grid, boot_grid)
    if reported != full_grid:
        raise AssertionError("tipping point: the two routes disagree")
    out |= {"boot_grid": boot_grid, "reported": reported, "monotone": full_monotone and boot_monotone,
            "n_grid_passing": sum(p for _, p in full)}
    if reported is None:
        out["status"] = "fails on the observed scale; no tipping point"
    elif reported == GRID[0]:
        out["status"] = "passes down to lambda = 0.01"
    else:
        out["status"] = f"passes for every assumed lambda >= {reported:.2f} on the grid; fails at {reported - 0.01:.2f}"
    if not out["monotone"]:
        out["status"] += "; the pass region is not an interval (conservative value given)"
    if reported is not None:  # the reported value itself must satisfy both strict conditions
        if not (lower > -reported * margin and boot_p(-reported * margin) < ONE_SIDED_LEVEL):
            raise AssertionError("tipping point: the reported value does not satisfy the criterion")
    return out


def joint_claim(productivity: dict, hours_passes: bool, ghg: dict) -> dict:
    """Intersection-union rule for the joint claim in one sample: every component must hold under CR1 and the bootstrap.

    productivity: {"lower": L, "boot_p_greater0": p}; ghg: {"upper": U, "boot_p_less0": p}; hours_passes: the labour-input
    criterion at the assumed reliability (CR1 bound above the threshold and the bootstrap rejecting at it).
    """
    c1 = productivity["lower"] > 0 and productivity["boot_p_greater0"] < ONE_SIDED_LEVEL
    c3 = ghg["upper"] < 0 and ghg["boot_p_less0"] < ONE_SIDED_LEVEL
    failing = [name for name, ok in (("productivity per hour", c1), ("hours", hours_passes), ("GHG", c3)) if not ok]
    return {"productivity_component": c1, "hours_component": hours_passes, "ghg_component": c3, "holds": not failing,
            "failing_components": "; ".join(failing)}
