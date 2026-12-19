"""Arithmetic of the two-factor decomposition C = (C/Y) * Y.

C is total GHG in tonnes CO2e and Y real GVA. For one unit between two years,

    dln C = dln Y + dln(C/Y)                                    (exact, in log points)
    C1 - C0 = L(C1, C0) dln Y + L(C1, C0) dln(C/Y)              (additive LMDI, exact)

where L is the logarithmic mean. The first term is the scale (output) contribution, the second the intensity contribution.
Both are accounting terms: they describe how a change adds up, not why it happened. Missing or non-positive endpoints are
refused (DecompositionError), never shifted or replaced.
"""

from __future__ import annotations

import math
import re

SERIES_THRESHOLD = 1e-6  # below this |a/b - 1| the logarithmic mean uses its series expansion
TOLERANCE = 1e-9  # reconstruction tolerance, relative to the larger endpoint level


class DecompositionError(ValueError):
    """An endpoint is missing, non-finite or not positive, or a contribution does not reconstruct the change."""


def _positive(value, name: str) -> float:
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise DecompositionError(f"{name} must be a finite positive number, got {value!r}")
    return float(value)


def log_mean(a: float, b: float) -> float:
    """Logarithmic mean L(a, b) = (a - b) / (ln a - ln b), with L(a, a) = a; a and b must be positive.

    Computed as (a - b) / log1p((a - b) / b). For |a/b - 1| < 1e-6 it uses the series
    b (1 + d/2 - d^2/12 + d^3/24), d = a/b - 1, whose truncation error is of order d^4 (below 1e-24 relative).
    """
    a, b = _positive(a, "a"), _positive(b, "b")
    d = (a - b) / b
    if abs(d) < SERIES_THRESHOLD:
        return b * (1.0 + d / 2.0 - d * d / 12.0 + d ** 3 / 24.0)
    return (a - b) / math.log1p(d)


def two_factor(c0: float, c1: float, dln_y: float) -> dict:
    """Scale and intensity contributions to C1 - C0 (tonnes) given the log change of real GVA; checks reconstruction."""
    c0, c1 = _positive(c0, "C0"), _positive(c1, "C1")
    if dln_y is None or not math.isfinite(dln_y):
        raise DecompositionError(f"the real GVA log change must be finite, got {dln_y!r}")
    dln_c = math.log1p((c1 - c0) / c0)
    dln_i = dln_c - dln_y
    weight = log_mean(c1, c0)
    scale, intensity = weight * dln_y, weight * dln_i
    change = c1 - c0
    residual = scale + intensity - change
    if abs(residual) > TOLERANCE * max(c0, c1):
        raise DecompositionError(f"contributions do not reconstruct the change: residual {residual!r} t")
    return {"dln_ghg": dln_c, "dln_gva_real": dln_y, "dln_ghg_intensity": dln_i, "log_mean_weight_t": weight,
            "change_t": change, "scale_t": scale, "intensity_t": intensity, "residual_t": residual}


# NACE Rev. 2 divisions of the sections that appear whole in the 12 industry groups.
SECTION_DIVISIONS = {"D": (35,), "E": (36, 37, 38, 39), "F": (41, 42, 43), "G": (45, 46, 47), "H": (49, 50, 51, 52, 53),
                     "I": (55, 56), "J": (58, 59, 60, 61, 62, 63), "M": (69, 70, 71, 72, 73, 74, 75),
                     "N": (77, 78, 79, 80, 81, 82), "C": tuple(range(10, 34))}


def divisions(codes: str) -> frozenset[str]:
    """NACE divisions covered by a code string such as 'C10-C12+C13-C15+C16-C18', 'C29_C30', 'D+E' or 'D_E'."""
    if not codes:
        raise DecompositionError("no NACE codes")
    out: set[str] = set()
    for token in codes.split("+"):
        token = token.strip()
        if m := re.fullmatch(r"([A-U])(\d\d)", token):
            out.add(f"{m[1]}{m[2]}")
        elif m := re.fullmatch(r"([A-U])(\d\d)[-_]([A-U])?(\d\d)", token):
            if m[3] and m[3] != m[1]:
                raise DecompositionError(f"range across sections: {token}")
            first, last = int(m[2]), int(m[4])
            if last < first:
                raise DecompositionError(f"descending range: {token}")
            out.update(f"{m[1]}{d:02d}" for d in range(first, last + 1))
        elif m := re.fullmatch(r"([A-U])(?:_([A-U]))?", token):
            for section in filter(None, (m[1], m[2])):
                if section not in SECTION_DIVISIONS:
                    raise DecompositionError(f"section {section} is not mapped to divisions")
                out.update(f"{section}{d:02d}" for d in SECTION_DIVISIONS[section])
        else:
            raise DecompositionError(f"unrecognised NACE code: {token}")
    return frozenset(out)


# Decoupling classes: g = dln real GVA, e = dln GHG, i = e - g, near zero = |.| <= tau.
DECOUPLING = {
    "abs_falling": ("absolute", "absolute decoupling: output up, emissions down"),
    "abs_stable": ("absolute", "absolute decoupling: output up, emissions stable"),
    "relative": ("relative", "relative decoupling: output and emissions up, intensity down"),
    "none": ("none", "no decoupling: output and emissions up, intensity not down"),
    "flat_down": ("output not growing", "output stable, emissions down"),
    "flat_stable": ("output not growing", "output stable, emissions stable"),
    "flat_up": ("output not growing", "output stable, emissions up"),
    "fall_int_down": ("output not growing", "output down, intensity down"),
    "fall_int_not_down": ("output not growing", "output down, intensity not down"),
}


def decoupling_class(g: float, e: float, tau: float) -> str:
    """One of the nine exhaustive, mutually exclusive classes of DECOUPLING."""
    i = e - g
    if g > tau:
        if e < -tau:
            return "abs_falling"
        if e <= tau:
            return "abs_stable"
        return "relative" if i < -tau else "none"
    if g >= -tau:
        return "flat_down" if e < -tau else "flat_stable" if e <= tau else "flat_up"
    return "fall_int_down" if i < -tau else "fall_int_not_down"
