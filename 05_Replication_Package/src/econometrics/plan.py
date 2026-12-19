"""Which designs and exposures are estimated, and the guard that enforces it before any model is fitted.

The designs are defined in `design.run.DESIGNS`. A design is "deferred" when it needs 2025 outcomes or a 2025 exposure
(S2, A, A2, T25): 2025 national and emissions accounts were provisional or incomplete when the data were retrieved, so these
designs are documented in the support diagnostics but never estimated. The technology item TAR (autonomous robots) is not
estimated because one observation carries 26% of its identifying variation. `require_estimable` refuses all of these, and
every 2025 row is removed before samples are built (`run.units_to_2024`).
"""

from __future__ import annotations

from pathlib import Path

from design import run as design_run

LAST_YEAR = 2024


class IneligibleSpecification(Exception):
    pass


def plan_eligibility(root: Path | None = None) -> dict[str, list[str]]:
    """Eligible and deferred designs and the exposures that are not estimated, as coded in `design.run`."""
    return {
        "eligible": [d.key for d in design_run.DESIGNS if d.estimation == design_run.ELIGIBLE],
        "deferred": [d.key for d in design_run.DESIGNS if d.estimation == design_run.DEFERRED],
        "not_estimated_exposures": list(design_run.NOT_ESTIMATED_EXPOSURES),
    }


def design(key: str) -> design_run.Design:
    return next(d for d in design_run.DESIGNS if d.key == key)


def require_estimable(spec: design_run.Design, exposure: str, eligibility: dict[str, list[str]]) -> None:
    """Raise IneligibleSpecification unless this design and exposure are estimated."""
    if spec.key in eligibility["deferred"] or spec.estimation == design_run.DEFERRED:
        raise IneligibleSpecification(f"{spec.key} is deferred: it needs 2025 outcomes or a 2025 exposure")
    if spec.key not in eligibility["eligible"] or spec.estimation != design_run.ELIGIBLE:
        raise IneligibleSpecification(f"{spec.key} is not an estimated design")
    if spec.needs_2025() or any(p.window[1] > LAST_YEAR or max(p.exposure[1:]) > LAST_YEAR for p in spec.periods):
        raise IneligibleSpecification(f"{spec.key} needs 2025 outcomes or a 2025 exposure")
    if exposure in eligibility["not_estimated_exposures"] or spec.status(exposure) != design_run.ELIGIBLE:
        raise IneligibleSpecification(f"exposure {exposure} is not estimated (weak support)")
    if exposure not in spec.exposures:
        raise IneligibleSpecification(f"exposure {exposure} is not used with {spec.key}")
