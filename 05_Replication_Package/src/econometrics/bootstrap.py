"""Wild cluster restricted bootstrap (WCR) for one coefficient.

References: Cameron, Gelbach and Miller (2008); Roodman, MacKinnon, Nielsen and Webb (2019, "fast and wild"); MacKinnon,
Nielsen and Webb (2023).

For H0: b = b0 on the regressor x, with nuisance columns D (the fixed effects and any other regressors):
1. restricted residuals u_r = M_D (y - b0 x), where M_D is the residual projection on D;
2. bootstrap samples y*_b = b0 x + D g_r + u_r * v_{g(i), b}, with one weight v per cluster and replication;
3. t*_b = (b*_b - b0) / se_CR1(b*_b), from the least-squares regression of y*_b on x and D;
4. p-values, counting ties against rejection ("at least as extreme"):
   two-sided (symmetric): share of |t*_b| >= |t|;
   "greater" (alternative b > b0): share of t*_b >= t;
   "less" (alternative b < b0): share of t*_b <= t.
   Here t = (b_hat - b0) / se_CR1(b_hat) is the CR1 t statistic of the original sample.

Because u_r = y~ - b0 x~ is linear in b0, every bootstrap quantity is a linear or quadratic function of b0:
   b*_b - b0 = (N1_b - b0 N2_b) / x~'x~,   sum_g s*_gb^2 = A11_b - 2 b0 A12_b + b0^2 A22_b,
so the same draws serve every null value (the reliability grid) exactly. The CR1 small-sample factor multiplies t and every
t*_b alike and cannot change a p-value; it is kept so that t equals the reported CR1 t statistic.

Draws: numpy.random.default_rng(seed), one row of cluster weights per replication, clusters in sorted order of their labels.
Rademacher: -1 or +1 with probability 1/2. Webb (six-point): -sqrt(3/2), -1, -sqrt(1/2), sqrt(1/2), 1, sqrt(3/2), each with
probability 1/6.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence

import numpy as np

from .estimation import Nuisance, codes

SEED = 20261212
REPLICATIONS = 9999
WEBB_VALUES = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])
ALTERNATIVES = ("two-sided", "greater", "less")
TIE_TOLERANCE = 1e-10


def draws(n_clusters: int, replications: int = REPLICATIONS, kind: str = "rademacher", seed: int = SEED) -> np.ndarray:
    """Cluster weights, shape (replications, n_clusters)."""
    rng = np.random.default_rng(seed)
    if kind == "rademacher":
        return (2 * rng.integers(0, 2, size=(replications, n_clusters)) - 1).astype(float)
    if kind == "webb":
        return WEBB_VALUES[rng.integers(0, 6, size=(replications, n_clusters))]
    raise ValueError(f"unknown weight distribution {kind!r}")


def enumeration(n_clusters: int) -> np.ndarray:
    """All 2^G Rademacher sign vectors (for tests and validation with few clusters)."""
    grid = ((np.arange(2**n_clusters)[:, None] >> np.arange(n_clusters)[None, :]) & 1).astype(float)
    return 2.0 * grid - 1.0


class WildClusterRestricted:
    """WCR bootstrap of the coefficient on x for any null value, with fixed cluster weights."""

    def __init__(self, y: Sequence[float], x: Sequence[float], nuisance: Nuisance, clusters: Sequence[Hashable],
                 weights: np.ndarray):
        idx, levels = codes(clusters)
        g = len(levels)
        weights = np.asarray(weights, dtype=float)
        if weights.ndim != 2 or weights.shape[1] != g:
            raise ValueError(f"weights must have one column per cluster ({g})")
        yt = nuisance.residual(y)
        xt = nuisance.residual(x)
        n = len(yt)
        k = nuisance.rank + 1
        self.n, self.k, self.n_clusters, self.replications = n, k, g, weights.shape[0]
        self.factor = g / (g - 1) * (n - 1) / (n - k)
        xx = float(xt @ xt)
        indicator = np.zeros((g, n))
        indicator[idx, np.arange(n)] = 1.0
        v = weights[:, idx].T  # n x B: each observation carries its cluster's weight
        a1 = yt[:, None] * v
        a2 = xt[:, None] * v
        self.n1 = xt @ a1
        self.n2 = xt @ a2
        e1 = nuisance.residual(a1) - np.outer(xt, self.n1 / xx)
        e2 = nuisance.residual(a2) - np.outer(xt, self.n2 / xx)
        s1 = indicator @ (xt[:, None] * e1)
        s2 = indicator @ (xt[:, None] * e2)
        self.a11 = (s1 * s1).sum(axis=0)
        self.a12 = (s1 * s2).sum(axis=0)
        self.a22 = (s2 * s2).sum(axis=0)
        self.beta = float(xt @ yt) / xx
        scores = indicator @ (xt * (yt - self.beta * xt))
        self.se = math.sqrt(self.factor * float(scores @ scores)) / xx

    def t_observed(self, null: float) -> float:
        return (self.beta - null) / self.se

    def t_boot(self, null: float) -> np.ndarray:
        quadratic = np.maximum(self.a11 - 2.0 * null * self.a12 + null * null * self.a22, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (self.n1 - null * self.n2) / np.sqrt(self.factor * quadratic)

    def p_value(self, null: float, alternative: str = "two-sided") -> float:
        """Share of replications at least as extreme as the observed t.

        A relative tolerance of TIE_TOLERANCE makes exact ties count as extreme even after floating-point rounding (they
        arise for the sign vectors +-1, which reproduce the observed t, and matter only with few clusters or enumeration).
        """
        t = self.t_observed(null)
        tb = self.t_boot(null)
        tol = TIE_TOLERANCE * max(1.0, abs(t))
        if alternative == "two-sided":
            return float(np.mean(np.abs(tb) >= abs(t) - tol))
        if alternative == "greater":
            return float(np.mean(tb >= t - tol))
        if alternative == "less":
            return float(np.mean(tb <= t + tol))
        raise ValueError(f"alternative must be one of {ALTERNATIVES}")
