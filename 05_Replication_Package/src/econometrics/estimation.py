"""Least squares with fixed effects and cluster-robust variances.

Model: y = X b + D g + e. X holds the regressors whose coefficients are reported (usually the AI exposure alone), D the
nuisance columns: an intercept and indicator columns for the fixed effects, possibly with further controls. D may be
rank-deficient; only its column space matters. By Frisch-Waugh-Lovell, b is the least-squares slope of y~ on X~, where ~
is the residual after projecting on D, and the residuals of the full regression are y~ - X~ b.

Variance estimators, all sandwich forms with bread (X~'X~)^-1:
- CR1, clustered by one factor (the basis for claims): meat sum_g s_g s_g' with s_g = sum over i in g of X~_i e_i, and the factor
  G/(G-1) (N-1)/(N-K). K is the rank of [X D]: every fixed effect counts as a parameter, as when the indicators are explicit
  regressors (e.g. Stata `regress y x i.country i.industry, vce(cluster country)` or statsmodels OLS with dummies).
  Absorbing implementations that drop fixed effects nested in the clusters from K (e.g. reghdfe) report slightly smaller
  standard errors.
- HC1: meat sum_i X~_i X~_i' e_i^2 with the factor N/(N-K).
- Two-way clustering (Cameron, Gelbach and Miller 2011): V_1 + V_2 - V_12, each a CR1 matrix with its own factor
  G_h/(G_h-1) (N-1)/(N-K); V_12 is clustered by the intersection of the two factors.
Critical values: t(G-1) for one-way clustering, t(min(G_1, G_2) - 1) for two-way clustering, t(N-K) for HC1.

Student t probabilities and quantiles come from `design.support` (standard library only), the same functions the design
diagnostics use.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np

from design import support

LEVEL = 0.95


class EstimationError(Exception):
    """The model is not identified: a reported regressor is absorbed by the nuisance columns, or no residual degrees of freedom."""


class Nuisance:
    """Orthonormal basis of the column space of the nuisance matrix D: its rank, residual projection and leverage."""

    def __init__(self, matrix: np.ndarray):
        m = np.asarray(matrix, dtype=float)
        if m.ndim == 1:
            m = m[:, None]
        u, s, _ = np.linalg.svd(m, full_matrices=False)
        tolerance = s.max() * max(m.shape) * np.finfo(float).eps if s.size else 0.0
        self.rank = int((s > tolerance).sum())
        self.n = m.shape[0]
        self.basis = u[:, : self.rank]

    def residual(self, values) -> np.ndarray:
        v = np.asarray(values, dtype=float)
        return v - self.basis @ (self.basis.T @ v)

    def leverage(self) -> np.ndarray:
        return (self.basis**2).sum(axis=1)


def codes(labels: Sequence[Hashable]) -> tuple[np.ndarray, list]:
    """Integer codes of the labels, numbered in sorted order of their string form, and the sorted levels."""
    levels = sorted(set(labels), key=str)
    index = {level: k for k, level in enumerate(levels)}
    return np.array([index[label] for label in labels], dtype=int), levels


def dummies(factors: Sequence[Sequence[Hashable]], n: int, extra: Sequence[Sequence[float]] = ()) -> np.ndarray:
    """Intercept, one indicator column per level of each factor, then any extra control columns."""
    matrix = support.dummy_matrix(factors, n)
    if extra:
        matrix = np.hstack([matrix, np.column_stack([np.asarray(c, dtype=float) for c in extra])])
    return matrix


@dataclass
class Fit:
    names: tuple[str, ...]
    coef: np.ndarray
    bread: np.ndarray
    x_tilde: np.ndarray
    y_tilde: np.ndarray
    resid: np.ndarray
    n: int
    k: int
    nuisance: Nuisance

    @property
    def df_resid(self) -> int:
        return self.n - self.k


def fit(y: Sequence[float], X, nuisance_matrix: np.ndarray, names: Sequence[str] | None = None) -> Fit:
    """Least-squares coefficients on the columns of X after partialling out the nuisance columns."""
    yv = np.asarray(y, dtype=float)
    xm = np.asarray(X, dtype=float)
    if xm.ndim == 1:
        xm = xm[:, None]
    n, p = xm.shape
    if len(yv) != n or np.asarray(nuisance_matrix).shape[0] != n:
        raise ValueError("y, X and the nuisance matrix must have the same number of rows")
    if not (np.isfinite(yv).all() and np.isfinite(xm).all()):
        raise ValueError("y and X must be finite")
    nuisance = Nuisance(nuisance_matrix)
    xt = nuisance.residual(xm)
    yt = nuisance.residual(yv)
    singular = np.linalg.svd(xt, compute_uv=False)
    scale = max(1.0, float(np.sqrt((xm**2).sum(axis=0)).max()))
    if singular.min() <= 1e-10 * scale:
        raise EstimationError("a reported regressor is absorbed by the fixed effects or collinear with another")
    k = nuisance.rank + p
    if k >= n:
        raise EstimationError("no residual degrees of freedom")
    bread = np.linalg.inv(xt.T @ xt)
    coef = bread @ (xt.T @ yt)
    resid = yt - xt @ coef
    names = tuple(names) if names is not None else tuple(f"x{j}" for j in range(p))
    return Fit(names, coef, bread, xt, yt, resid, n, k, nuisance)


def _cluster_scores(f: Fit, labels: Sequence[Hashable]) -> tuple[np.ndarray, int]:
    idx, levels = codes(labels)
    if len(idx) != f.n:
        raise ValueError("one cluster label per observation is required")
    scores = np.zeros((len(levels), f.x_tilde.shape[1]))
    np.add.at(scores, idx, f.x_tilde * f.resid[:, None])
    return scores, len(levels)


def cluster_vcov(f: Fit, labels: Sequence[Hashable]) -> np.ndarray:
    """CR1: G/(G-1) (N-1)/(N-K) (X~'X~)^-1 (sum_g s_g s_g') (X~'X~)^-1."""
    scores, g = _cluster_scores(f, labels)
    if g < 2:
        raise EstimationError("at least two clusters are required")
    factor = g / (g - 1) * (f.n - 1) / (f.n - f.k)
    return factor * f.bread @ (scores.T @ scores) @ f.bread


def hc1_vcov(f: Fit) -> np.ndarray:
    u = f.x_tilde * f.resid[:, None]
    return f.n / (f.n - f.k) * f.bread @ (u.T @ u) @ f.bread


def twoway_vcov(f: Fit, first: Sequence[Hashable], second: Sequence[Hashable]) -> np.ndarray:
    """Cameron-Gelbach-Miller two-way clustering; the result may fail to be positive semi-definite (reported as such)."""
    both = list(zip(first, second))
    return cluster_vcov(f, first) + cluster_vcov(f, second) - cluster_vcov(f, both)


def n_clusters(labels: Sequence[Hashable]) -> int:
    return len(set(labels))


@dataclass(frozen=True)
class Inference:
    estimate: float
    se: float
    df: float
    t: float
    p_two_sided: float
    ci_low: float
    ci_high: float


def inference(estimate: float, variance: float, df: float, level: float = LEVEL) -> Inference:
    """t statistic, two-sided p-value and two-sided confidence interval with t(df) critical values."""
    if not variance > 0:
        nan = float("nan")
        return Inference(estimate, nan, df, nan, nan, nan, nan)
    se = math.sqrt(variance)
    t = estimate / se
    critical = support.t_quantile(1 - (1 - level) / 2, df)
    p = 2.0 * (1.0 - support.t_cdf(abs(t), df))
    return Inference(estimate, se, df, t, max(p, 0.0), estimate - critical * se, estimate + critical * se)


def p_one_sided(estimate: float, se: float, df: float, null: float, alternative: str) -> float:
    """CR1 t-test p-value of the null b = null against the alternative b > null ("greater") or b < null ("less")."""
    t = (estimate - null) / se
    upper = 1.0 - support.t_cdf(t, df)
    return upper if alternative == "greater" else 1.0 - upper


def leave_one_out_change(f: Fit, column: int = 0) -> np.ndarray:
    """Exact change in a coefficient from dropping each observation: -(bread X~_i)_j e_i / (1 - h_i).

    h_i is the leverage of observation i in the full design [X D]. Observations with h_i = 1 (singletons of a fixed effect)
    determine their own fixed effect and cannot move the coefficient; NaN is returned for them.
    """
    h = f.nuisance.leverage() + np.einsum("ij,jk,ik->i", f.x_tilde, f.bread, f.x_tilde)
    with np.errstate(divide="ignore", invalid="ignore"):
        change = -(f.x_tilde @ f.bread)[:, column] * f.resid / (1.0 - h)
    change[h > 1.0 - 1e-10] = np.nan
    return change


def leverage(f: Fit) -> np.ndarray:
    return f.nuisance.leverage() + np.einsum("ij,jk,ik->i", f.x_tilde, f.bread, f.x_tilde)


def wald_test(coef: np.ndarray, vcov: np.ndarray, restrictions: np.ndarray, df: float) -> dict:
    """Wald test of R b = 0 with an F(q, df) reference distribution, q = 1 or 2 (closed forms for both).

    For q = 2, P(F > f) = (1 + 2 f / df)^(-df / 2) exactly; for q = 1, F = t^2 and the t(df) two-sided p-value is used.
    """
    r = np.atleast_2d(np.asarray(restrictions, dtype=float))
    q = r.shape[0]
    diff = r @ coef
    middle = r @ vcov @ r.T
    wald = float(diff @ np.linalg.solve(middle, diff))
    f_stat = wald / q
    if q == 1:
        p = 2.0 * (1.0 - support.t_cdf(math.sqrt(f_stat), df))
    elif q == 2:
        p = (1.0 + 2.0 * f_stat / df) ** (-df / 2.0)
    else:
        raise NotImplementedError("only one or two restrictions are supported")
    return {"wald": wald, "q": q, "df_denominator": df, "f": f_stat, "p": p}
