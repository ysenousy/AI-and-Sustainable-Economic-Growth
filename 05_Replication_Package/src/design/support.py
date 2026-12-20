"""Design-support statistics, computed separately for the exposure and for each outcome.

Nothing in this module combines exposure and outcome values observation by observation. The exposure functions receive
only exposure values, the outcome functions only outcome values; `predicted_se` combines one scalar from each.

Notation. x~ is the exposure after removing the design's fixed effects (Frisch-Waugh-Lovell residual), y~ the outcome
after the same fixed effects. In the estimating equation y = b x + FE + e, the least-squares slope uses only x~, and
its variance under independent homoskedastic errors is s_e^2 / sum(x~^2). s_e is approximated here by the residual SD of
the outcome after the fixed effects, which is at least s_e (adding x can only lower the residual variance), so the
predicted standard errors lean conservative on that count.

Minimum detectable effects and power are approximate planning values. They use a predicted standard error and a central t
distribution, and they do not model the clustered variance estimator or the wild bootstrap used for the claims.

References: Moulton (1990) for the design effect; Carter, Schnepel and Steigerwald (2017) for the effective number of
clusters G*; MacKinnon, Nielsen and Webb (2023) for few and unbalanced clusters.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Hashable, Sequence
from functools import lru_cache

import numpy as np

ABSORBED_TOLERANCE = 1e-9


def dummy_matrix(factors: Sequence[Sequence[Hashable]], n: int) -> np.ndarray:
    """An intercept plus one indicator column per level of each factor. Redundant columns are allowed: ranks are computed."""
    columns = [np.ones((n, 1))]
    for factor in factors:
        if len(factor) != n:
            raise ValueError("every factor must have one entry per observation")
        levels = {level: k for k, level in enumerate(sorted(set(factor), key=str))}
        block = np.zeros((n, len(levels)))
        for i, level in enumerate(factor):
            block[i, levels[level]] = 1.0
        columns.append(block)
    return np.hstack(columns)


class FixedEffects:
    """The column space of a fixed-effects design: its rank and the least-squares residual of any vector on it."""

    def __init__(self, design: np.ndarray):
        u, s, _ = np.linalg.svd(design, full_matrices=False)
        tolerance = s.max() * max(design.shape) * np.finfo(float).eps
        self.rank = int((s > tolerance).sum())
        self.n = design.shape[0]
        self._basis = u[:, : self.rank]

    def residual(self, values: Sequence[float]) -> np.ndarray:
        v = np.asarray(values, dtype=float)
        return v - self._basis @ (self._basis.T @ v)


def effective_clusters(gammas: Sequence[float]) -> float | None:
    """G* = G / (1 + Gamma), Gamma = mean((gamma_g - mean)^2) / mean^2 (Carter, Schnepel and Steigerwald 2017).

    gamma_g is cluster g's contribution to the variance of the slope: sum of x~^2 in g when errors are independent
    (rho = 0), or (sum of x~ in g)^2 when errors are perfectly correlated within g (rho = 1).
    """
    g = len(gammas)
    if g == 0:
        return None
    mean = sum(gammas) / g
    if mean <= 0:
        return None
    dispersion = sum((value - mean) ** 2 for value in gammas) / g / mean**2
    return g / (1.0 + dispersion)


def exposure_support(
    x: Sequence[float],
    clusters: Sequence[Hashable],
    effects: FixedEffects,
    blocks: Sequence[Hashable] | None = None,
) -> dict:
    """Identifying variation of the exposure under a set of fixed effects, and how it is spread over clusters.

    `effects` spans the fixed-effect indicators (and any other regressors). `blocks` are the groups within which errors are
    assumed equicorrelated for the Moulton factor (for example country x period); None skips that index.
    """
    values = np.asarray(x, dtype=float)
    n = len(values)
    rank = effects.rank
    resid = effects.residual(values)
    total = float(((values - values.mean()) ** 2).sum())
    identifying = float((resid**2).sum())
    out: dict = {
        "n_obs": n,
        "n_clusters": len(set(clusters)),
        "fe_rank": rank,
        "df_resid": n - rank - 1,
        "x_mean": float(values.mean()),
        "x_sd": math.sqrt(total / (n - 1)) if n > 1 else None,
        "x_identifying_ss": identifying,
        "x_residual_share": identifying / total if total > 0 else None,
        "x_residual_sd": math.sqrt(identifying / (n - rank)) if n > rank else None,
        "effective_n": identifying / (total / (n - 1)) if total > 0 and n > 1 else None,
        "collinear": total <= 0 or identifying <= 1e-10 * total,
    }
    if out["collinear"]:
        return out
    squares: dict[Hashable, float] = defaultdict(float)
    sums: dict[Hashable, float] = defaultdict(float)
    for r, g in zip(resid, clusters):
        squares[g] += float(r * r)
        sums[g] += float(r)
    shares = sorted(((s / identifying, g) for g, s in squares.items()), key=lambda t: (-t[0], str(t[1])))
    out["clusters_with_variation"] = sum(1 for share, _ in shares if share > 1e-6)
    out["top_cluster"] = shares[0][1]
    out["top_cluster_share"] = shares[0][0]
    out["top3_cluster_share"] = sum(share for share, _ in shares[:3])
    out["max_obs_share"] = float((resid**2).max()) / identifying
    out["g_star_rho0"] = effective_clusters(list(squares.values()))
    cluster_sums = [s * s for s in sums.values()]
    absorbed = max(abs(s) for s in sums.values()) <= ABSORBED_TOLERANCE * math.sqrt(identifying)
    out["g_star_rho1"] = None if absorbed else effective_clusters(cluster_sums)
    if blocks is not None:
        block_sums: dict[Hashable, float] = defaultdict(float)
        for r, b in zip(resid, blocks):
            block_sums[b] += float(r)
        if max(abs(s) for s in block_sums.values()) <= ABSORBED_TOLERANCE * math.sqrt(identifying):
            out["block_index"] = None  # the fixed effects absorb every block: no common-shock design effect
        else:
            out["block_index"] = sum(s * s for s in block_sums.values()) / identifying
    return out


def outcome_precision(y: Sequence[float], effects: FixedEffects, blocks: Sequence[Hashable] | None = None) -> dict:
    """Residual variation of an outcome after the design's fixed effects, and its within-block correlation."""
    values = np.asarray(y, dtype=float)
    n = len(values)
    rank = effects.rank
    resid = effects.residual(values)
    total = float(((values - values.mean()) ** 2).sum())
    residual = float((resid**2).sum())
    df = n - rank - 1  # one degree of freedom is kept for the exposure
    out: dict = {
        "n_obs": n,
        "y_mean": float(values.mean()),
        "y_sd": math.sqrt(total / (n - 1)) if n > 1 else None,
        "y_residual_share": residual / total if total > 0 else None,
        "y_residual_sd": math.sqrt(residual / df) if df > 0 else None,
        "icc_block": None,
    }
    if blocks is not None and residual > 0:
        members: dict[Hashable, list[float]] = defaultdict(list)
        for r, b in zip(resid, blocks):
            members[b].append(float(r))
        if max(abs(sum(v)) for v in members.values()) > ABSORBED_TOLERANCE * math.sqrt(residual):
            numerator = sum(sum(v) ** 2 - sum(r * r for r in v) for v in members.values())
            denominator = sum((len(v) - 1) * sum(r * r for r in v) for v in members.values())
            out["icc_block"] = numerator / denominator if denominator > 0 else None
    return out


def moulton_factor(block_index: float | None, icc: float | None) -> float | None:
    """1 + rho_e (D_x - 1), with D_x = sum over blocks of (sum x~)^2 / sum x~^2 (Moulton 1990, equicorrelated errors)."""
    if block_index is None or icc is None:
        return None
    return 1.0 + icc * (block_index - 1.0)


def predicted_se(y_residual_sd: float, x_identifying_ss: float, design_effect: float = 1.0) -> float:
    return y_residual_sd * math.sqrt(design_effect / x_identifying_ss)


# Student t distribution (standard library only: Simpson integration of the density, bisection for quantiles).

@lru_cache(maxsize=None)
def _t_log_constant(df: float) -> float:
    return math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)


def t_pdf(x: float, df: float) -> float:
    return math.exp(_t_log_constant(df) - (df + 1) / 2 * math.log1p(x * x / df))


def t_cdf(x: float, df: float, steps: int = 4000) -> float:
    """Student t CDF by composite Simpson integration of the density from 0 to |x| (absolute error below 1e-9 here)."""
    if x < 0:
        return 1.0 - t_cdf(-x, df, steps)
    if x == 0:
        return 0.5
    h = x / steps
    total = t_pdf(0.0, df) + t_pdf(x, df)
    for k in range(1, steps):
        total += (4 if k % 2 else 2) * t_pdf(k * h, df)
    return min(1.0, 0.5 + total * h / 3)


@lru_cache(maxsize=None)
def t_quantile(p: float, df: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    if p < 0.5:
        return -t_quantile(1.0 - p, df)
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def minimum_detectable_effect(se: float, df: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """Approximate smallest |b| a two-sided level-alpha t test detects with the given power: (t_{1-alpha/2} + t_{power}) * SE."""
    return (t_quantile(1 - alpha / 2, df) + t_quantile(power, df)) * se


def noninferiority_power(margin: float, se: float, df: float, alpha: float = 0.05, true_beta: float = 0.0) -> float:
    """Approximate power of the criterion 'lower bound of the two-sided (1 - alpha) CI > -margin' at slope `true_beta`.

    The criterion is a one-sided level alpha/2 test of H0: b <= -margin. MDE(alpha, 80%) is the margin at which this
    power reaches 80% for a true slope of zero. The shifted central t used here is close to, not equal to, the noncentral t
    value. The power of a joint claim cannot exceed that of its weakest component.
    """
    critical = t_quantile(1 - alpha / 2, df)
    return 1.0 - t_cdf(critical - (true_beta + margin) / se, df)


# Reliability sensitivity of the non-inferiority criterion. Under classical measurement error in the residualized exposure
# the observed slope is b_obs = reliability * b_true, so excluding a true decline beyond -margin needs b_obs > -reliability *
# margin. A lower reliability is therefore a stricter test. A pass at one assumed reliability says nothing about lower ones.

def observed_threshold(margin: float, reliability: float = 1.0) -> float:
    """The observed-scale value that the lower confidence bound must exceed, for an assumed reliability in (0, 1]."""
    if not 0.0 < reliability <= 1.0:
        raise ValueError("reliability must be in (0, 1]")
    if margin <= 0.0:
        raise ValueError("the margin must be positive")
    return -reliability * margin


def passes_preservation(lower_bound: float, bootstrap_p: float, margin: float, reliability: float = 1.0) -> bool:
    """The pre-specified criterion: CR1 95% lower bound above the threshold and one-sided bootstrap p < 0.025 at that threshold.

    `bootstrap_p` must come from the restricted bootstrap that imposes H0: b_obs = observed_threshold(margin, reliability).
    """
    return lower_bound > observed_threshold(margin, reliability) and bootstrap_p < 0.025


def tipping_point_from_bound(lower_bound: float, margin: float) -> float:
    """Reliability above which the CR1 part of the criterion holds: max(0, -L / margin).

    A value of 1 or more means the criterion already fails on the observed scale (reliability 1); 0 means it holds at every
    positive reliability.
    """
    if margin <= 0.0:
        raise ValueError("the margin must be positive")
    return max(0.0, -lower_bound / margin)


def tipping_point_from_grid(results: Sequence[tuple[float, bool]]) -> tuple[float | None, bool]:
    """Bootstrap tipping point from (reliability, passes) pairs: the smallest grid value from which every larger one passes.

    Returns (None, ...) when the largest grid value fails. The second entry is False when some value below the tipping
    point passes, i.e. the pass region is not an interval; the returned value is then the conservative one.
    """
    ordered = sorted(results, reverse=True)
    tipping = None
    for reliability, passes in ordered:
        if not passes:
            break
        tipping = reliability
    monotone = not any(passes for reliability, passes in ordered if tipping is None or reliability < tipping)
    return tipping, monotone


def change_reliability(first: Sequence[float], second: Sequence[float]) -> dict:
    """Noise bound for exposure changes over two consecutive intervals of the same units, w0->w1 and w1->w2.

    With observed share = true share + independent survey error u_w, cov(first, second) = cov(true changes) - var(u_w1).
    If true changes are not negatively correlated, var(u_w1) >= max(-cov, 0). Assuming equal error variance in w1 and w2,
    the error variance of the second change is 2 var(u), so its reliability (signal share of its variance) is at most
    1 - 2 max(-cov, 0) / var(second). That upper bound is reported; it is uninformative (1) when cov >= 0, and it fails
    if true changes are mean-reverting. It is an upper bound for the units passed in, not for any other sample, and it gives
    no lower bound. Inputs should already be residualized on the design's fixed effects.
    """
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    n = len(a)
    a = a - a.mean()
    b = b - b.mean()
    var_a = float((a * a).sum() / (n - 1))
    var_b = float((b * b).sum() / (n - 1))
    cov = float((a * b).sum() / (n - 1))
    noise = max(-cov, 0.0)
    return {
        "n_units": n,
        "var_first": var_a,
        "var_second": var_b,
        "cov": cov,
        "corr": cov / math.sqrt(var_a * var_b) if var_a > 0 and var_b > 0 else None,
        "noise_var_lower_bound": noise,
        "reliability_upper_bound": 1.0 - 2.0 * noise / var_b if var_b > 0 else None,
    }
