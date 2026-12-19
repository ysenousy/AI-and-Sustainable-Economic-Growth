"""Weighted-versus-unweighted comparisons and cross-equation covariances.

The formulas below were written down before any of these quantities was computed.

Direct difference (statistic 1). The unweighted and weighted fixed-effects estimators of the slope on x are
linear in y: b_u = a_u'y with a_u = x~_u / (x~_u'x~_u), and b_w = a_w'y with a_w,i = s_i x~_w,i / (x~_w'x~_w), where
s_i = sqrt(w_i / mean w) and x~_w is the residual of s o x on s o D. Both are orthogonal to the nuisance columns D, so under a
common linear model y = x b + D g + e the difference d = b_w - b_u equals sum_i c_i e_i exactly, c = a_w - a_u. Its CR1
variance is G/(G-1) (N-1)/(N-K) sum_g (sum_{i in g} c_i e^_i)^2 with the unweighted residuals e^ and K the parameter count
of the unweighted fit; the reference distribution is t(G-1).

Restricted wild cluster bootstrap of the difference (statistic 2): y* = y^_u + e^ o v_g, so d* = sum_g v_g kappa_g with
kappa_g = sum_{i in g} c_i e^_i; the bootstrap residuals are M (e^ o v) with M the annihilator of [x D]; t* = d* / SE*(d*).

DuMouchel-Duncan focused auxiliary regression (statistic 3): y on x and w~ x with nuisance columns D and w~ D, w~ the weight
normalized to mean one; CR1 t-test of the coefficient on w~ x.

Cross-equation covariance: two coefficients estimated on the same design share x~ and the bread, so their CR1
covariance is factor x bread^2 x sum_g s_g^(a) s_g^(b).
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence

import numpy as np

from econometrics import bootstrap
from econometrics import estimation as est
from econometrics.estimation import Fit, Nuisance

TIE_TOLERANCE = bootstrap.TIE_TOLERANCE


def cr1_factor(n: int, k: int, g: int) -> float:
    return g / (g - 1) * (n - 1) / (n - k)


def cluster_sums(values: np.ndarray, idx: np.ndarray, g: int) -> np.ndarray:
    """Sum `values` (1-D, or 2-D with observations in rows) within clusters."""
    if values.ndim == 1:
        out = np.zeros(g)
        np.add.at(out, idx, values)
        return out
    out = np.zeros((g, values.shape[1]))
    np.add.at(out, idx, values)
    return out


def cross_covariance(fit_a: Fit, fit_b: Fit, clusters: Sequence[Hashable]) -> dict:
    """CR1 covariance of the slope coefficients of two fits that share the design (x~ and bread must coincide)."""
    if fit_a.n != fit_b.n or fit_a.k != fit_b.k or not np.allclose(fit_a.x_tilde, fit_b.x_tilde, rtol=0, atol=1e-12):
        raise ValueError("cross-equation covariance needs two fits on the same design (same x~ and bread)")
    idx, levels = est.codes(clusters)
    g = len(levels)
    xt = fit_a.x_tilde[:, 0]
    sa = cluster_sums(xt * fit_a.resid, idx, g)
    sb = cluster_sums(xt * fit_b.resid, idx, g)
    factor = cr1_factor(fit_a.n, fit_a.k, g)
    bread = float(fit_a.bread[0, 0])
    var_a = factor * bread**2 * float(sa @ sa)
    var_b = factor * bread**2 * float(sb @ sb)
    cov = factor * bread**2 * float(sa @ sb)
    return {"var_a": var_a, "var_b": var_b, "cov_ab": cov, "corr_ab": cov / math.sqrt(var_a * var_b) if var_a > 0 and var_b > 0 else None,
            "var_a_minus_b": var_a + var_b - 2 * cov, "n_clusters": g}


def influence_vectors(fit_u: Fit, fit_w: Fit, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """a_u and a_w: the vectors such that b_u = a_u'y and b_w = a_w'y (y in original units)."""
    xu = fit_u.x_tilde[:, 0]
    xw = fit_w.x_tilde[:, 0]
    a_u = xu / float(xu @ xu)
    a_w = scale * xw / float(xw @ xw)
    return a_u, a_w


def difference_test(y: np.ndarray, fit_u: Fit, fit_w: Fit, scale: np.ndarray, clusters: Sequence[Hashable],
                    draws: np.ndarray | None = None) -> dict:
    """d = b_w - b_u with its cluster-robust variance, t(G-1) p-value and, if draws are given, the restricted wild cluster
    bootstrap p-value (two-sided). `scale` is sqrt(w / mean w), the row scaling of the weighted fit."""
    y = np.asarray(y, dtype=float)
    idx, levels = est.codes(clusters)
    g = len(levels)
    a_u, a_w = influence_vectors(fit_u, fit_w, scale)
    c = a_w - a_u
    b_u, b_w = float(a_u @ y), float(a_w @ y)
    d = b_w - b_u
    if not math.isclose(b_u, float(fit_u.coef[0]), rel_tol=1e-9, abs_tol=1e-14) or \
            not math.isclose(b_w, float(fit_w.coef[0]), rel_tol=1e-9, abs_tol=1e-14):
        raise AssertionError("the influence representation does not recover the fitted coefficients")
    e = fit_u.resid
    factor = cr1_factor(fit_u.n, fit_u.k, g)
    kappa = cluster_sums(c * e, idx, g)
    var = factor * float(kappa @ kappa)
    out = {"b_unweighted": b_u, "b_weighted": b_w, "difference": d, "se_difference": math.sqrt(var) if var > 0 else 0.0,
           "df_t": g - 1, "n_clusters": g, "n_obs": fit_u.n}
    if var > 0:
        inf = est.inference(d, var, g - 1)
        out |= {"t_difference": inf.t, "p_cr1_difference": inf.p_two_sided, "ci_low_difference": inf.ci_low,
                "ci_high_difference": inf.ci_high}
    else:
        out |= {"t_difference": None, "p_cr1_difference": None, "ci_low_difference": None, "ci_high_difference": None}
    if draws is not None and var > 0:
        out |= bootstrap_difference(fit_u, c, idx, g, factor, out["t_difference"], draws)
    return out


def bootstrap_difference(fit_u: Fit, c: np.ndarray, idx: np.ndarray, g: int, factor: float, t_observed: float,
                         draws: np.ndarray) -> dict:
    """Restricted wild cluster bootstrap of the difference under a common slope (statistic 2 in the module docstring)."""
    e = fit_u.resid
    xu = fit_u.x_tilde[:, 0]
    xx = float(xu @ xu)
    v = draws[:, idx].T  # n x B
    z = e[:, None] * v
    zt = fit_u.nuisance.residual(z)
    e_star = zt - np.outer(xu, (xu @ zt) / xx)  # M (e o v): residuals of the bootstrap samples on [x D]
    kappa = cluster_sums(c * e, idx, g)
    d_star = draws @ kappa  # B
    k_star = cluster_sums(c[:, None] * e_star, idx, g)  # g x B
    var_star = factor * (k_star**2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_star = d_star / np.sqrt(var_star)
    finite = np.isfinite(t_star)
    bad = int((~finite).sum())
    tol = TIE_TOLERANCE * max(1.0, abs(t_observed))
    extreme = np.abs(t_star[finite]) >= abs(t_observed) - tol
    p = float(extreme.mean()) if bad == 0 else None
    return {"boot_p_difference": p, "boot_p_difference_conservative": float((extreme.sum() + bad) / len(t_star)),
            "boot_n_nonfinite": bad, "boot_replications": int(draws.shape[0])}


def dumouchel_duncan(y: np.ndarray, x: np.ndarray, D: np.ndarray, weights: np.ndarray, clusters: Sequence[Hashable]) -> dict:
    """Focused DuMouchel-Duncan test: the coefficient on w~ x in y ~ x + w~ x + D + w~ D, CR1 by cluster, t(G-1)."""
    w = np.asarray(weights, dtype=float)
    wn = w / w.mean()
    X = np.column_stack([x, wn * x])
    D2 = np.hstack([D, D * wn[:, None]])
    try:
        f = est.fit(y, X, D2, names=("exposure", "weight_x_exposure"))
    except est.EstimationError as exc:
        return {"dd_coefficient": None, "dd_se": None, "dd_t": None, "dd_p_cr1": None, "dd_note": str(exc)}
    g = est.n_clusters(clusters)
    v = est.cluster_vcov(f, clusters)
    inf = est.inference(float(f.coef[1]), float(v[1, 1]), g - 1)
    return {"dd_coefficient": inf.estimate, "dd_se": inf.se, "dd_t": inf.t, "dd_p_cr1": inf.p_two_sided,
            "dd_k_parameters": f.k, "dd_note": ""}


def weight_scale(weights: Sequence[float]) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    return np.sqrt(w / w.mean())
