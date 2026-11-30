"""VaR and Expected Shortfall models.

Convention: VaR and ES are reported as positive loss amounts (USD).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


# --------------------------------------------------------------------------- empirical
def empirical_var_es(pnl, alpha: float, axis: int = -1):
    """VaR/ES from a sample of P&L scenarios (historical or Monte Carlo).

    VaR is the alpha-quantile of losses; ES is the mean loss at or beyond VaR.
    """
    losses = -np.asarray(pnl)
    var = np.quantile(losses, alpha, axis=axis, keepdims=True)
    tail = np.where(losses >= var, losses, np.nan)
    es = np.nanmean(tail, axis=axis, keepdims=True)
    return np.squeeze(var, axis=axis), np.squeeze(es, axis=axis)


# --------------------------------------------------------------------------- parametric
def normal_var_es(sigma, alpha: float):
    """Zero-mean normal VaR/ES for a P&L standard deviation sigma."""
    z = norm.ppf(alpha)
    return z * sigma, sigma * norm.pdf(z) / (1 - alpha)


def portfolio_sigma(deltas, cov):
    """sqrt(d' S d). deltas (..., k), cov (..., k, k)."""
    return np.sqrt(np.einsum("...i,...ij,...j->...", deltas, cov, deltas))


def component_var(deltas, cov, alpha: float):
    """Euler allocation of delta-normal VaR to risk factors (sums to total VaR)."""
    sigma = portfolio_sigma(deltas, cov)
    marginal = cov @ deltas / sigma
    return norm.ppf(alpha) * deltas * marginal


# --------------------------------------------------------------------------- EWMA
def ewma_cov(changes: np.ndarray, lam: float = 0.94, warmup: int = 250) -> np.ndarray:
    """RiskMetrics EWMA covariance forecasts.

    out[t] is the forecast for day t+1 using changes up to and including day t.
    Seeded with the sample covariance of the first `warmup` days.
    """
    n, k = changes.shape
    out = np.empty((n, k, k))
    s = np.cov(changes[:warmup].T)
    for t in range(n):
        r = changes[t][:, None]
        s = lam * s + (1 - lam) * (r @ r.T)
        out[t] = s
    return out


def ewma_vol(changes: np.ndarray, lam: float = 0.94, warmup: int = 250) -> np.ndarray:
    """Per-factor EWMA volatility forecasts; out[t] uses data up to day t."""
    n, k = changes.shape
    out = np.empty((n, k))
    v = changes[:warmup].var(axis=0)
    for t in range(n):
        v = lam * v + (1 - lam) * changes[t] ** 2
        out[t] = np.sqrt(v)
    return out


def filtered_scenarios(changes: np.ndarray, vol: np.ndarray, window_idx: np.ndarray,
                       t: int | np.ndarray) -> np.ndarray:
    """Filtered Historical Simulation scenarios (Hull & White / Barone-Adesi).

    Each past change is divided by the volatility forecast made the day before it
    (devolatilised) and multiplied by today's forecast, so old calm or stressed
    days are rescaled to current market conditions. Joint resampling of the
    standardised vectors keeps the cross-factor dependence.
    """
    z = changes[window_idx] / vol[window_idx - 1]
    return z * np.expand_dims(vol[t], axis=-2)


# --------------------------------------------------------------------------- Monte Carlo
def mc_student_t(cov: np.ndarray, n_sims: int, dof: float = 5.0, seed: int = 7) -> np.ndarray:
    """Multivariate Student-t factor changes with covariance `cov` (fat tails)."""
    rng = np.random.default_rng(seed)
    k = cov.shape[0]
    chol = np.linalg.cholesky(cov)
    z = rng.standard_normal((n_sims, k)) @ chol.T
    w = rng.chisquare(dof, size=(n_sims, 1))
    return z * np.sqrt((dof - 2) / w)
