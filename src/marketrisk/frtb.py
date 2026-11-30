"""FRTB internal-models Expected Shortfall with liquidity horizons (MAR33).

Instead of scaling a 1-day number by sqrt(10), FRTB computes a 10-day ES at
97.5% from overlapping 10-day shocks and then adds risk for factors that take
longer to hedge or exit (longer liquidity horizon, LH):

    ES = sqrt( ES_T(P)^2 + sum_{j>=2} ( ES_T(P, j) * sqrt((LH_j - LH_{j-1}) / T) )^2 )

ES_T(P) shocks every factor; ES_T(P, j) shocks only factors whose LH >= LH_j
and holds the rest at zero. T = 10 days. The capital ES is calibrated to a
12-month stressed period.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import FACTORS
from .var import empirical_var_es

T = 10
# MAR33.12 liquidity horizons for this book's risk factors (days)
LIQUIDITY_HORIZON = {
    "spx": 10,      # large-cap equity price
    "vix": 20,      # large-cap equity volatility
    "ust2y": 10,    # interest rate, specified currency (USD)
    "ust10y": 10,
    "eurusd": 10,   # FX, specified currency pair
    "usdjpy": 10,
}
LH_LADDER = [10, 20, 40, 60, 120]


def overlapping_changes(changes: pd.DataFrame, horizon: int = T) -> pd.DataFrame:
    """Overlapping h-day factor changes (log and absolute changes add up)."""
    return changes.rolling(horizon).sum().dropna()


def lh_adjusted_es(book, shocks: pd.DataFrame, alpha: float = 0.975) -> dict:
    """Liquidity-horizon cascade on a set of 10-day joint shocks."""
    used = sorted({LIQUIDITY_HORIZON[f] for f in FACTORS})
    ladder = [lh for lh in LH_LADDER if lh <= max(used)]
    terms = []
    total_sq = 0.0
    prev = None
    for lh in ladder:
        active = [f for f in FACTORS if LIQUIDITY_HORIZON[f] >= lh]
        ch = {f: (shocks[f].to_numpy() if f in active else 0.0) for f in FACTORS}
        es = float(empirical_var_es(book.pnl(ch), alpha)[1])
        scale = 1.0 if prev is None else np.sqrt((lh - prev) / T)
        terms.append({"lh": lh, "factors": active, "es": es, "scaled": es * scale})
        total_sq += (es * scale) ** 2
        prev = lh
    return {"es": float(np.sqrt(total_sq)), "terms": terms}


def frtb_es(book, changes: pd.DataFrame, stress_start: str, stress_end: str,
            window: int = 250, alpha: float = 0.975) -> dict:
    """Current-period and stressed-period LH-adjusted ES vs the sqrt(10) shortcut."""
    ten = overlapping_changes(changes)
    current = ten.iloc[-window:]
    stressed = ten.loc[stress_start:stress_end]
    one_day = changes.iloc[-window:]
    es_1d = float(empirical_var_es(book.pnl({f: one_day[f].to_numpy() for f in FACTORS}), alpha)[1])
    cur = lh_adjusted_es(book, current, alpha)
    st = lh_adjusted_es(book, stressed, alpha)
    no_lh_cur = cur["terms"][0]["es"]
    return {
        "es_1d_sqrt10": es_1d * np.sqrt(T),
        "es_10d_overlapping": no_lh_cur,
        "es_lh_current": cur["es"],
        "es_lh_stressed": st["es"],
        "stress_window": [stress_start, stress_end],
        "terms_current": cur["terms"],
        "terms_stressed": st["terms"],
    }
