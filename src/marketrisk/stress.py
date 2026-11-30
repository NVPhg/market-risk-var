"""Stress scenarios: historical replays and hypothetical shocks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import FACTORS

# Historical windows (start = last calm close, end = trough). The cumulative
# factor move over the window is applied to today's book in one step.
HISTORICAL = {
    "Q4 2018 sell-off": ("2018-10-03", "2018-12-24"),
    "COVID-19 crash": ("2020-02-19", "2020-03-23"),
    "2022 rate shock": ("2022-08-16", "2022-10-12"),
    "Yen carry unwind (Aug 2024)": ("2024-07-31", "2024-08-05"),
}

# Hypothetical shocks: log changes for prices/VIX, absolute decimal changes for yields.
HYPOTHETICAL = {
    "Rates +200bp parallel": {"ust2y": 0.02, "ust10y": 0.02},
    "Bear steepener (2y +50bp, 10y +150bp)": {"ust2y": 0.005, "ust10y": 0.015},
    "Equity -20%, VIX x2.5": {"spx": np.log(0.80), "vix": np.log(2.5)},
    "Flight to quality (equity -15%, VIX x2, rates -100bp)":
        {"spx": np.log(0.85), "vix": np.log(2.0), "ust2y": -0.01, "ust10y": -0.01},
    "USD +10% vs EUR and JPY": {"eurusd": np.log(1 / 1.10), "usdjpy": np.log(1.10)},
}


def historical_shock(changes: pd.DataFrame, start: str, end: str) -> dict:
    """Cumulative factor move over (start, end]. Log and absolute changes both add up."""
    window = changes.loc[(changes.index > start) & (changes.index <= end)]
    return {f: float(window[f].sum()) for f in FACTORS}


def all_scenarios(changes: pd.DataFrame) -> dict:
    out = {}
    for name, (start, end) in HISTORICAL.items():
        out[name] = ("Historical", historical_shock(changes, start, end))
    for name, shock in HYPOTHETICAL.items():
        out[name] = ("Hypothetical", {f: float(shock.get(f, 0.0)) for f in FACTORS})
    return out
