"""US Treasury curve and the Basel IRRBB standardised rate shocks (BCBS d368).

The curve uses FRED constant-maturity par yields, treated as continuously
compounded zero rates and interpolated linearly. This is a simplification
(no bootstrapping), acceptable for the scale of the shocks studied here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TENORS = {"DGS3MO": 0.25, "DGS6MO": 0.5, "DGS1": 1.0, "DGS2": 2.0, "DGS3": 3.0, "DGS5": 5.0,
          "DGS7": 7.0, "DGS10": 10.0, "DGS20": 20.0, "DGS30": 30.0}

# BCBS d368 Annex 2 shock sizes for USD, in decimals.
USD_SHOCKS = {"parallel": 0.02, "short": 0.03, "long": 0.015}
SCENARIOS = ["Parallel up", "Parallel down", "Steepener", "Flattener", "Short rates up", "Short rates down"]


class Curve:
    def __init__(self, tenors: np.ndarray, rates: np.ndarray):
        self.tenors = np.asarray(tenors, dtype=float)
        self.rates = np.asarray(rates, dtype=float)

    def rate(self, t):
        return np.interp(t, self.tenors, self.rates)

    def df(self, t, shock=None):
        r = self.rate(t) if shock is None else self.shocked_rate(t, shock)
        return np.exp(-r * np.asarray(t))

    def shocked_rate(self, t, scenario: str):
        base = self.rate(t)
        shocked = base + basel_shock(t, scenario)
        # Post-shock floor: -100bp at t=0, rising 5bp a year to 0% at 20y,
        # unless the observed rate is already below it.
        floor = np.minimum(-0.01 + 0.0005 * np.asarray(t), 0.0)
        return np.maximum(shocked, np.minimum(base, floor))


def basel_shock(t, scenario: str, shocks: dict = USD_SHOCKS):
    """Rate change at tenor t (years) for one of the six standardised scenarios."""
    t = np.asarray(t, dtype=float)
    short = shocks["short"] * np.exp(-t / 4)          # short-rate shock decays with tenor
    long_ = shocks["long"] * (1 - np.exp(-t / 4))     # long-rate shock grows with tenor
    table = {
        "Parallel up": np.full_like(t, shocks["parallel"]),
        "Parallel down": np.full_like(t, -shocks["parallel"]),
        "Steepener": -0.65 * short + 0.9 * long_,
        "Flattener": 0.8 * short - 0.6 * long_,
        "Short rates up": short,
        "Short rates down": -short,
    }
    return table[scenario]


def load_curve(raw_dir: Path, date: str) -> Curve:
    """Treasury curve on `date` (or the last observation before it)."""
    rates = []
    for fred_id, tenor in TENORS.items():
        df = pd.read_csv(raw_dir / f"{fred_id}.csv", parse_dates=["observation_date"])
        s = pd.to_numeric(df[fred_id], errors="coerce")
        s.index = df["observation_date"]
        rates.append(float(s.loc[:date].dropna().iloc[-1]) / 100)
    return Curve(np.array(list(TENORS.values())), np.array(rates))
