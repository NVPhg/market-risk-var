"""Load FRED market data and turn it into daily risk-factor changes.

Risk factors (all public FRED series):
    spx     S&P 500 index level                     (SP500)
    vix     CBOE VIX, used as S&P 500 implied vol    (VIXCLS)
    ust2y   2-year US Treasury constant-maturity yield (DGS2)
    ust10y  10-year US Treasury constant-maturity yield (DGS10)
    eurusd  USD per 1 EUR                            (DEXUSEU)
    usdjpy  JPY per 1 USD                            (DEXJPUS)

Yields are stored as decimals (4.85% -> 0.0485).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FRED_IDS = {
    "SP500": "spx",
    "VIXCLS": "vix",
    "DGS2": "ust2y",
    "DGS10": "ust10y",
    "DEXUSEU": "eurusd",
    "DEXJPUS": "usdjpy",
}
FACTORS = ["spx", "vix", "ust2y", "ust10y", "eurusd", "usdjpy"]
# How each factor moves: "log" = log return, "abs" = absolute change.
CHANGE_TYPE = {"spx": "log", "vix": "log", "ust2y": "abs", "ust10y": "abs",
               "eurusd": "log", "usdjpy": "log"}
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"


def download(raw_dir: Path) -> None:
    """Download the FRED series as CSV (no API key needed)."""
    import urllib.request

    raw_dir.mkdir(parents=True, exist_ok=True)
    for fred_id in FRED_IDS:
        urllib.request.urlretrieve(FRED_URL.format(fred_id), raw_dir / f"{fred_id}.csv")


def load_levels(raw_dir: Path) -> pd.DataFrame:
    """Daily factor levels on S&P 500 trading days.

    Series from other markets (FX fixings, Treasury yields) can miss a US equity
    trading day; gaps of up to 3 days are forward-filled, anything longer is dropped.
    """
    frames = []
    for fred_id, name in FRED_IDS.items():
        df = pd.read_csv(raw_dir / f"{fred_id}.csv", parse_dates=["observation_date"])
        s = pd.to_numeric(df[fred_id], errors="coerce")  # FRED writes "." for missing
        s.index = df["observation_date"]
        frames.append(s.rename(name))
    levels = pd.concat(frames, axis=1).sort_index()
    levels = levels[levels["spx"].notna()]
    # FX fixings are published with a lag: end the sample on the last day on
    # which every series has a real observation, so the valuation date is not stale.
    last_full = levels.dropna().index.max()
    levels = levels.loc[:last_full].ffill(limit=3).dropna()
    levels[["ust2y", "ust10y"]] /= 100.0
    return levels[FACTORS]


def factor_changes(levels: pd.DataFrame) -> pd.DataFrame:
    """Daily changes: log returns for prices/vol, absolute changes for yields."""
    out = {}
    for f in FACTORS:
        if CHANGE_TYPE[f] == "log":
            out[f] = np.log(levels[f]).diff()
        else:
            out[f] = levels[f].diff()
    return pd.DataFrame(out).dropna()


def apply_changes(base: dict, changes: dict) -> dict:
    """Shock factor levels. Arrays broadcast, e.g. base (n, 1) x changes (n, m)."""
    shocked = {}
    for f in FACTORS:
        if CHANGE_TYPE[f] == "log":
            shocked[f] = base[f] * np.exp(changes[f])
        else:
            shocked[f] = base[f] + changes[f]
    return shocked
