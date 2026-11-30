"""A multi-asset trading book and its full revaluation.

The book (base currency USD) holds the products a bank treasury trades:
    equity   long S&P 500 index position
    ust2y    long 2-year US Treasury bond (semi-annual coupon, issued at par)
    ust10y   long 10-year US Treasury bond (semi-annual coupon, issued at par)
    eur      long EUR cash position
    jpy      long JPY cash position
    put      short 3-month S&P 500 put, struck 10% out of the money

Positions are set up at a base state (factor levels on the valuation date) and
revalued under shocked states. Revaluation is instantaneous: maturities do not
roll down and the option does not lose time value over the 1-day horizon.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .data import FACTORS, apply_changes

POSITIONS = ["equity", "ust2y", "ust10y", "eur", "jpy", "put"]


@dataclass(frozen=True)
class BookSpec:
    equity_usd: float = 25e6
    ust2y_notional: float = 30e6
    ust10y_notional: float = 25e6
    eur_usd_value: float = 10e6
    jpy_usd_value: float = 10e6
    put_notional: float = 20e6      # index notional of the short put
    put_moneyness: float = 0.90     # strike = 90% of spot
    put_maturity: float = 0.25      # years
    bond2y_maturity: float = 2.0
    bond10y_maturity: float = 10.0


# --------------------------------------------------------------------------- pricing
def bond_price(coupon, y, maturity, freq: int = 2):
    """Price per 1 of notional of a fixed-coupon bond at yield y (same compounding)."""
    n = maturity * freq
    c = coupon / freq
    r = y / freq
    disc = (1.0 + r) ** (-n)
    small = np.abs(r) < 1e-10
    r_safe = np.where(small, 1.0, r)
    annuity = np.where(small, n, (1.0 - disc) / r_safe)
    return c * annuity + disc


def bs_put(s, k, t, r, sigma):
    """Black-Scholes price of a European put (no dividends)."""
    vol_t = sigma * np.sqrt(t)
    d1 = (np.log(s / k) + (r + 0.5 * sigma**2) * t) / vol_t
    d2 = d1 - vol_t
    return k * np.exp(-r * t) * norm.cdf(-d2) - s * norm.cdf(-d1)


def bs_call(s, k, t, r, sigma):
    vol_t = sigma * np.sqrt(t)
    d1 = (np.log(s / k) + (r + 0.5 * sigma**2) * t) / vol_t
    d2 = d1 - vol_t
    return s * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2)


# --------------------------------------------------------------------------- book
class Book:
    """Positions established at `base` (dict of arrays, broadcastable)."""

    def __init__(self, base: dict, spec: BookSpec = BookSpec()):
        self.spec = spec
        self.base = base
        self.equity_units = spec.equity_usd / base["spx"]
        self.coupon2 = base["ust2y"]          # issued at par on the base date
        self.coupon10 = base["ust10y"]
        self.eur_amount = spec.eur_usd_value / base["eurusd"]
        self.jpy_amount = spec.jpy_usd_value * base["usdjpy"]
        self.put_strike = spec.put_moneyness * base["spx"]
        self.put_units = spec.put_notional / base["spx"]

    def position_values(self, state: dict) -> dict:
        s = self.spec
        return {
            "equity": self.equity_units * state["spx"],
            "ust2y": s.ust2y_notional * bond_price(self.coupon2, state["ust2y"], s.bond2y_maturity),
            "ust10y": s.ust10y_notional * bond_price(self.coupon10, state["ust10y"], s.bond10y_maturity),
            "eur": self.eur_amount * state["eurusd"],
            "jpy": self.jpy_amount / state["usdjpy"],
            "put": -self.put_units * bs_put(state["spx"], self.put_strike, s.put_maturity,
                                            state["ust2y"], state["vix"] / 100.0),
        }

    def value(self, state: dict):
        return sum(self.position_values(state).values())

    def pnl(self, changes: dict, by_position: bool = False):
        """P&L of the book when factors move by `changes` from the base state."""
        shocked = apply_changes(self.base, changes)
        v1 = self.position_values(shocked)
        v0 = self.position_values(self.base)
        if by_position:
            return {p: v1[p] - v0[p] for p in POSITIONS}
        return sum(v1[p] - v0[p] for p in POSITIONS)

    def deltas(self, bump: dict | None = None) -> np.ndarray:
        """First-order sensitivities: USD P&L per unit change of each factor.

        Central differences; columns follow FACTORS. Output shape (..., 6).
        """
        bump = bump or {"spx": 1e-4, "vix": 1e-4, "ust2y": 1e-5, "ust10y": 1e-5,
                        "eurusd": 1e-4, "usdjpy": 1e-4}
        zero = {f: 0.0 for f in FACTORS}
        cols = []
        for f in FACTORS:
            up = dict(zero, **{f: bump[f]})
            dn = dict(zero, **{f: -bump[f]})
            cols.append((self.pnl(up) - self.pnl(dn)) / (2 * bump[f]))
        return np.stack(np.broadcast_arrays(*cols), axis=-1)


def state_from_row(row) -> dict:
    """Factor levels (pandas Series) -> dict of floats."""
    return {f: float(row[f]) for f in FACTORS}


def state_from_frame(levels) -> dict:
    """Factor levels (DataFrame, n rows) -> dict of (n, 1) arrays for broadcasting."""
    return {f: levels[f].to_numpy()[:, None] for f in FACTORS}


def changes_from_frame(changes) -> dict:
    return {f: changes[f].to_numpy() for f in FACTORS}
