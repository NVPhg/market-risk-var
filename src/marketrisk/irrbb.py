"""Interest rate risk in the banking book (IRRBB): EVE and NII sensitivity.

EVE (economic value of equity) = PV of asset cash flows - PV of liability cash
flows, equity excluded. Delta EVE is the change in that value when the curve
is shocked; Delta NII is the change in net interest income over the next 12
months with a constant balance sheet (maturing positions are replaced by the
same product at the shocked rate).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .balance_sheet import ITEMS, Item, tier1
from .curve import SCENARIOS, Curve, basel_shock

GAP_BUCKETS = [0, 1 / 12, 0.25, 0.5, 1, 2, 3, 5, 10, 50]
GAP_LABELS = ["0–1m", "1–3m", "3–6m", "6–12m", "1–2y", "2–3y", "3–5y", "5–10y", ">10y"]
OUTLIER_THRESHOLD = 0.15   # Delta EVE above 15% of Tier 1 makes the bank an outlier


def item_rate(item: Item, curve: Curve) -> float:
    """Contractual (fixed) or current (floating / deposit) rate of an item."""
    if item.rate_type == "fixed":
        return float(curve.rate(item.maturity) + item.spread)
    if item.rate_type == "floating":
        return float(curve.rate(item.reset) + item.spread)
    if item.rate_type == "nmd":
        return max(0.0, item.beta * float(curve.rate(0.25)) + item.spread)
    return 0.0


def cash_flows(item: Item, curve: Curve) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Repricing cash flows: (times, amounts, principal part). Signs are positive.

    Floating items reprice at the next reset, so only principal plus one accrued
    coupon is rate-sensitive (next reset assumed half a period away on average).
    Non-maturity deposits: the non-core part reprices overnight; the core part
    is spread evenly over (0, 2 x average maturity] (principal only).
    """
    a = item.amount
    if item.rate_type == "none":
        return np.zeros(0), np.zeros(0), np.zeros(0)
    if item.rate_type == "floating":
        t = max(item.reset / 2, 1 / 365)
        r = item_rate(item, curve)
        return np.array([t]), np.array([a * (1 + r * t)]), np.array([a])
    if item.rate_type == "nmd":
        n_slots = max(int(round(2 * item.core_avg_maturity * 4)), 1)
        t_core = np.arange(1, n_slots + 1) / 4
        core = np.full(n_slots, a * item.core_share / n_slots)
        times = np.concatenate([[1 / 365], t_core])
        principal = np.concatenate([[a * (1 - item.core_share)], core])
        return times, principal, principal
    # fixed
    c = item_rate(item, curve)
    n = max(int(round(item.maturity * item.freq)), 1)
    times = np.arange(1, n + 1) / item.freq
    times[-1] = item.maturity
    if item.amortising:
        principal = np.full(n, a / n)
        outstanding = a - np.concatenate([[0], np.cumsum(principal)[:-1]])
    else:
        principal = np.zeros(n)
        principal[-1] = a
        outstanding = np.full(n, a)
    accrual = np.diff(np.concatenate([[0], times]))
    interest = outstanding * c * accrual
    return times, principal + interest, principal


def _sign(item: Item) -> float:
    return 1.0 if item.side == "asset" else -1.0


def eve(curve: Curve, scenario: str | None = None) -> pd.Series:
    """PV of rate-sensitive cash flows by item (liabilities negative)."""
    out = {}
    for item in ITEMS:
        if item.side not in ("asset", "liability"):
            continue
        t, cf, _ = cash_flows(item, curve)
        out[item.name] = _sign(item) * float(np.sum(cf * curve.df(t, scenario)))
    return pd.Series(out)


def delta_eve(curve: Curve) -> pd.DataFrame:
    base = eve(curve)
    cols = {s: eve(curve, s) - base for s in SCENARIOS}
    return pd.DataFrame(cols)


def delta_nii(curve: Curve, horizon: float = 1.0) -> pd.DataFrame:
    """12-month change in NII by item and scenario (constant balance sheet)."""
    rows = {}
    for item in ITEMS:
        if item.side not in ("asset", "liability") or item.rate_type == "none":
            continue
        s = _sign(item)
        res = {}
        for sc in SCENARIOS:
            if item.rate_type == "nmd":
                # administered rate follows the market with pass-through beta
                d = item.beta * float(basel_shock(0.25, sc))
                base_rate = item_rate(item, curve)
                d = max(d, -base_rate)            # deposit rates do not go below zero
                res[sc] = s * item.amount * d * horizon
            elif item.rate_type == "floating":
                t0 = min(max(item.reset / 2, 1 / 365), horizon)
                res[sc] = s * item.amount * float(basel_shock(item.reset, sc)) * (horizon - t0)
            else:
                t, _, principal = cash_flows(item, curve)
                within = t < horizon
                # principal repaid inside the horizon is re-invested / re-funded at the shocked rate
                dr = float(basel_shock(item.maturity, sc))
                res[sc] = s * float(np.sum(principal[within] * dr * (horizon - t[within])))
        rows[item.name] = res
    return pd.DataFrame(rows).T[SCENARIOS]


def base_nii(curve: Curve) -> float:
    return sum(_sign(i) * i.amount * item_rate(i, curve)
               for i in ITEMS if i.side in ("asset", "liability"))


def repricing_gap(curve: Curve) -> pd.DataFrame:
    """Principal repricing by time bucket: assets, liabilities, gap, cumulative gap."""
    rows = []
    for item in ITEMS:
        if item.side not in ("asset", "liability"):
            continue
        t, _, principal = cash_flows(item, curve)
        if len(t) == 0:
            continue
        b = pd.cut(t, GAP_BUCKETS, labels=GAP_LABELS, right=True, include_lowest=True)
        for label, p in pd.Series(principal).groupby(b, observed=False).sum().items():
            rows.append({"bucket": label, "side": item.side, "amount": p})
    df = pd.DataFrame(rows).pivot_table(index="bucket", columns="side", values="amount",
                                        aggfunc="sum", observed=False).reindex(GAP_LABELS).fillna(0)
    df["gap"] = df["asset"] - df["liability"]
    df["cumulative_gap"] = df["gap"].cumsum()
    return df


def summary(curve: Curve) -> dict:
    de = delta_eve(curve)
    dn = delta_nii(curve)
    t1 = tier1()
    eve_tot = de.sum()
    nii_tot = dn.sum()
    worst = eve_tot.idxmin()
    return {
        "eve_base": float(eve(curve).sum()),
        "tier1": t1,
        "delta_eve": eve_tot.to_dict(),
        "delta_eve_pct_tier1": (eve_tot / t1).to_dict(),
        "worst_eve_scenario": worst,
        "worst_delta_eve": float(eve_tot[worst]),
        "outlier": bool(-eve_tot[worst] > OUTLIER_THRESHOLD * t1),
        "base_nii": base_nii(curve),
        "delta_nii": nii_tot.to_dict(),
        "delta_nii_pct_base": (nii_tot / base_nii(curve)).to_dict(),
        "_de": de, "_dn": dn,
    }


# --------------------------------------------------------------------------- hedge
def payer_swap_items(notional: float, curve: Curve, maturity: float = 10.0) -> list[Item]:
    """Pay-fixed / receive-floating swap as two legs: a floating asset and a fixed liability."""
    swap_rate = float(curve.rate(maturity))
    return [Item("Swap receive-floating leg", "asset", notional, "floating", maturity=maturity,
                 reset=0.25),
            Item("Swap pay-fixed leg", "liability", notional, "fixed", maturity=maturity, freq=2,
                 spread=swap_rate - float(curve.rate(maturity)))]


def _legs_delta_eve(legs: list[Item], curve: Curve, scenario: str) -> float:
    total = 0.0
    for leg in legs:
        t, cf, _ = cash_flows(leg, curve)
        total += _sign(leg) * float(np.sum(cf * (curve.df(t, scenario) - curve.df(t))))
    return total


def _legs_delta_nii(legs: list[Item], scenario: str, horizon: float = 1.0) -> float:
    flt = legs[0]
    t0 = flt.reset / 2
    return flt.amount * float(basel_shock(flt.reset, scenario)) * (horizon - t0)


def hedge_to_target(curve: Curve, target_pct: float = 0.10, maturity: float = 10.0) -> dict:
    """Payer-swap notional that brings the worst Delta EVE back to `target_pct` of Tier 1."""
    s = summary(curve)
    worst = s["worst_eve_scenario"]
    gain_per_unit = _legs_delta_eve(payer_swap_items(1.0, curve, maturity), curve, worst)
    notional = max(0.0, (-s["worst_delta_eve"] - target_pct * s["tier1"]) / gain_per_unit)
    legs = payer_swap_items(notional, curve, maturity)
    eve_after = {sc: s["delta_eve"][sc] + _legs_delta_eve(legs, curve, sc) for sc in SCENARIOS}
    nii_after = {sc: s["delta_nii"][sc] + _legs_delta_nii(legs, sc) for sc in SCENARIOS}
    worst_after = min(eve_after, key=eve_after.get)
    return {"swap_maturity": maturity, "notional": notional, "target_pct": target_pct,
            "delta_eve_after": eve_after, "delta_nii_after": nii_after,
            "worst_after": worst_after, "worst_after_pct_tier1": eve_after[worst_after] / s["tier1"]}
