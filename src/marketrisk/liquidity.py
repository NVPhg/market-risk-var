"""Liquidity risk: LCR, NSFR and an ILAAP-style survival-horizon stress test."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .balance_sheet import ITEMS

HQLA_HAIRCUT = {"L1": 0.0, "L2A": 0.15, "L2B": 0.50}
INFLOW_CAP = 0.75   # inflows can offset at most 75% of outflows


# --------------------------------------------------------------------------- LCR
def lcr(haircuts: dict | None = None) -> dict:
    """Basel III Liquidity Coverage Ratio = HQLA / net cash outflows over 30 days."""
    hc = haircuts or HQLA_HAIRCUT
    level = {"L1": 0.0, "L2A": 0.0, "L2B": 0.0}
    for i in ITEMS:
        if i.hqla:
            level[i.hqla] += i.amount * (1 - hc[i.hqla])
    # Caps: Level 2 <= 40% of HQLA, Level 2B <= 15% (simplified: cap vs Level 1)
    l2b = min(level["L2B"], 15 / 85 * (level["L1"] + level["L2A"]))
    l2 = min(level["L2A"] + l2b, 2 / 3 * level["L1"])
    hqla = level["L1"] + l2

    out_rows, in_rows = [], []
    for i in ITEMS:
        if i.side in ("liability", "off") and i.lcr_rate:
            base = i.amount * (i.share_30d if i.rate_type == "fixed" else 1.0)
            out_rows.append((i.name, base * i.lcr_rate))
        if i.side == "asset" and i.lcr_rate:
            in_rows.append((i.name, i.amount * i.share_30d * i.lcr_rate))
    outflows = sum(v for _, v in out_rows)
    inflows = sum(v for _, v in in_rows)
    net = outflows - min(inflows, INFLOW_CAP * outflows)
    return {"hqla": hqla, "hqla_by_level": level, "outflows": outflows, "inflows": inflows,
            "net_outflows": net, "lcr": hqla / net,
            "outflow_items": dict(out_rows), "inflow_items": dict(in_rows)}


# --------------------------------------------------------------------------- NSFR
def nsfr() -> dict:
    """Net Stable Funding Ratio = available / required stable funding."""
    asf = {i.name: i.amount * i.nsfr_factor for i in ITEMS if i.side in ("liability", "equity")}
    rsf = {i.name: i.amount * i.nsfr_factor for i in ITEMS if i.side in ("asset", "off")}
    a, r = sum(asf.values()), sum(rsf.values())
    return {"asf": a, "rsf": r, "nsfr": a / r, "asf_items": asf, "rsf_items": rsf}


# --------------------------------------------------------------------------- stress
# 90-day cumulative run-off of each funding group (credit lines: drawdown), the
# share of interbank placements not repaid on time, and HQLA haircuts.
STRESS_SCENARIOS = {
    "Business as usual": {
        "runoff": {"retail_stable": 0.01, "retail_less_stable": 0.03, "retail_term": 0.05,
                   "corporate_operational": 0.05, "corporate_non_operational": 0.10,
                   "interbank_liabilities": 0.20, "credit_lines": 0.02},
        "placement_delay": 0.0, "haircut": {"L1": 0.0, "L2A": 0.15, "L2B": 0.50}},
    "Idiosyncratic (rating downgrade)": {
        "runoff": {"retail_stable": 0.05, "retail_less_stable": 0.15, "retail_term": 0.15,
                   "corporate_operational": 0.25, "corporate_non_operational": 0.50,
                   "interbank_liabilities": 1.00, "credit_lines": 0.15},
        "placement_delay": 0.0, "haircut": {"L1": 0.0, "L2A": 0.15, "L2B": 0.50}},
    "Market-wide": {
        "runoff": {"retail_stable": 0.03, "retail_less_stable": 0.08, "retail_term": 0.08,
                   "corporate_operational": 0.15, "corporate_non_operational": 0.30,
                   "interbank_liabilities": 0.60, "credit_lines": 0.30},
        "placement_delay": 0.20, "haircut": {"L1": 0.02, "L2A": 0.25, "L2B": 0.60}},
    "Combined": {
        "runoff": {"retail_stable": 0.05, "retail_less_stable": 0.15, "retail_term": 0.15,
                   "corporate_operational": 0.25, "corporate_non_operational": 0.50,
                   "interbank_liabilities": 1.00, "credit_lines": 0.30},
        "placement_delay": 0.20, "haircut": {"L1": 0.02, "L2A": 0.25, "L2B": 0.60}},
}
HORIZON = 90
TAU = 15.0          # run-offs are front-loaded: 87% of the 90-day run-off happens by day 30
LOAN_ROLLOVER = 0.5  # half of maturing loans are renewed (an LCR-style 50% inflow)


def survival(scenario: dict, horizon: int = HORIZON, tau: float = TAU) -> pd.DataFrame:
    """Daily liquidity buffer: HQLA after haircuts + cumulative inflows - outflows."""
    days = np.arange(0, horizon + 1)
    profile = (1 - np.exp(-days / tau)) / (1 - np.exp(-horizon / tau))
    hc = scenario["haircut"]
    buffer0 = sum(i.amount * (1 - hc[i.hqla]) for i in ITEMS if i.hqla)

    outflows = np.zeros_like(days, dtype=float)
    inflows = np.zeros_like(days, dtype=float)
    for i in ITEMS:
        g = i.stress_group
        if g in scenario["runoff"]:
            outflows += i.amount * scenario["runoff"][g] * profile
        if g == "interbank_assets":
            matured = i.amount * np.minimum(days / (i.maturity * 365), 1.0)
            inflows += matured * (1 - scenario["placement_delay"])
        if g == "loans":
            # contractual repayments accrue evenly; only the non-renewed part is cash in
            inflows += i.amount * i.share_30d * (days / 30) * (1 - LOAN_ROLLOVER)
    return pd.DataFrame({"day": days, "outflows": outflows, "inflows": inflows,
                         "buffer": buffer0 + inflows - outflows}).set_index("day")


def survival_days(path: pd.DataFrame) -> int | None:
    """First day the buffer turns negative; None if the bank survives the horizon."""
    neg = path.index[path["buffer"] < 0]
    return int(neg[0]) if len(neg) else None


def stress_summary() -> pd.DataFrame:
    rows = []
    for name, sc in STRESS_SCENARIOS.items():
        p = survival(sc)
        d = survival_days(p)
        rows.append({"scenario": name, "survival_days": d if d is not None else f">{HORIZON}",
                     "buffer_day0": p["buffer"].iloc[0], "buffer_day30": p["buffer"].loc[30],
                     "buffer_day90": p["buffer"].loc[HORIZON], "min_buffer": p["buffer"].min(),
                     "outflows_90d": p["outflows"].iloc[-1], "inflows_90d": p["inflows"].iloc[-1],
                     # extra HQLA needed to stay positive for 30 days (risk appetite) and 90 days
                     "hqla_gap_30d": max(0.0, -p["buffer"].loc[:30].min()),
                     "hqla_gap_90d": max(0.0, -p["buffer"].min())})
    return pd.DataFrame(rows)
