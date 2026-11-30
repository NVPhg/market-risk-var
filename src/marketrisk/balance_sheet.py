"""An illustrative USD 10bn commercial bank balance sheet.

One table drives the IRRBB, LCR, NSFR and liquidity-stress modules, the way
a bank's ALM system feeds several regulatory engines from the same positions.
The sizes, spreads and behavioural assumptions are illustrative, chosen to
look like a typical retail-funded commercial bank; they are not a real bank.

Regulatory factors follow Basel III: LCR (BCBS 238) run-off, inflow and HQLA
haircuts; NSFR (BCBS 295) available and required stable funding factors.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Item:
    name: str
    side: str                 # "asset", "liability", "equity", "off"
    amount: float             # USD million
    rate_type: str            # "fixed", "floating", "nmd" (non-maturity deposit), "none"
    maturity: float = 0.0     # years (fixed: final maturity; floating: final maturity)
    reset: float = 0.0        # years between rate resets (floating)
    amortising: bool = False
    freq: int = 2             # payments per year
    spread: float = 0.0       # over the Treasury curve (decimal)
    # Non-maturity deposits (behavioural)
    core_share: float = 0.0   # stable, rate-insensitive part
    core_avg_maturity: float = 0.0
    beta: float = 0.0         # share of a market rate move passed to the deposit rate
    # LCR
    hqla: str | None = None   # "L1", "L2A", "L2B"
    lcr_rate: float = 0.0     # outflow run-off or inflow rate
    share_30d: float = 0.0    # share contractually maturing within 30 days
    # NSFR
    nsfr_factor: float = 0.0  # ASF factor (funding) or RSF factor (assets, off-balance)
    # Liquidity stress group
    stress_group: str = ""


ITEMS = [
    # ---------------------------------------------------------------- assets
    Item("Cash and central bank reserves", "asset", 500, "floating", maturity=0.0, reset=1 / 365,
         hqla="L1", nsfr_factor=0.0),
    Item("Government bonds", "asset", 1000, "fixed", maturity=4.0, freq=2,
         hqla="L1", nsfr_factor=0.05),
    Item("Agency bonds", "asset", 300, "fixed", maturity=5.0, freq=2, spread=0.003,
         hqla="L2A", nsfr_factor=0.15),
    Item("Corporate bonds (AA)", "asset", 150, "fixed", maturity=4.0, freq=2, spread=0.008,
         hqla="L2B", nsfr_factor=0.50),
    Item("Interbank placements", "asset", 600, "fixed", maturity=0.25, freq=1, spread=0.001,
         lcr_rate=1.0, share_30d=0.35, nsfr_factor=0.15, stress_group="interbank_assets"),
    Item("Corporate loans (floating)", "asset", 3200, "floating", maturity=5.0, reset=0.25, freq=4,
         spread=0.025, lcr_rate=0.5, share_30d=0.03, nsfr_factor=0.85, stress_group="loans"),
    Item("Consumer loans", "asset", 1400, "fixed", maturity=3.0, amortising=True, freq=4,
         spread=0.06, lcr_rate=0.5, share_30d=0.025, nsfr_factor=0.85, stress_group="loans"),
    Item("Residential mortgages", "asset", 2550, "fixed", maturity=15.0, amortising=True, freq=4,
         spread=0.018, lcr_rate=0.5, share_30d=0.006, nsfr_factor=0.65, stress_group="loans"),
    Item("Fixed and other assets", "asset", 300, "none", nsfr_factor=1.0),
    # ---------------------------------------------------------------- liabilities
    Item("Retail deposits, stable", "liability", 2600, "nmd", core_share=0.80, core_avg_maturity=4.0,
         beta=0.30, spread=-0.005, lcr_rate=0.05, nsfr_factor=0.95, stress_group="retail_stable"),
    Item("Retail deposits, less stable", "liability", 1600, "nmd", core_share=0.60,
         core_avg_maturity=3.0, beta=0.50, spread=-0.004, lcr_rate=0.10, nsfr_factor=0.90,
         stress_group="retail_less_stable"),
    Item("Retail term deposits", "liability", 1800, "fixed", maturity=0.75, freq=1, spread=-0.003,
         lcr_rate=0.10, share_30d=0.12, nsfr_factor=0.90, stress_group="retail_term"),
    Item("Corporate operational deposits", "liability", 900, "nmd", core_share=0.40,
         core_avg_maturity=2.0, beta=0.40, spread=-0.006, lcr_rate=0.25, nsfr_factor=0.50,
         stress_group="corporate_operational"),
    Item("Corporate non-operational deposits", "liability", 1000, "nmd", core_share=0.30,
         core_avg_maturity=1.0, beta=0.70, spread=-0.003, lcr_rate=0.40, nsfr_factor=0.50,
         stress_group="corporate_non_operational"),
    Item("Interbank borrowing", "liability", 500, "fixed", maturity=1 / 12, freq=1, spread=0.0015,
         lcr_rate=1.0, share_30d=1.0, nsfr_factor=0.0, stress_group="interbank_liabilities"),
    Item("Senior bonds issued", "liability", 700, "fixed", maturity=3.0, freq=2, spread=0.010,
         nsfr_factor=1.0),
    # ---------------------------------------------------------------- equity
    Item("Tier 1 capital", "equity", 900, "none", nsfr_factor=1.0),
    # ---------------------------------------------------------------- off-balance sheet
    Item("Undrawn committed credit lines", "off", 1500, "none", lcr_rate=0.10, nsfr_factor=0.05,
         stress_group="credit_lines"),
]


def items(side: str | None = None) -> list[Item]:
    return [i for i in ITEMS if side is None or i.side == side]


def tier1() -> float:
    return sum(i.amount for i in items("equity"))


def check_balanced() -> float:
    assets = sum(i.amount for i in items("asset"))
    funding = sum(i.amount for i in items("liability")) + tier1()
    return assets - funding
