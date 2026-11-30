"""Banking-book and regulatory modules: IRRBB, LCR/NSFR, liquidity stress, FRTB ES.

Usage:  python scripts/run_bank.py      (run scripts/run_all.py first for the stressed window)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from marketrisk import frtb, irrbb  # noqa: E402
from marketrisk import liquidity as lq  # noqa: E402
from marketrisk.balance_sheet import ITEMS, check_balanced  # noqa: E402
from marketrisk.curve import SCENARIOS, load_curve  # noqa: E402
from marketrisk.data import factor_changes, load_levels  # noqa: E402
from marketrisk.portfolio import Book, state_from_row  # noqa: E402
from plots_bank import make_all  # noqa: E402

RAW, OUT = ROOT / "data" / "raw", ROOT / "outputs"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    assert abs(check_balanced()) < 1e-9, "balance sheet does not balance"
    levels = load_levels(RAW)
    changes = factor_changes(levels)
    val_date = str(levels.index[-1].date())
    curve = load_curve(RAW, val_date)

    # ---- IRRBB
    irr = irrbb.summary(curve)
    hedge = irrbb.hedge_to_target(curve)
    gap = irrbb.repricing_gap(curve)
    irr["_de"].to_csv(OUT / "irrbb_delta_eve_by_item.csv")
    irr["_dn"].to_csv(OUT / "irrbb_delta_nii_by_item.csv")
    gap.to_csv(OUT / "irrbb_repricing_gap.csv")

    # ---- Liquidity
    lcr = lq.lcr()
    nsfr = lq.nsfr()
    stress = lq.stress_summary()
    paths = {name: lq.survival(sc) for name, sc in lq.STRESS_SCENARIOS.items()}
    stress.to_csv(OUT / "liquidity_stress.csv", index=False)

    # ---- FRTB ES with liquidity horizons, stressed window from the stressed-VaR search
    prev = json.loads((OUT / "results.json").read_text())
    sw = prev["stressed_var_99"]
    book = Book(state_from_row(levels.iloc[-1]))
    fr = frtb.frtb_es(book, changes, sw["window_start"], sw["window_end"])

    make_all(ROOT / "figures", irr, hedge, gap, lcr, nsfr, paths, fr, curve)

    res = {
        "valuation_date": val_date,
        "curve": dict(zip(map(float, curve.tenors), map(float, curve.rates))),
        "balance_sheet": [{"name": i.name, "side": i.side, "amount": i.amount} for i in ITEMS],
        "irrbb": {k: v for k, v in irr.items() if not k.startswith("_")},
        "irrbb_hedge": hedge,
        "lcr": {k: v for k, v in lcr.items()},
        "nsfr": nsfr,
        "liquidity_stress": stress.to_dict(orient="records"),
        "frtb": fr,
    }
    (OUT / "bank_results.json").write_text(json.dumps(res, indent=2, default=lambda o: float(o)
                                                      if isinstance(o, (np.floating, np.integer)) else str(o)))
    pd.set_option("display.width", 200)
    print(f"Valuation date {val_date}")
    print(f"Delta EVE (% Tier 1): " + ", ".join(f"{s} {irr['delta_eve_pct_tier1'][s]:+.1%}" for s in SCENARIOS))
    print(f"Outlier: {irr['outlier']}  ->  payer swap {hedge['notional']:.0f}m brings worst to "
          f"{hedge['worst_after_pct_tier1']:+.1%}")
    print(f"Delta NII (% base NII {irr['base_nii']:.0f}m): "
          + ", ".join(f"{s} {irr['delta_nii_pct_base'][s]:+.1%}" for s in SCENARIOS))
    print(f"LCR {lcr['lcr']:.1%}  NSFR {nsfr['nsfr']:.1%}")
    print(stress.round(0).to_string(index=False))
    print(f"FRTB ES: sqrt10 {fr['es_1d_sqrt10']/1e6:.2f}m | 10d {fr['es_10d_overlapping']/1e6:.2f}m | "
          f"LH current {fr['es_lh_current']/1e6:.2f}m | LH stressed {fr['es_lh_stressed']/1e6:.2f}m")


if __name__ == "__main__":
    main()
