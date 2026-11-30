import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from marketrisk import frtb, irrbb  # noqa: E402
from marketrisk import liquidity as lq  # noqa: E402
from marketrisk.balance_sheet import Item, check_balanced  # noqa: E402
from marketrisk.curve import Curve, basel_shock  # noqa: E402
from marketrisk.data import FACTORS  # noqa: E402
from marketrisk.portfolio import Book  # noqa: E402

FLAT = Curve(np.array([0.25, 30.0]), np.array([0.04, 0.04]))
BASE = {"spx": 5000.0, "vix": 20.0, "ust2y": 0.04, "ust10y": 0.045, "eurusd": 1.1, "usdjpy": 150.0}


def test_balance_sheet_balances():
    assert check_balanced() == pytest.approx(0.0)


def test_basel_shock_shapes():
    assert basel_shock(5.0, "Parallel up") == pytest.approx(0.02)
    assert basel_shock(0.0, "Short rates up") == pytest.approx(0.03)
    assert basel_shock(100.0, "Short rates up") == pytest.approx(0.0, abs=1e-9)
    assert basel_shock(0.0, "Steepener") == pytest.approx(-0.65 * 0.03)
    assert basel_shock(100.0, "Steepener") == pytest.approx(0.9 * 0.015, abs=1e-9)


def test_post_shock_floor():
    low = Curve(np.array([0.25, 30.0]), np.array([0.005, 0.005]))
    assert low.shocked_rate(0.25, "Parallel down") >= -0.01 + 0.0005 * 0.25 - 1e-12


def test_fixed_asset_loses_value_when_rates_rise():
    bond = Item("bond", "asset", 100, "fixed", maturity=10, freq=2)
    t, cf, _ = irrbb.cash_flows(bond, FLAT)
    pv0 = np.sum(cf * FLAT.df(t))
    pv_up = np.sum(cf * FLAT.df(t, "Parallel up"))
    assert pv0 == pytest.approx(100, rel=0.01)
    assert pv_up < pv0


def test_floating_item_is_nearly_rate_insensitive():
    loan = Item("loan", "asset", 100, "floating", maturity=5, reset=0.25)
    t, cf, _ = irrbb.cash_flows(loan, FLAT)
    change = np.sum(cf * (FLAT.df(t, "Parallel up") - FLAT.df(t)))
    assert abs(change) < 0.3


def test_lcr_and_nsfr_match_hand_calculation():
    assert lq.lcr()["lcr"] == pytest.approx(1830 / 1303.45, rel=1e-6)
    assert lq.nsfr()["nsfr"] == pytest.approx(8080 / 6202.5, rel=1e-6)


def test_business_as_usual_survives_and_buffer_starts_at_hqla():
    p = lq.survival(lq.STRESS_SCENARIOS["Business as usual"])
    assert lq.survival_days(p) is None
    assert p["buffer"].iloc[0] == pytest.approx(lq.lcr()["hqla"])


def test_hedge_hits_target():
    h = irrbb.hedge_to_target(FLAT, target_pct=0.10)
    worst = min(h["delta_eve_after"].values())
    s = irrbb.summary(FLAT)
    if s["worst_delta_eve"] < -0.10 * s["tier1"]:
        assert worst / s["tier1"] == pytest.approx(-0.10, abs=1e-6)


def test_lh_cascade_adds_nothing_when_long_horizon_factor_is_still():
    rng = np.random.default_rng(0)
    shocks = pd.DataFrame(rng.normal(0, 0.01, (300, len(FACTORS))), columns=FACTORS)
    shocks[["ust2y", "ust10y"]] *= 0.1
    shocks["vix"] = 0.0
    book = Book(BASE)
    res = frtb.lh_adjusted_es(book, shocks)
    assert res["es"] == pytest.approx(res["terms"][0]["es"], rel=1e-6)
