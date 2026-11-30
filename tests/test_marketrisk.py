import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from marketrisk import backtest as bt  # noqa: E402
from marketrisk import var as vr  # noqa: E402
from marketrisk.data import FACTORS  # noqa: E402
from marketrisk.portfolio import Book, bond_price, bs_call, bs_put  # noqa: E402

BASE = {"spx": 5000.0, "vix": 20.0, "ust2y": 0.04, "ust10y": 0.045, "eurusd": 1.1, "usdjpy": 150.0}
ZERO = {f: 0.0 for f in FACTORS}


def test_bond_issued_at_par_prices_to_one():
    assert bond_price(0.05, 0.05, 10.0) == pytest.approx(1.0)
    assert bond_price(0.0, 0.0, 2.0) == pytest.approx(1.0)


def test_bond_price_falls_when_yield_rises():
    assert bond_price(0.05, 0.06, 10.0) < 1.0 < bond_price(0.05, 0.04, 10.0)


def test_put_call_parity():
    s, k, t, r, sig = 100.0, 95.0, 0.5, 0.03, 0.25
    assert bs_call(s, k, t, r, sig) - bs_put(s, k, t, r, sig) == pytest.approx(s - k * np.exp(-r * t))


def test_book_has_no_pnl_without_moves():
    assert Book(BASE).pnl(ZERO) == pytest.approx(0.0, abs=1e-6)


def test_short_put_loses_more_than_linear_on_a_crash():
    book = Book(BASE)
    crash = dict(ZERO, spx=np.log(0.8))
    full = book.pnl(crash)
    linear = book.deltas()[0] * np.log(0.8)
    assert full < linear  # short gamma: the delta approximation understates the loss


def test_empirical_var_es_match_normal_quantiles():
    x = np.random.default_rng(0).standard_normal(1_000_000)
    v, e = vr.empirical_var_es(x, 0.975)
    v_n, e_n = vr.normal_var_es(1.0, 0.975)
    assert v == pytest.approx(norm.ppf(0.975), abs=0.01)
    assert e == pytest.approx(e_n, abs=0.01)
    assert v_n == pytest.approx(1.95996, abs=1e-4)
    assert e_n == pytest.approx(2.3378, abs=1e-3)


def test_component_var_sums_to_total():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((500, 4))
    cov = np.cov(a.T)
    d = np.array([3.0, -1.0, 2.0, 0.5])
    total, _ = vr.normal_var_es(vr.portfolio_sigma(d, cov), 0.99)
    assert vr.component_var(d, cov, 0.99).sum() == pytest.approx(total)


def test_fhs_with_constant_vol_returns_raw_changes():
    rng = np.random.default_rng(2)
    ch = rng.standard_normal((50, 3))
    vol = np.ones((50, 3))
    idx = np.arange(10, 40)
    assert np.allclose(vr.filtered_scenarios(ch, vol, idx, 49), ch[idx])


def test_kupiec_accepts_exact_coverage_and_rejects_double():
    exc = np.zeros(1000, dtype=bool)
    exc[::100] = True                       # 10 exceptions = 1%
    assert bt.kupiec_pof(exc, 0.01)["lr"] == pytest.approx(0.0, abs=1e-9)
    exc2 = np.zeros(1000, dtype=bool)
    exc2[::40] = True                       # 25 exceptions = 2.5%
    assert bt.kupiec_pof(exc2, 0.01)["p_value"] < 0.01


def test_christoffersen_flags_clustered_exceptions():
    clustered = np.zeros(1000, dtype=bool)
    clustered[500:510] = True
    spread = np.zeros(1000, dtype=bool)
    spread[::100] = True
    assert bt.christoffersen(clustered, 0.01)["p_ind"] < 0.01
    assert bt.christoffersen(spread, 0.01)["p_ind"] > 0.05


def test_traffic_light_zones():
    assert bt.traffic_light(4) == ("Green", 0.0)
    assert bt.traffic_light(5) == ("Yellow", 0.40)
    assert bt.traffic_light(9) == ("Yellow", 0.85)
    assert bt.traffic_light(10) == ("Red", 1.0)


def test_z2_is_zero_when_es_is_right():
    rng = np.random.default_rng(3)
    pnl = rng.standard_normal(2_000_000)
    v, e = vr.normal_var_es(1.0, 0.975)
    z2 = bt.acerbi_szekely_z2(pnl, np.full_like(pnl, v), np.full_like(pnl, e), 0.025)
    assert z2 == pytest.approx(0.0, abs=0.02)
