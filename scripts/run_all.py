"""Run the full analysis: snapshot VaR/ES, backtest, stress tests, figures.

Usage:  python scripts/run_all.py [--download]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from marketrisk import backtest as bt  # noqa: E402
from marketrisk import var as vr  # noqa: E402
from marketrisk.data import FACTORS, download, factor_changes, load_levels  # noqa: E402
from marketrisk.portfolio import (POSITIONS, Book, BookSpec, bs_call, bs_put,  # noqa: E402
                                  changes_from_frame, state_from_frame, state_from_row)
from marketrisk.stress import all_scenarios  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
WINDOW = 500          # historical window (days), about 2 years
SVAR_WINDOW = 250     # stressed VaR window (Basel 2.5)
LAM = 0.94            # RiskMetrics decay
A_VAR, A_ES = 0.99, 0.975
N_MC = 100_000


def snapshot(levels: pd.DataFrame, changes: pd.DataFrame, ewma_c, ewma_v) -> dict:
    """Risk of today's book under each model."""
    spec = BookSpec()
    base = state_from_row(levels.iloc[-1])
    book = Book(base, spec)
    ch = changes.to_numpy()
    hist = changes.iloc[-WINDOW:]

    res = {"valuation_date": str(levels.index[-1].date()),
           "levels": {f: round(base[f], 6) for f in FACTORS},
           "positions": {p: float(v) for p, v in book.position_values(base).items()}}
    res["book_value"] = sum(res["positions"].values())

    # --- sensitivities
    d = book.deltas()
    s, k, t, r, sig = base["spx"], book.put_strike, spec.put_maturity, base["ust2y"], base["vix"] / 100
    from scipy.stats import norm
    d1 = (np.log(s / k) + (r + 0.5 * sig**2) * t) / (sig * np.sqrt(t))
    put_delta = norm.cdf(d1) - 1
    put_gamma = norm.pdf(d1) / (s * sig * np.sqrt(t))
    put_vega = s * norm.pdf(d1) * np.sqrt(t)
    sens = {}
    for name, cpn, y, mat, notional in [("ust2y", book.coupon2, base["ust2y"], 2.0, spec.ust2y_notional),
                                        ("ust10y", book.coupon10, base["ust10y"], 10.0, spec.ust10y_notional)]:
        from marketrisk.portfolio import bond_price
        p0 = bond_price(cpn, y, mat)
        up, dn = bond_price(cpn, y + 1e-4, mat), bond_price(cpn, y - 1e-4, mat)
        sens[name] = {"dv01_usd": float(notional * (dn - up) / 2),
                      "modified_duration": float((dn - up) / (2 * p0 * 1e-4)),
                      "convexity": float((up + dn - 2 * p0) / (p0 * 1e-8))}
    sens["put"] = {"delta_per_unit": float(-put_delta), "gamma_per_unit": float(-put_gamma),
                   "vega_usd_per_vol_pt": float(-book.put_units * put_vega / 100),
                   "delta_usd_per_1pct_spx": float(-book.put_units * put_delta * s * 0.01),
                   "premium_usd": float(book.put_units * bs_put(s, k, t, r, sig))}
    sens["factor_deltas_usd_per_unit"] = dict(zip(FACTORS, map(float, d)))
    sens["usd_per_1pct_spx"] = float(d[0] * 0.01)
    sens["usd_per_1bp_ust2y"] = float(d[2] * 1e-4)
    sens["usd_per_1bp_ust10y"] = float(d[3] * 1e-4)
    res["sensitivities"] = sens

    models = {}
    # 1. Historical simulation, full revaluation
    pnl_hs = book.pnl(changes_from_frame(hist))
    models["Historical simulation"] = pnl_hs
    # 2. Filtered HS (EWMA-rescaled), full revaluation
    n = len(ch)
    idx = np.arange(n - WINDOW, n)
    fhs = vr.filtered_scenarios(ch, ewma_v, idx, n - 1)
    pnl_fhs = book.pnl({f: fhs[:, i] for i, f in enumerate(FACTORS)})
    models["Filtered HS (EWMA)"] = pnl_fhs
    # 3. Monte Carlo Student-t(5) with EWMA covariance, full revaluation
    sims = vr.mc_student_t(ewma_c[-1], N_MC)
    pnl_mc = book.pnl({f: sims[:, i] for i, f in enumerate(FACTORS)})
    models["Monte Carlo t(5), EWMA cov"] = pnl_mc

    table = []
    for name, pnl in models.items():
        v99, _ = vr.empirical_var_es(pnl, A_VAR)
        v975, e975 = vr.empirical_var_es(pnl, A_ES)
        table.append({"model": name, "revaluation": "Full", "var_99": float(v99),
                      "var_975": float(v975), "es_975": float(e975)})
    # 4./5. Delta-normal with sample and EWMA covariance
    for name, cov in [("Delta-normal, 500d sample cov", np.cov(hist.to_numpy().T)),
                      ("Delta-normal, EWMA cov", ewma_c[-1])]:
        sigma = vr.portfolio_sigma(d, cov)
        v99, _ = vr.normal_var_es(sigma, A_VAR)
        v975, e975 = vr.normal_var_es(sigma, A_ES)
        table.append({"model": name, "revaluation": "Delta (linear)", "var_99": float(v99),
                      "var_975": float(v975), "es_975": float(e975)})
    table = pd.DataFrame(table)
    table["var_99_10d"] = table["var_99"] * np.sqrt(10)
    table["es_975_10d"] = table["es_975"] * np.sqrt(10)
    res["models"] = table.to_dict(orient="records")
    table.to_csv(OUT / "var_es_models.csv", index=False)

    # Normal-delta vs full revaluation on the same scenarios (non-linearity of the put and bonds)
    delta_pnl = changes_from_frame(hist)
    lin = sum(d[i] * delta_pnl[f] for i, f in enumerate(FACTORS))
    res["hs_delta_vs_full"] = {"full_var_99": float(vr.empirical_var_es(pnl_hs, A_VAR)[0]),
                               "delta_var_99": float(vr.empirical_var_es(lin, A_VAR)[0])}

    # --- standalone HS VaR by position and diversification
    by_pos = book.pnl(changes_from_frame(hist), by_position=True)
    standalone = {p: float(vr.empirical_var_es(by_pos[p], A_VAR)[0]) for p in POSITIONS}
    res["standalone_var_99"] = standalone
    res["diversification_benefit"] = sum(standalone.values()) - table.loc[0, "var_99"]

    # --- component VaR (EWMA delta-normal, Euler allocation by factor)
    comp = vr.component_var(d, ewma_c[-1], A_VAR)
    res["component_var_99"] = dict(zip(FACTORS, map(float, comp)))

    # --- stressed VaR: worst 250-day window in the sample for today's book
    pnl_all = book.pnl(changes_from_frame(changes))
    losses = pd.Series(-pnl_all, index=changes.index)
    roll = losses.rolling(SVAR_WINDOW).quantile(A_VAR)
    end = roll.idxmax()
    start = changes.index[changes.index.get_loc(end) - SVAR_WINDOW + 1]
    res["stressed_var_99"] = {"value": float(roll.max()), "window_start": str(start.date()),
                              "window_end": str(end.date()),
                              "value_10d": float(roll.max() * np.sqrt(10))}
    res["_pnl_hs"] = pnl_hs
    res["_pnl_mc"] = pnl_mc
    res["_book"] = book
    return res


def run_backtest(levels: pd.DataFrame, changes: pd.DataFrame, ewma_c, ewma_v) -> tuple[pd.DataFrame, dict]:
    """Daily 1-day VaR/ES forecasts vs next-day hypothetical P&L of a static book.

    Every day the book is re-set to the same USD positions at that day's prices,
    the models forecast tomorrow's loss, and tomorrow's actual factor moves give
    the realised (hypothetical) P&L.
    """
    ch = changes.to_numpy()
    lv = levels.loc[changes.index]
    n = len(ch)
    days = np.arange(WINDOW, n - 1)                     # forecast made at close of day i
    base = state_from_frame(lv.iloc[days])
    book = Book(base)

    realised = book.pnl({f: ch[days + 1, j][:, None] for j, f in enumerate(FACTORS)})[:, 0]
    win = days[:, None] - WINDOW + 1 + np.arange(WINDOW)[None, :]

    out = pd.DataFrame({"pnl": realised}, index=changes.index[days + 1])

    # Historical simulation
    pnl_hs = book.pnl({f: ch[win, j] for j, f in enumerate(FACTORS)})
    out["HS_var99"], _ = vr.empirical_var_es(pnl_hs, A_VAR)
    out["HS_var975"], out["HS_es975"] = vr.empirical_var_es(pnl_hs, A_ES)
    del pnl_hs

    # Filtered HS
    sc = vr.filtered_scenarios(ch, ewma_v, win, days)
    pnl_fhs = book.pnl({f: sc[..., j] for j, f in enumerate(FACTORS)})
    out["FHS_var99"], _ = vr.empirical_var_es(pnl_fhs, A_VAR)
    out["FHS_var975"], out["FHS_es975"] = vr.empirical_var_es(pnl_fhs, A_ES)
    del pnl_fhs, sc

    # Delta-normal: sample covariance of the window, and EWMA
    deltas = book.deltas()[:, 0, :]                     # (n_days, 6)
    sample_cov = np.stack([np.cov(ch[w].T) for w in win])
    for tag, cov in [("DN", sample_cov), ("EWMA", ewma_c[days])]:
        sigma = vr.portfolio_sigma(deltas, cov)
        out[f"{tag}_var99"], _ = vr.normal_var_es(sigma, A_VAR)
        out[f"{tag}_var975"], out[f"{tag}_es975"] = vr.normal_var_es(sigma, A_ES)

    labels = {"HS": "Historical simulation", "FHS": "Filtered HS (EWMA)",
              "DN": "Delta-normal, 500d sample cov", "EWMA": "Delta-normal, EWMA cov"}
    rows = []
    for tag, label in labels.items():
        exc = (out["pnl"] < -out[f"{tag}_var99"]).to_numpy()
        out[f"{tag}_exc"] = exc
        k = bt.kupiec_pof(exc, 1 - A_VAR)
        c = bt.christoffersen(exc, 1 - A_VAR)
        roll = bt.rolling_exceptions(exc, 250)
        zones = pd.Series([bt.traffic_light(int(x))[0] for x in roll]).value_counts(normalize=True)
        last_zone, plus = bt.traffic_light(int(roll[-1]))
        z2 = bt.acerbi_szekely_z2(out["pnl"].to_numpy(), out[f"{tag}_var975"].to_numpy(),
                                  out[f"{tag}_es975"].to_numpy(), 1 - A_ES)
        rows.append({"model": label, "days": k["days"], "exceptions_99": k["exceptions"],
                     "expected_99": k["expected"], "exception_rate": k["rate"],
                     "kupiec_p": k["p_value"], "christoffersen_ind_p": c["p_ind"],
                     "cc_p": c["p_cc"], "back_to_back_exceptions": c["n11"],
                     "last_250d_exceptions": int(roll[-1]), "last_250d_zone": last_zone,
                     "plus_factor": plus,
                     "share_green": float(zones.get("Green", 0)),
                     "share_yellow": float(zones.get("Yellow", 0)),
                     "share_red": float(zones.get("Red", 0)),
                     "max_250d_exceptions": int(roll.max()),
                     "es_z2": z2, "avg_var99": float(out[f"{tag}_var99"].mean())})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "backtest_summary.csv", index=False)
    out.to_csv(OUT / "backtest_daily.csv")
    return out, {"summary": summary.to_dict(orient="records"),
                 "start": str(out.index[0].date()), "end": str(out.index[-1].date())}


def run_stress(changes: pd.DataFrame, book: Book) -> pd.DataFrame:
    rows = []
    for name, (kind, shock) in all_scenarios(changes).items():
        by_pos = book.pnl(shock, by_position=True)
        row = {"scenario": name, "type": kind}
        row.update({f"move_{f}": shock[f] for f in FACTORS})
        row.update({f"pnl_{p}": float(by_pos[p]) for p in POSITIONS})
        row["pnl_total"] = float(sum(by_pos.values()))
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("pnl_total")
    df.to_csv(OUT / "stress_tests.csv", index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="refresh data from FRED")
    args = ap.parse_args()
    if args.download:
        download(RAW)
    OUT.mkdir(exist_ok=True)

    levels = load_levels(RAW)
    changes = factor_changes(levels)
    ch = changes.to_numpy()
    ewma_c = vr.ewma_cov(ch, LAM)
    ewma_v = vr.ewma_vol(ch, LAM)

    snap = snapshot(levels, changes, ewma_c, ewma_v)
    daily, bt_res = run_backtest(levels, changes, ewma_c, ewma_v)
    stress = run_stress(changes, snap["_book"])

    from plots import make_all  # local module in scripts/
    make_all(ROOT / "figures", snap, daily, bt_res, stress)

    results = {k: v for k, v in snap.items() if not k.startswith("_")}
    results["data"] = {"first_date": str(levels.index[0].date()), "last_date": str(levels.index[-1].date()),
                       "days": len(levels)}
    results["backtest"] = bt_res
    results["stress"] = stress[["scenario", "type", "pnl_total"]].to_dict(orient="records")
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=float))
    print(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
