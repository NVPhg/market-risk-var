# Market Risk VaR & Expected Shortfall Engine

A Python engine that measures the market risk of a USD 100 million multi-asset trading book. The book holds equities, government bonds, FX and a short option. The engine runs five VaR/ES models, backtests them over 8 years of daily data with the regulatory tests, and stress-tests the book under historical and hypothetical scenarios.

All data are public daily series from FRED (Dec 2016 – Nov 2026, 2,507 trading days), so every number below can be reproduced with one command.

**Key results (valuation date 20 Nov 2026)**

- **1-day 99% VaR ranges from USD 1.01m to 2.63m across models.** Historical simulation gives 1.14m. Filtered HS gives 2.63m because it rescales history to today's high volatility (VIX at 35.9).
- **Backtest over 2,005 days (Nov 2018 – Nov 2026):** historical simulation has the right number of exceptions (21 vs 20 expected, Kupiec p = 0.83), but they cluster in crises (Christoffersen p < 0.001). Filtered HS fixes the clustering (p = 0.50) and is the only model that passes every test.
- **Delta-normal VaR fails:** 45 exceptions vs 20 expected, and 27% of the time in the Basel red zone. Fat tails and the short put's negative gamma are not captured by a linear normal model.
- **Worst stress scenario:** a replay of the COVID-19 crash loses USD 13.0m, 11× the 1-day HS VaR. In the 2022 rate shock bonds fell together with equities, so the usual hedge failed and the book lost 10.3m.

---

## The trading book

| Position | Size | Risk factor | Pricing |
|---|---|---|---|
| S&P 500 index | USD 25m long | `spx` (log return) | Linear |
| 2-year US Treasury | USD 30m notional, par coupon | `ust2y` (yield change) | Full bond repricing |
| 10-year US Treasury | USD 25m notional, par coupon | `ust10y` (yield change) | Full bond repricing |
| EUR cash | USD 10m equivalent | `eurusd` (log return) | Linear |
| JPY cash | USD 10m equivalent | `usdjpy` (log return) | Linear |
| Short S&P 500 put | USD 20m notional, 3-month, strike 90% of spot | `spx`, `vix`, `ust2y` | Black–Scholes, VIX as implied vol |

Every scenario revalues each position in full; no Taylor approximation is used except in the delta-normal models. Revaluation is instantaneous, so the bonds do not roll down and the option keeps its time value over the 1-day horizon.

**Sensitivities on the valuation date**

| Measure | Value |
|---|---|
| Equity delta (incl. short put) | USD +296k per 1% S&P 500 move |
| 2y bond: DV01 / modified duration / convexity | USD 5.7k / 1.89 / 4.6 |
| 10y bond: DV01 / modified duration / convexity | USD 19.6k / 7.82 / 74.0 |
| Short put: delta / vega | +0.23 per unit (USD 46k per 1%) / USD −30k per vol point |

## VaR and Expected Shortfall

![P&L distribution](figures/pnl_distribution.png)

| Model | Revaluation | VaR 99% 1d | ES 97.5% 1d | VaR 99% 10d | ES 97.5% 10d |
|---|---|---:|---:|---:|---:|
| Historical simulation (500 days) | Full | 1.14 | 1.29 | 3.62 | 4.09 |
| Filtered HS (EWMA λ = 0.94) | Full | 2.63 | 2.88 | 8.32 | 9.09 |
| Monte Carlo, Student-t(5), EWMA cov, 100k paths | Full | 1.65 | 1.74 | 5.21 | 5.50 |
| Delta-normal, 500-day sample cov | Linear | 1.01 | 1.02 | 3.19 | 3.21 |
| Delta-normal, EWMA cov | Linear | 1.32 | 1.33 | 4.19 | 4.21 |

USD million. 10-day figures use √10 scaling. ES at 97.5% is the FRTB measure that replaced 99% VaR under Basel III.

- **Non-linearity:** on the same 500 historical scenarios, a delta (linear) approximation gives a 99% VaR of 1.01m against 1.14m with full revaluation. The approximation understates the risk by 11%, almost all of it from the short put.
- **Stressed VaR (Basel 2.5):** the worst 250-day window for today's book runs from Jun 2019 to Jun 2020, which covers COVID. Over that window the 99% VaR is 2.17m (1-day) and 6.85m (10-day).
- **Diversification:** the standalone position VaRs add up to 1.82m against a book VaR of 1.14m, a benefit of 0.67m. Treasuries hedge equities in most of the sample, so their component VaR is negative.

![Risk contribution](figures/risk_contribution.png)

## Backtesting

Each day from Nov 2018 to Nov 2026 the book is re-set to the same USD positions at that day's prices. Every model forecasts tomorrow's 99% VaR and 97.5% ES, and the forecast is compared with the P&L from tomorrow's actual market moves (hypothetical P&L).

![Backtest](figures/backtest.png)

| Model | Exceptions (exp. 20) | Kupiec POF p | Christoffersen ind. p | Time in red zone | ES test Z2 | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Historical simulation | 21 | 0.83 | < 0.001 | 0% | −0.15 | Right count, but exceptions cluster |
| **Filtered HS (EWMA)** | **21** | **0.83** | **0.50** | **0%** | **−0.01** | **Passes all tests** |
| Delta-normal, 500d | 45 | < 0.001 | < 0.001 | 27% | −0.85 | Rejected |
| Delta-normal, EWMA | 40 | < 0.001 | 0.05 | 1% | −0.89 | Rejected |

- **Kupiec (proportion of failures)** tests whether the exception rate is 1%.
- **Christoffersen (independence)** tests whether exceptions arrive in clusters. Historical simulation has 4 back-to-back exceptions (Feb and Mar 2020, Jun 2022, Apr 2025) because a 2-year window reacts slowly to a volatility spike.
- **Basel traffic light** counts exceptions in each rolling 250-day window: 0–4 is green, 5–9 is yellow (capital multiplier plus factor 0.40–0.85) and 10 or more is red.
- **Acerbi–Szekely Z2** backtests ES. Z2 should be near 0; values below −0.70 reject at 5%.

![Traffic light](figures/traffic_light.png)

## Stress testing

Historical scenarios apply the cumulative factor move of a past crisis window to today's book in one step. Hypothetical scenarios are designed shocks.

![Stress tests](figures/stress_tests.png)

| Scenario | Equity | 2y | 10y | FX | Put | **Total** |
|---|---:|---:|---:|---:|---:|---:|
| COVID-19 crash (19 Feb – 23 Mar 2020) | −8.48 | +0.66 | +1.63 | −0.05 | −6.77 | **−13.02** |
| 2022 rate shock (16 Aug – 12 Oct 2022) | −4.23 | −0.58 | −2.03 | −1.32 | −2.18 | **−10.33** |
| Equity −20%, VIX ×2.5 | −5.00 | 0 | 0 | 0 | −3.45 | **−8.45** |
| Q4 2018 sell-off | −4.91 | +0.17 | +0.82 | +0.16 | −4.12 | **−7.88** |
| Rates +200bp parallel | 0 | −1.11 | −3.57 | 0 | +0.03 | **−4.65** |
| Flight to quality (equity −15%, VIX ×2, rates −100bp) | −3.75 | +0.57 | +2.05 | 0 | −2.40 | **−3.52** |
| Bear steepener (2y +50bp, 10y +150bp) | 0 | −0.28 | −2.74 | 0 | +0.01 | **−3.01** |
| Yen carry unwind (31 Jul – 5 Aug 2024) | −1.52 | +0.23 | +0.62 | +0.57 | −2.08 | **−2.19** |
| USD +10% vs EUR and JPY | 0 | 0 | 0 | −1.82 | 0 | **−1.82** |

USD million.

**What the stress tests show**

- The short put loses USD 6.8m in the COVID replay, more than half of the equity loss, from a position that earns only USD 0.52m of premium. This is the cost of short gamma and short vega.
- Treasuries hedge an equity crash (COVID, flight to quality), but not an inflation shock: in 2022 rates and equities fell together.

## Methodology

| Component | Method |
|---|---|
| Risk factors | Log returns for S&P 500, VIX and FX; absolute changes for Treasury yields |
| Historical simulation | Last 500 days of joint factor moves applied to today's book, full revaluation |
| Filtered HS | Each past move is divided by its EWMA volatility forecast and multiplied by today's forecast (Hull–White / Barone-Adesi); the standardised vectors are resampled jointly to keep correlations |
| Monte Carlo | Multivariate Student-t (5 degrees of freedom) with EWMA covariance, 100,000 paths, full revaluation |
| Delta-normal | Factor deltas by central finite differences; σ = √(δ′Σδ); Euler component VaR |
| EWMA | RiskMetrics, λ = 0.94 |
| VaR / ES | Empirical quantile and tail mean for simulation models; closed form for the normal models |
| Backtests | Kupiec POF, Christoffersen independence and conditional coverage, Basel traffic light, Acerbi–Szekely Z2 |
| Stressed VaR | Rolling 250-day 99% VaR of today's book over the whole sample; worst window reported |

## Limitations

- **US and global factors, not Vietnamese ones.** There is no free daily history for VND government bond yields or USD/VND forwards, so the book uses US Treasuries, the S&P 500 and major FX pairs. The methods carry over unchanged to a VND book.
- **Proxies:** constant-maturity yields are used for the bonds, and the VIX is used as the implied volatility of every strike (no volatility skew).
- **Static, instantaneous revaluation:** there is no carry, roll-down or theta, and the P&L is hypothetical rather than actual.
- **√10 scaling** assumes independent daily moves. Overlapping 10-day returns or liquidity horizons (FRTB) would be more accurate.
- **No liquidity risk metrics** (LCR, NSFR) and **no banking-book rate risk** (IRRBB ΔEVE/ΔNII). These are natural next steps.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_all.py            # uses data/raw; add --download to refresh from FRED
pytest -q                            # 12 unit tests
```

```
├── data/raw/                # FRED CSVs: SP500, VIXCLS, DGS2, DGS10, DEXUSEU, DEXJPUS
├── src/marketrisk/
│   ├── data.py              # loading, alignment, factor changes
│   ├── portfolio.py         # book, bond and Black–Scholes pricing, deltas
│   ├── var.py               # HS, FHS, Monte Carlo, delta-normal, EWMA, component VaR
│   ├── backtest.py          # Kupiec, Christoffersen, traffic light, Z2
│   └── stress.py            # historical and hypothetical scenarios
├── scripts/run_all.py       # end-to-end run -> outputs/ and figures/
├── scripts/plots.py
├── tests/                   # pricing, VaR/ES and backtest unit tests
├── outputs/                 # results.json, model, backtest and stress tables
└── figures/
```
