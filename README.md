# Market Risk VaR & Expected Shortfall Engine

A Python engine for the main risks a bank's integrated risk team measures. It has two parts:

1. **Trading book (market risk).** A USD 100 million multi-asset trading book holding equities, government bonds, FX and a short option. The engine runs five VaR/ES models, backtests them over 8 years of daily data with the regulatory tests, stress-tests the book, and computes FRTB Expected Shortfall with liquidity horizons.
2. **Banking book (ALM).** An illustrative USD 10bn commercial bank balance sheet is used to measure:
   - interest rate risk in the banking book (ΔEVE and ΔNII under the six Basel shocks, with a swap hedge);
   - the LCR and NSFR;
   - an ILAAP-style liquidity stress test with survival horizons.

Market data are public daily series from FRED (Dec 2016 – Nov 2026, 2,507 trading days), so every number below can be reproduced with two commands.

| Module | What it answers | Section |
|---|---|---|
| VaR / ES and backtesting | How much can the trading book lose in a day, and are the models right? | [VaR and ES](#var-and-expected-shortfall), [Backtesting](#backtesting) |
| Stress testing | What do past crises and designed shocks cost the book? | [Stress testing](#stress-testing) |
| FRTB ES | What is the 10-day ES with liquidity horizons, in a stressed period? | [FRTB](#frtb-expected-shortfall-with-liquidity-horizons) |
| IRRBB | How do rate shocks move the bank's economic value and income? | [IRRBB](#interest-rate-risk-in-the-banking-book-irrbb) |
| Liquidity | Is there enough HQLA and stable funding, and how long does the bank survive a run? | [Liquidity](#liquidity-risk-lcr-nsfr-and-survival-horizon) |

**Key results (valuation date 20 Nov 2026)**

- **1-day 99% VaR ranges from USD 1.01m to 2.63m across models.** Historical simulation gives 1.14m. Filtered HS gives 2.63m because it rescales history to today's high volatility (VIX at 35.9).
- **Backtest over 2,005 days (Nov 2018 – Nov 2026):** historical simulation has the right number of exceptions (21 vs 20 expected, Kupiec p = 0.83), but they cluster in crises (Christoffersen p < 0.001). Filtered HS fixes the clustering (p = 0.50) and is the only model that passes every test.
- **Delta-normal VaR fails:** 45 exceptions vs 20 expected, and 27% of the time in the Basel red zone. Fat tails and the short put's negative gamma are not captured by a linear normal model.
- **Worst stress scenario:** a replay of the COVID-19 crash loses USD 13.0m, 11× the 1-day HS VaR. In the 2022 rate shock bonds fell together with equities, so the usual hedge failed and the book lost 10.3m.
- **FRTB:** the liquidity-horizon ES is USD 2.55m on current data and 8.53m when calibrated to the stressed period (Jun 2019 – Jun 2020).
- **IRRBB:** a +200bp parallel shock cuts the economic value of equity by 23.7% of Tier 1 capital, above the 15% outlier threshold. Long fixed-rate mortgages are funded by deposits that reprice faster. A USD 863m 10-year payer swap brings the loss back to 10%, but the NII loss if rates fall becomes 2.7 times larger.
- **Liquidity:** the LCR is 140% and the NSFR 130%, but the bank survives only 29 days in the combined stress, against a 30-day risk appetite. It needs about USD 21m more HQLA to survive 30 days and 104m to survive 90 days.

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

## FRTB Expected Shortfall with liquidity horizons

Under FRTB's internal models approach, the 1-day × √10 shortcut is replaced by a 10-day ES at 97.5%, computed from overlapping 10-day shocks. Risk factors that take longer to exit add extra terms:

ES = √( ES_T(P)² + Σ_j ( ES_T(P, j) · √((LH_j − LH_{j−1}) / 10) )² )

| Risk factor | Liquidity horizon (MAR33.12) |
|---|---|
| S&P 500 (large-cap equity price), Treasury yields (USD), EUR/USD and USD/JPY | 10 days |
| VIX (large-cap equity volatility) | 20 days |

![FRTB ES](figures/frtb_es.png)

| Measure | USD million |
|---|---:|
| 1-day ES 97.5% × √10 (last 250 days) | 3.73 |
| 10-day ES 97.5%, overlapping shocks (last 250 days) | 2.49 |
| LH-adjusted ES, current period | 2.55 |
| **LH-adjusted ES, stressed period (Jun 2019 – Jun 2020)** | **8.53** |

- **√10 scaling is not neutral.** Over the last year, daily moves partly reversed within 10 days, so the shortcut overstates the true 10-day ES by 50%. In trending markets it does the opposite.
- **Volatility is the only 20-day factor in this book.** Its extra term is 0.52m (current) and 1.94m (stressed). Because the terms add in quadrature, it raises the total by only 0.05m and 0.22m.
- **Capital uses the stressed period.** The capital ES is 3.3× the current-period figure.

## Interest rate risk in the banking book (IRRBB)

The banking-book modules use one illustrative balance sheet (`src/marketrisk/balance_sheet.py`). Its sizes, spreads and behavioural assumptions are typical of a retail-funded commercial bank; they are not a real bank. The discount curve is the 10-tenor US Treasury curve (3m to 30y) on the valuation date.

| Assets | USD m | Liabilities and equity | USD m |
|---|---:|---|---:|
| Cash and central bank reserves | 500 | Retail deposits, stable (non-maturity) | 2,600 |
| Government bonds (4y) | 1,000 | Retail deposits, less stable (non-maturity) | 1,600 |
| Agency bonds (5y) | 300 | Retail term deposits (9m) | 1,800 |
| Corporate bonds AA (4y) | 150 | Corporate operational deposits | 900 |
| Interbank placements (3m) | 600 | Corporate non-operational deposits | 1,000 |
| Corporate loans, floating (3m reset) | 3,200 | Interbank borrowing (1m) | 500 |
| Consumer loans (3y amortising) | 1,400 | Senior bonds issued (3y) | 700 |
| Residential mortgages (15y fixed, amortising) | 2,550 | Tier 1 capital | 900 |
| Fixed and other assets | 300 | | |
| **Total** | **10,000** | **Total** | **10,000** |

Plus USD 1.5bn of undrawn committed credit lines off balance sheet.

**Method (BCBS d368 standardised framework)**

- **Shocks.** Six shocks with the USD sizes: parallel ±200bp, short-rate ±300bp, long-rate 150bp, plus steepener and flattener. A post-shock floor starts at −100bp and rises 5bp a year.
- **ΔEVE.** Change in the present value of repricing cash flows, with equity excluded.
- **Non-maturity deposits.** Each deposit type is split into a core part and a non-core part. The core part is spread evenly up to twice its average behavioural maturity (2–8 years); the non-core part reprices overnight.
- **ΔNII.** 12 months with a constant balance sheet. Deposits reprice with a pass-through beta of 0.3–0.7.

![IRRBB](figures/irrbb_eve_nii.png)

| Scenario | ΔEVE (% Tier 1) | ΔEVE after hedge | ΔNII (USD m) | ΔNII after hedge |
|---|---:|---:|---:|---:|
| Parallel up | **−23.7%** | −10.0% | +8.8 | +23.9 |
| Parallel down | +29.1% | +12.6% | −8.8 | −23.9 |
| Steepener | −12.4% | −5.3% | −5.1 | −18.3 |
| Flattener | +7.6% | +3.3% | +7.1 | +23.7 |
| Short rates up | −4.0% | −1.7% | +10.0 | +31.3 |
| Short rates down | +4.2% | +1.7% | −11.3 | −32.6 |

- **The bank is an outlier.** A +200bp parallel shock costs 23.7% of Tier 1, above the 15% supervisory threshold. Most of the loss comes from 15-year fixed mortgages (−310m). Stable retail deposits offset part of it (+127m), because their core part behaves like long-term funding.
- **EVE and NII move in opposite directions.** Rising rates hurt EVE but help NII (+2.0% of base NII of USD 439m), because floating corporate loans reprice faster than deposits.
- **Hedging trades one risk for another.** A USD 863m 10-year pay-fixed swap brings the worst ΔEVE to −10%, but it makes NII 2.7× more sensitive to falling rates. That is the ALM trade-off a bank's ALCO has to decide on.

![Repricing gap](figures/repricing_gap.png)

## Liquidity risk: LCR, NSFR and survival horizon

| Ratio | Value | Minimum | Main drivers |
|---|---:|---:|---|
| **LCR** (BCBS 238) | **140%** | 100% | HQLA 1,830m (Level 1 1,500, Level 2A 255, Level 2B 75); 30-day outflows 1,587m, of which interbank 500m and non-operational corporate deposits 400m; inflows 283m |
| **NSFR** (BCBS 295) | **130%** | 100% | Available stable funding 8,080m (retail deposits at 90–95%, capital at 100%); required 6,203m (loans at 65–85%) |

The ILAAP-style stress test projects the liquidity buffer each day for 90 days. The buffer is HQLA after stressed haircuts, plus contractual inflows, minus behavioural outflows. Run-offs are front-loaded, so 87% of the 90-day run-off happens in the first 30 days.

![Liquidity](figures/liquidity.png)

| Scenario | Key assumptions (90-day run-off) | Buffer day 30 | Survival | Extra HQLA for 30 days |
|---|---|---:|---:|---:|
| Business as usual | Retail 1–5%, interbank 20% | 1,720 | > 90 days | 0 |
| Idiosyncratic (rating downgrade) | Retail 5–15%, non-operational corporate 50%, interbank 100% | 289 | > 90 days | 0 |
| Market-wide | Credit lines drawn 30%, haircuts up (L2A 25%, L2B 60%), 20% of placements delayed | 655 | > 90 days | 0 |
| **Combined** | Worst of both | **−21** | **29 days** | **21** |

USD million.

**Reading.** Both regulatory ratios pass with room to spare, yet the bank breaches a 30-day survival appetite in the combined scenario. The LCR assumes one fixed set of run-off rates, while the internal stress adds credit-line drawdowns, higher haircuts and delayed interbank repayments. This is why ILAAP stress tests complement the LCR. The fix is to hold about 21m more Level 1 assets for the 30-day appetite, or 104m to survive 90 days, or to term out interbank funding.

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
- **The balance sheet is illustrative.** It is built to look like a typical retail-funded bank, not a real one, and its behavioural assumptions (core deposit shares, betas, stress run-offs) are judgement calls that a bank would calibrate on its own data.
- **Simplified regulatory rules.** The curve uses par yields as zero rates. LCR caps ignore the unwinding of secured transactions. NSFR factors are not split by residual maturity. ΔNII uses a constant balance sheet with no basis or optionality risk (prepayments, early withdrawals).
- **Vietnam-specific rules** (SBV Circular 22/2019 ratios such as the loan-to-deposit ratio and the short-term funding used for medium- and long-term lending) are not modelled.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_all.py            # trading book: VaR/ES, backtests, stress tests
python scripts/run_bank.py           # FRTB ES, IRRBB, LCR/NSFR, liquidity stress
pytest -q                            # 21 unit tests
```

```
├── data/raw/                # FRED CSVs: SP500, VIXCLS, DEXUSEU, DEXJPUS, Treasury curve 3m–30y
├── src/marketrisk/
│   ├── data.py              # loading, alignment, factor changes
│   ├── portfolio.py         # book, bond and Black–Scholes pricing, deltas
│   ├── var.py               # HS, FHS, Monte Carlo, delta-normal, EWMA, component VaR
│   ├── backtest.py          # Kupiec, Christoffersen, traffic light, Z2
│   ├── stress.py            # historical and hypothetical scenarios
│   ├── frtb.py              # FRTB ES with liquidity horizons
│   ├── balance_sheet.py     # illustrative bank balance sheet (one source for ALM modules)
│   ├── curve.py             # Treasury curve, Basel IRRBB shocks and post-shock floor
│   ├── irrbb.py             # ΔEVE, ΔNII, repricing gap, payer-swap hedge
│   └── liquidity.py         # LCR, NSFR, survival-horizon stress test
├── scripts/run_all.py       # trading-book run -> outputs/ and figures/
├── scripts/run_bank.py      # banking-book and FRTB run
├── scripts/plots.py, plots_bank.py
├── tests/                   # pricing, VaR/ES, backtest, IRRBB, liquidity and FRTB tests
├── outputs/                 # results.json, model, backtest and stress tables
└── figures/
```
