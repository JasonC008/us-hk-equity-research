# US & HK Cross-Sectional Systematic Equity Research Platform

> *Note: This repository is an independent open-source implementation built exclusively on public market data (`yfinance`) and official SEC EDGAR XBRL filings, containing zero proprietary code or data.*

An institutional-grade Python research, convex portfolio optimization, and cost-aware backtesting framework for weekly long-only systematic equity strategies across **US large-cap (88 stocks vs. SPY)** and **Hong Kong (53 HKEX stocks vs. 2800.HK)** universes (`2016–2026`), featuring **point-in-time SEC EDGAR XBRL fundamentals**, **purged walk-forward ML alpha combination**, **Ledoit-Wolf & PCA statistical factor risk models**, **HKEX stamp-duty & board-lot execution modeling**, and an **automated zero-lookahead perturbation proof**.

---

## 1. System Architecture

```text
us-hk-equity-research/
├── src/equity_research/
│   ├── config.py              # US/HK universes, sector maps, HKEX board lots, statutory cost schedules
│   ├── data/
│   │   ├── loader.py          # Cached Parquet OHLCV loader + split/div-consistent Adj Open + causal ADV mask
│   │   └── sec_edgar.py       # Official SEC EDGAR XBRL Company Facts PIT loader (filed + 1 BDay alignment)
│   ├── signals/
│   │   ├── library.py         # 6 price/volume alphas + 4 split-invariant SEC PIT fundamental quality alphas
│   │   ├── preprocess.py      # Cross-sectional MAD Winsorization, sector neutralization, Gaussian rank norm
│   │   └── combiner.py        # Purged walk-forward combiners: Equal-Weight, IC-Weighted, Ridge, HistGBT
│   ├── risk/
│   │   ├── covariance.py      # Strictly causal Ledoit-Wolf shrinkage & 5-factor PCA statistical risk model
│   │   └── overlays.py        # US ex-ante vol/beta targeting; HK causal vol-trend & expanding 2-state HMM
│   ├── optimizer/
│   │   └── portfolio.py       # Cholesky-accelerated cvxpy MVO with Grinold-Kahn scaling & L1 turnover cost
│   ├── backtest/
│   │   ├── costs.py           # Spread + sqrt market impact + HKEX 10 bps/side stamp duty & SFC/HKEX levies
│   │   └── engine.py          # Strict T+1 open execution with overnight drift, intraday PnL & lot rounding
│   ├── execution/
│   │   └── allocator.py       # Greedy L2 tracking-error whole-share (US) & HKEX board-lot (HK) allocator
│   └── validation/
│       ├── diagnostics.py     # Spearman Rank IC, ICIR, Newey-West HAC t-stats, Q5-Q1, IC decay, DSR/PSR
│       └── attribution.py     # Benchmark-relative IR, CAPM alpha & 5-factor style return attribution
├── scripts/
│   ├── fetch_data.py          # Download & cache US/HK market data + SEC EDGAR XBRL filings
│   └── run_study.py           # Reproducible end-to-end diagnostics, ablations, sensitivity & figures
└── tests/
    ├── test_no_lookahead.py   # End-to-end future-perturbation proof (prices, volumes & SEC filings)
    ├── test_optimizer.py      # PSD risk models, hard box/sector/ADV constraints & turnover monotonicity
    └── test_execution_and_costs.py  # HKEX board-lot divisibility, cash conservation & stamp-duty symmetry
```

---

## 2. Methodology & Quantitative Design

### Data & Point-in-Time Hygiene
* **Chronological Split:** In-sample diagnostics & model selection on **2017–2021**; strict untouched out-of-sample (OOS) evaluation on **2022–2026** (covering both the 2022 US rate-hike drawdown and the 2022–2024 HK bear market + 2024–2026 rebound).
* **SEC EDGAR Point-in-Time Fundamentals (US):** Pulls official 10-K/10-Q XBRL facts via SEC's Company Facts API (`96.8%` mean daily coverage for TTM Net Income, `97.1%` for Equity/Assets, `77.4%` for Operating Cash Flow across 88 US names). Every fundamental observation is aligned strictly to `filed + 1 BDay` with a 210-day staleness cap so no earnings release is ever visible on or before its filing date. Ratios (`pit_roe`, `pit_ocf_assets`, `pit_accruals`, `pit_low_leverage`) are split-invariant by construction.
* **Strict T+1 Open Execution:** Weekly signals computed at Friday close $t$ are executed at Monday's split/dividend-adjusted open $t+1$. Overnight drift from Friday close to Monday open is applied to existing holdings before computing rebalance trade deltas $\Delta w = w_{\text{target}} - w_{\text{pre}}$.
* **Zero-Lookahead Verification (`tests/test_no_lookahead.py`):** Violently shocks all prices, volumes, and SEC filings strictly after cutoff date $t_0$ and asserts bit-for-bit (`atol=1e-12`) identical signals, purged ML predictions, covariance matrices, regime states, and backtest weights for all $t \le t_0$.

### Convex Portfolio Optimization (`cvxpy`)
At each weekly rebalance, the optimizer solves a Cholesky-accelerated convex program in annualized return units via Grinold-Kahn alpha scaling ($\hat{\mu}_i = \text{IC}_0 \cdot \sigma_i \cdot z_i$):

$$\max_{w} \; \hat{\mu}_t^T w - \frac{\gamma}{2} \|L_t^T w\|_2^2 - \lambda_{\text{tc}} \|w - w_{t-1}\|_1$$

subject to $w \ge 0$, $\sum_i w_i = s_t$ (gross exposure from risk overlay; $1 - s_t$ held in cash), single-stock caps ($8\%$ US / $10\%$ HK), sector active-weight bounds ($\pm 10\%$ US / $\pm 12\%$ HK), and ADV participation caps ($5\%$ of 21-day median ADV). The HK sleeve uses a $3\times$ stronger turnover penalty ($\lambda_{\text{tc}} = 0.045$ vs. $0.015$ US) to internalize Hong Kong's **10 bps/side statutory stamp duty**.

---

## 3. Empirical Results (Strict Out-of-Sample: 2022–2026)

### A. Purged Walk-Forward Alpha Combiner Comparison (OOS 2022–2026)
Training strictly on expanding/rolling windows with a **2-week purge gap** (eliminating T+1 open-to-open return overlap):

| Market | Combiner | IS Rank IC | IS ICIR | OOS Rank IC | OOS ICIR | OOS NW t-stat | OOS Q5−Q1 (Ann.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **US** | Equal-Weight | +0.0066 | +0.28 | −0.0022 | −0.09 | −0.20 | −9.35% |
| **US** | IC-Weighted (Shrunk) | +0.0057 | +0.24 | +0.0012 | +0.05 | +0.11 | −4.11% |
| **US** | **Walk-Forward Ridge** | **+0.0082** | **+0.36** | **+0.0109** | **+0.42** | **+1.01** | **+8.83%** |
| **US** | Walk-Forward GBT | +0.0177 | +0.86 | −0.0028 | −0.13 | −0.32 | +2.02% |
| **HK** | Equal-Weight | +0.0194 | +0.71 | +0.0333 | +1.14 | +2.98 | +4.05% |
| **HK** | **IC-Weighted (Shrunk)** | **+0.0302** | **+1.14** | **+0.0267** | **+1.00** | **+2.58** | **+6.36%** |
| **HK** | Walk-Forward Ridge | +0.0289 | +1.10 | +0.0160 | +0.71 | +1.75 | −3.29% |
| **HK** | Walk-Forward GBT | +0.0117 | +0.45 | +0.0134 | +0.56 | +1.38 | +7.17% |

> **Key ML Finding:** In the noisier US large-cap cross-section, gradient boosted trees (`WalkForwardGBT`) looked strongest in-sample (`ICIR +0.86`) but collapsed out-of-sample (`−0.13`), whereas heavily L2-regularized purged **Ridge Regression** generalized cleanly OOS (`ICIR +0.42`, `Q5−Q1 +8.83%/yr`).

![Signal Diagnostics and IC Decay](reports/figures/fig1_signal_diagnostics.png)

---

### B. Hong Kong Book — Strict OOS (2022–2026) Ablation vs. `2800.HK` (`2.58%` CAGR)

| Sleeve | Net CAGR | Net Sharpe | Max DD | Active Ret | Net IR | Beta | 1-Way T/O | Cost Drag | DSR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_Baseline_TopQuintile` | 5.06% | 0.35 | −31.4% | +1.31% | 0.11 | 0.70 | 1,585%/yr | **638.4 bps/yr** | 0.23 |
| `2a_MVO_LedoitWolf` | 11.15% | 0.77 | −26.5% | +6.07% | 0.41 | 0.51 | **18.0%/yr** | **5.8 bps/yr** | 0.57 |
| `2b_MVO_PCA5` | **11.67%** | **0.81** | −26.7% | **+6.51%** | **0.43** | 0.50 | 18.8%/yr | 6.1 bps/yr | **0.60** |
| `3a_MVO_Plus_Overlay` (Vol-Trend) | 9.20% | 0.73 | **−21.7%** | +4.02% | 0.24 | 0.41 | 121.4%/yr | 42.2 bps/yr | 0.53 |
| `3b_MVO_Plus_HMM` (2-State HMM) | 7.92% | 0.63 | −27.9% | +2.88% | 0.17 | 0.41 | 313.0%/yr | 112.2 bps/yr | 0.45 |
| `4_MVO_Overlay_BoardLots` | 9.19% | 0.73 | −21.7% | +4.02% | 0.24 | 0.41 | 123.3%/yr | 42.8 bps/yr | 0.53 |

* **Stamp Duty Dominance:** Naive weekly top-quintile rebalancing loses **638 bps/yr** (317 bps/yr from HK's 10 bps/side stamp duty alone), destroying gross alpha (`18.3%` full-sample gross CAGR → `9.8%` net). Internalizing turnover costs in convex MVO slashes turnover by **98.9%**, lifting OOS Net Sharpe from **0.35 → 0.81 (PCA5)** and full-sample Jensen's alpha to **+9.6%/yr** (NW $t = 3.47$; style-adjusted idiosyncratic alpha **+4.66%/yr**, NW $t = 2.28$).
* **Overlay Comparison (Why Simple Beat HMM):** The low-parameter causal Vol-Trend overlay cut OOS max drawdown from **−26.5% → −21.7%** (vs. `2800.HK`'s −38.7%) and remained flat/robust across all 9 cells of the 2D sensitivity grid (Sharpe `0.69–0.75`, MaxDD `−20.4%` to `−22.8%`). By contrast, the expanding 2-state Gaussian HMM whipsawed exposure weekly, raising turnover to `313%/yr` (`112 bps/yr` cost drag) and degrading both Sharpe (`0.63`) and MaxDD (`−27.9%`).
* **HKEX Board-Lot Discretization:** On a HK\$50M NAV with real 50–2,000 share board lots, greedy L2 rounding achieved `23.7 bps` L1 weight error and only `~1 bp/yr` OOS CAGR drag (`9.20% → 9.19%`).

![HK Out-of-Sample Ablation and Cost Breakdown](reports/figures/fig3_hk_ablation.png)

---

### C. US Book — Strict OOS (2022–2026) Ablation vs. `SPY` (`9.21%` CAGR)

| Sleeve | Net CAGR | Net Sharpe | Max DD | Active Ret | Net IR | Beta | 1-Way T/O | Cost Drag | DSR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_Baseline_TopQuintile` | 17.14% | 0.80 | −29.8% | +8.11% | 0.89 | 1.22 | 1,138%/yr | 78.7 bps/yr | 0.65 |
| `2a_MVO_LedoitWolf` | 9.34% | 0.71 | −21.9% | −0.44% | −0.05 | 0.67 | **97.9%/yr** | **5.2 bps/yr** | 0.57 |
| `2b_MVO_PCA5` | 8.98% | 0.70 | **−21.1%** | −0.81% | −0.08 | 0.64 | 96.0%/yr | 5.0 bps/yr | 0.56 |
| `3a_MVO_Plus_Overlay` | 9.56% | 0.72 | −21.8% | −0.24% | −0.03 | 0.67 | 103.1%/yr | 5.4 bps/yr | 0.58 |
| `4_MVO_Overlay_BoardLots` | 9.56% | 0.72 | −21.8% | −0.24% | −0.03 | 0.67 | 103.2%/yr | 5.4 bps/yr | 0.58 |

* **Honest Structural Diagnosis (Why MVO Trailed the High-Beta Baseline in Raw US CAGR):** While MVO cut turnover by **91%** (`1,138% → 98%/yr`), reduced cost drag (`78.7 → 5.2 bps/yr`), and lowered OOS MaxDD by **~800 bps** (`−29.8% → −21.1%`), its variance penalty ($\gamma = 3.0$) tilted the portfolio toward defensive low-beta names (**beta = 0.67** vs. Baseline **1.22**). Multi-factor style attribution confirms the US MVO sleeve still delivered **+3.56%/yr full-sample idiosyncratic alpha** (NW $t = 1.73$; **+2.96%/yr OOS**, $t = 1.01$) and **+4.04%/yr full-sample Jensen's alpha**—its lower raw return relative to the high-beta baseline during the 2023–2026 mega-cap rally was driven by lower market beta and a `+0.10` Low-Vol loading (`−1.50%/yr` style drag). A benchmark-tracking active-risk formulation ($\min (w - w_b)^T \hat{\Sigma} (w - w_b)$) is the natural next step for a beta-1.0 US long-only mandate.

![US Out-of-Sample Ablation](reports/figures/fig2_us_ablation.png)
![HK Sensitivity Heatmap and Style Attribution](reports/figures/fig4_sensitivity_and_attribution.png)

---

## 4. Explicit Limitations & Failure Analysis

1. **Survivorship Bias in Public Equity Constituents:** Free Yahoo Finance (`yfinance`) tickers reflect surviving large-cap listings and omit delisted/acquired names (e.g., `0011.HK` Hang Seng Bank delisted in 2026; historical S&P 500 removals). Dynamic trailing liquidity/history masks mitigate lookahead but do not eliminate survivorship bias—particularly for reversal and low-price signals. Institutional deployment requires historical constituent tables and delisting returns (e.g., CRSP / Compustat / FactSet PIT).
2. **Statistical Significance & Multiple Testing:** Across 258 OOS weeks (~5 years), individual US signals rarely exceed $|t| > 2.0$, and Deflated Sharpe Ratios (`DSR ~ 0.53–0.60` OOS across 8–9 strategy trials) honestly reflect the modest statistical power of 5-year daily OHLCV + basic quarterly accounting signals.
3. **Intraday Execution Simplification:** T+1 open execution plus square-root impact approximates institutional slippage, but true capacity and shortfall require L1/L2 tick quotes and VWAP/TWAP scheduling.

---

## 5. Quickstart & Verification

```bash
pip install -e ".[dev]"
pytest -v                       # Runs 7 verification tests including zero-lookahead perturbation proof
python scripts/fetch_data.py    # Downloads & caches US/HK OHLCV + SEC EDGAR XBRL PIT fundamentals
python scripts/run_study.py     # Reproduces all CSV tables, rebalance order blotters & 4 figures
```
