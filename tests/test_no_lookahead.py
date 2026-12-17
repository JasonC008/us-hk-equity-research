"""Zero-lookahead perturbation proof across data, SEC PIT alignment, signals, ML combiners, risk, and backtest."""

from __future__ import annotations

import numpy as np
import pandas as pd

from equity_research.backtest.engine import (
    BacktestConfig,
    compute_weekly_forward_returns,
    get_rebalance_dates,
    run_backtest,
)
from equity_research.config import US_COST_CONFIG
from equity_research.data.loader import MarketDataset, build_investability_mask
from equity_research.data.sec_edgar import align_pit_tables_to_calendar
from equity_research.optimizer.portfolio import OptimizerConfig
from equity_research.risk.covariance import estimate_ledoit_wolf_cov, estimate_pca_factor_cov
from equity_research.risk.overlays import compute_hk_causal_regime_scalar
from equity_research.signals.combiner import ICWeightedCombiner, WalkForwardRidgeCombiner
from equity_research.signals.library import build_signal_panel


def _make_synthetic_dataset(seed: int = 123, n_days: int = 550, n_stocks: int = 24) -> tuple[MarketDataset, dict[str, pd.DataFrame]]:
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2021-01-04", periods=n_days)
    tickers = [f"STK{i:02d}" for i in range(n_stocks)]
    sectors = ["Tech", "Financials", "HealthCare", "Industrials"]
    sector_map = {t: sectors[i % len(sectors)] for i, t in enumerate(tickers)}

    # Generate correlated daily returns
    mkt = rng.normal(0.0003, 0.011, size=n_days)
    stock_rets = mkt[:, None] * rng.uniform(0.7, 1.3, size=(1, n_stocks)) + rng.normal(0.0, 0.016, size=(n_days, n_stocks))
    adj_close = pd.DataFrame(100.0 * np.cumprod(1.0 + stock_rets, axis=0), index=cal, columns=tickers)
    adj_open = adj_close.shift(1).bfill() * (1.0 + rng.normal(0.0, 0.003, size=(n_days, n_stocks)))
    adj_high = np.maximum(adj_close, adj_open) * (1.0 + rng.uniform(0.001, 0.015, size=(n_days, n_stocks)))
    adj_low = np.minimum(adj_close, adj_open) * (1.0 - rng.uniform(0.001, 0.015, size=(n_days, n_stocks)))
    raw_close = adj_close.copy()
    dollar_vol = pd.DataFrame(rng.uniform(4e7, 2e8, size=(n_days, n_stocks)), index=cal, columns=tickers)

    bench_close = pd.Series(400.0 * np.cumprod(1.0 + mkt), index=cal, name="SPY")
    bench_open = bench_close.shift(1).bfill()

    adv, investable = build_investability_mask(
        raw_close, adj_close, adj_open, dollar_vol, US_COST_CONFIG, min_history_days=120
    )

    ds = MarketDataset(
        market="US",
        cost_config=US_COST_CONFIG,
        tickers=tickers,
        benchmark_ticker="SPY",
        sector_map=sector_map,
        board_lots={t: 1 for t in tickers},
        adj_close=adj_close,
        adj_open=adj_open,
        adj_high=adj_high,
        adj_low=adj_low,
        raw_close=raw_close,
        dollar_volume=dollar_vol,
        adv=adv,
        investable=investable,
        bench_adj_close=bench_close,
        bench_adj_open=bench_open,
    )

    # Synthetic quarterly SEC filing tables indexed by `filed` date
    filing_dates = pd.bdate_range("2020-11-15", periods=10, freq="90D")
    pit_tables: dict[str, pd.DataFrame] = {}
    for t in tickers:
        pit_tables[t] = pd.DataFrame(
            {
                "net_income": rng.uniform(1e8, 2e9, size=len(filing_dates)),
                "ocf": rng.uniform(1.2e8, 2.2e9, size=len(filing_dates)),
                "equity": rng.uniform(2e9, 1e10, size=len(filing_dates)),
                "assets": rng.uniform(5e9, 3e10, size=len(filing_dates)),
                "liabilities": rng.uniform(2e9, 1.5e10, size=len(filing_dates)),
                "shares": rng.uniform(1e8, 5e8, size=len(filing_dates)),
            },
            index=filing_dates,
        )
    return ds, pit_tables


def test_sec_pit_filing_is_not_visible_on_filing_date() -> None:
    """An SEC filing dated t0 must NOT be visible on t0; it becomes effective strictly on t0 + 1 BDay."""
    cal = pd.bdate_range("2023-01-02", periods=30)
    t0 = cal[10]
    tbl = pd.DataFrame(
        {
            "net_income": [100.0, 999.0],
            "ocf": [110.0, 888.0],
            "equity": [500.0, 600.0],
            "assets": [1000.0, 1200.0],
            "liabilities": [500.0, 600.0],
            "shares": [10.0, 10.0],
        },
        index=pd.DatetimeIndex([cal[2], t0]),
    )
    aligned = align_pit_tables_to_calendar({"AAPL": tbl}, ["AAPL"], cal)
    # On t0 itself, the filing from t0 must NOT yet be visible (still sees 100.0)
    assert aligned["net_income"].loc[t0, "AAPL"] == 100.0
    # On the next trading day, 999.0 becomes visible
    assert aligned["net_income"].loc[cal[11], "AAPL"] == 999.0


def test_full_pipeline_zero_lookahead_perturbation() -> None:
    """Violently corrupt all prices, volumes, and SEC filings strictly after t0.

    Assert bit-for-bit identical outputs for ALL dates t <= t0 across:
      1. Standardized price/volume + SEC PIT fundamental signals
      2. Walk-forward purged IC-weighted and Ridge alpha predictions
      3. Ledoit-Wolf and PCA covariance risk matrices on t0
      4. Causal HK regime scalar on t0
      5. Backtest target portfolio weights for all rebalance dates <= t0
    """
    ds_base, pit_base = _make_synthetic_dataset(seed=77, n_days=560, n_stocks=24)
    cal = ds_base.adj_close.index
    t0_pos = 430
    t0 = cal[t0_pos]

    # Build corrupted copy where EVERY observation strictly after t0 is shocked 5x
    rng = np.random.default_rng(999)
    future_mask = cal > t0
    shock = rng.uniform(0.2, 5.0, size=(future_mask.sum(), len(ds_base.tickers)))
    bench_shock = rng.uniform(0.3, 3.0, size=future_mask.sum())

    adj_close_c = ds_base.adj_close.copy()
    adj_open_c = ds_base.adj_open.copy()
    adj_high_c = ds_base.adj_high.copy()
    adj_low_c = ds_base.adj_low.copy()
    raw_close_c = ds_base.raw_close.copy()
    dvol_c = ds_base.dollar_volume.copy()
    bench_c = ds_base.bench_adj_close.copy()
    bench_open_c = ds_base.bench_adj_open.copy()

    adj_close_c.loc[future_mask] *= shock
    adj_open_c.loc[future_mask] *= shock
    adj_high_c.loc[future_mask] *= shock
    adj_low_c.loc[future_mask] *= shock
    raw_close_c.loc[future_mask] *= shock
    dvol_c.loc[future_mask] *= shock
    bench_c.loc[future_mask] *= bench_shock
    bench_open_c.loc[future_mask] *= bench_shock

    adv_c, inv_c = build_investability_mask(
        raw_close_c, adj_close_c, adj_open_c, dvol_c, US_COST_CONFIG, min_history_days=120
    )
    ds_corrupt = MarketDataset(
        market=ds_base.market,
        cost_config=ds_base.cost_config,
        tickers=ds_base.tickers,
        benchmark_ticker=ds_base.benchmark_ticker,
        sector_map=ds_base.sector_map,
        board_lots=ds_base.board_lots,
        adj_close=adj_close_c,
        adj_open=adj_open_c,
        adj_high=adj_high_c,
        adj_low=adj_low_c,
        raw_close=raw_close_c,
        dollar_volume=dvol_c,
        adv=adv_c,
        investable=inv_c,
        bench_adj_close=bench_c,
        bench_adj_open=bench_open_c,
    )

    # Corrupt SEC filings strictly after t0
    pit_corrupt: dict[str, pd.DataFrame] = {}
    for tkr, tbl in pit_base.items():
        c_tbl = tbl.copy()
        c_tbl.loc[c_tbl.index > t0] *= 10.0
        # Also inject a brand-new extreme filing after t0
        c_tbl.loc[t0 + pd.offsets.BDay(5)] = 9.9e12
        pit_corrupt[tkr] = c_tbl.sort_index()

    pit_aligned_base = align_pit_tables_to_calendar(pit_base, ds_base.tickers, cal)
    pit_aligned_corrupt = align_pit_tables_to_calendar(pit_corrupt, ds_corrupt.tickers, cal)

    sigs_base = build_signal_panel(ds_base, pit_aligned_base)
    sigs_corrupt = build_signal_panel(ds_corrupt, pit_aligned_corrupt)

    assert set(sigs_base.keys()) == set(sigs_corrupt.keys())
    for name in sigs_base:
        s1 = sigs_base[name].loc[:t0]
        s2 = sigs_corrupt[name].loc[:t0]
        np.testing.assert_allclose(
            s1.to_numpy(), s2.to_numpy(), rtol=0.0, atol=1e-12, equal_nan=True,
            err_msg=f"Lookahead detected in signal '{name}' on dates <= t0!"
        )

    rebal = get_rebalance_dates(cal, min_warmup_days=140)
    fwd_base = compute_weekly_forward_returns(ds_base.adj_open, rebal)
    fwd_corrupt = compute_weekly_forward_returns(ds_corrupt.adj_open, rebal)

    # Purged walk-forward combiners must match bit-for-bit for all rebalance dates <= t0
    rebal_le_t0 = rebal[rebal <= t0]
    for comb in (
        ICWeightedCombiner(purge_steps=2, min_train_weeks=20),
        WalkForwardRidgeCombiner(purge_steps=2, min_train_weeks=30, refit_every=4),
    ):
        a1 = comb.fit_predict(sigs_base, fwd_base, rebal).alpha.loc[rebal_le_t0]
        a2 = comb.fit_predict(sigs_corrupt, fwd_corrupt, rebal).alpha.loc[rebal_le_t0]
        np.testing.assert_allclose(
            a1.to_numpy(), a2.to_numpy(), rtol=0.0, atol=1e-12, equal_nan=True,
            err_msg=f"Lookahead detected in combiner '{comb.name}'!"
        )

    # Risk models on t0
    r1 = ds_base.adj_close.pct_change().iloc[t0_pos - 120 : t0_pos + 1]
    r2 = ds_corrupt.adj_close.pct_change().iloc[t0_pos - 120 : t0_pos + 1]
    np.testing.assert_allclose(
        estimate_ledoit_wolf_cov(r1, ds_base.tickers).cov,
        estimate_ledoit_wolf_cov(r2, ds_corrupt.tickers).cov,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        estimate_pca_factor_cov(r1, ds_base.tickers, n_factors=4).cov,
        estimate_pca_factor_cov(r2, ds_corrupt.tickers, n_factors=4).cov,
        atol=1e-12,
    )

    # HK causal regime scalar on t0
    sc1, _ = compute_hk_causal_regime_scalar(ds_base.bench_adj_close.loc[:t0])
    sc2, _ = compute_hk_causal_regime_scalar(ds_corrupt.bench_adj_close.loc[:t0])
    assert sc1 == sc2

    # Full backtest target weights on all rebalance dates <= t0 (strictly before t0 execution corruption)
    alpha_base = ICWeightedCombiner(purge_steps=2, min_train_weeks=20).fit_predict(sigs_base, fwd_base, rebal).alpha
    alpha_corrupt = ICWeightedCombiner(purge_steps=2, min_train_weeks=20).fit_predict(sigs_corrupt, fwd_corrupt, rebal).alpha

    bt_cfg = BacktestConfig(
        name="lookahead_test",
        mode="convex_mvo",
        risk_model="ledoit_wolf",
        use_overlay=True,
        optimizer_config=OptimizerConfig(max_weight=0.15, sector_active_bound=0.20, nav=1e7),
    )
    res1 = run_backtest(ds_base, alpha_base, rebal, bt_cfg)
    res2 = run_backtest(ds_corrupt, alpha_corrupt, rebal, bt_cfg)

    # Note: the last rebalance whose T+1 execution occurs on or before t0 must have identical weights!
    exec_le_t0_sigs = rebal[rebal < t0]
    w1 = res1.weights_history.reindex(exec_le_t0_sigs)
    w2 = res2.weights_history.reindex(exec_le_t0_sigs)
    np.testing.assert_allclose(
        w1.to_numpy(), w2.to_numpy(), rtol=0.0, atol=1e-9,
        err_msg="Lookahead detected in backtest portfolio weights!"
    )
