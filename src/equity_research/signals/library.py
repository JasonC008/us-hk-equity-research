"""Multi-family strictly causal cross-sectional alpha signal library."""

from __future__ import annotations

import numpy as np
import pandas as pd

from equity_research.data.loader import MarketDataset
from equity_research.signals.preprocess import standardize_signal


def _rolling_market_beta(
    stock_rets: pd.DataFrame,
    bench_ret: pd.Series,
    window: int = 60,
    min_periods: int = 30,
) -> pd.DataFrame:
    """Compute strictly causal trailing single-factor OLS beta against market benchmark."""
    b = bench_ret.reindex(stock_rets.index)
    var_m = b.rolling(window=window, min_periods=min_periods).var().replace(0.0, np.nan)
    cov_im = stock_rets.rolling(window=window, min_periods=min_periods).cov(b)
    return cov_im.div(var_m, axis=0).clip(lower=-3.0, upper=5.0)


def _rolling_downside_beta(
    stock_rets: pd.DataFrame,
    bench_ret: pd.Series,
    window: int = 126,
    min_down_days: int = 20,
) -> pd.DataFrame:
    """Trailing downside beta estimated strictly on days where benchmark return < 0."""
    b = bench_ret.reindex(stock_rets.index)
    down_mask = b < 0.0
    b_down = b.where(down_mask)
    r_down = stock_rets.where(down_mask, axis=0)
    var_m = b_down.rolling(window=window, min_periods=min_down_days).var().replace(0.0, np.nan)
    cov_im = r_down.rolling(window=window, min_periods=min_down_days).cov(b_down)
    return cov_im.div(var_m, axis=0).clip(lower=-3.0, upper=5.0)


def compute_price_volume_signals(dataset: MarketDataset) -> dict[str, pd.DataFrame]:
    """Compute 6 economically grounded, strictly causal price/volume signals (standardized)."""
    px = dataset.adj_close
    high = dataset.adj_high
    rets = px.pct_change(fill_method=None)
    bench_ret = dataset.bench_adj_close.pct_change(fill_method=None)

    vol_63 = rets.rolling(63, min_periods=30).std().replace(0.0, np.nan)
    beta_60 = _rolling_market_beta(rets, bench_ret, window=60, min_periods=30)

    # 1. Volatility-scaled 12-1m momentum (skipping most recent 21d to avoid reversal contamination)
    raw_mom_12_1 = (px.shift(21) / px.shift(252) - 1.0) / (vol_63 * np.sqrt(252.0))

    # 2. Volatility-scaled 6-1m momentum
    raw_mom_6_1 = (px.shift(21) / px.shift(126) - 1.0) / (vol_63 * np.sqrt(252.0))

    # 3. 1-week (5d) market-beta-residualized short-term reversal (single-factor, zero multicollinearity)
    r_5d = px.pct_change(5, fill_method=None)
    bm_5d = dataset.bench_adj_close.pct_change(5, fill_method=None).reindex(px.index)
    raw_resid_rev_1w = -(r_5d - beta_60.mul(bm_5d, axis=0))

    # 4. Low idiosyncratic volatility (Ang et al. IVOL anomaly)
    daily_resid = rets - beta_60.mul(bench_ret.reindex(px.index), axis=0)
    raw_low_ivol = -daily_resid.rolling(63, min_periods=30).std()

    # 5. Proximity to 52-week high (George & Hwang anomaly)
    rolling_high_252 = high.rolling(252, min_periods=126).max().replace(0.0, np.nan)
    raw_high_52w = px / rolling_high_252

    # 6. Low downside beta (Ang-Chen-Xing downside risk anomaly)
    raw_low_down_beta = -_rolling_downside_beta(rets, bench_ret, window=126, min_down_days=20)

    raw_signals = {
        "mom_12_1": raw_mom_12_1,
        "mom_6_1": raw_mom_6_1,
        "resid_rev_1w": raw_resid_rev_1w,
        "low_ivol": raw_low_ivol,
        "high_52w": raw_high_52w,
        "low_down_beta": raw_low_down_beta,
    }

    return {
        name: standardize_signal(
            df,
            investable=dataset.investable,
            sector_map=dataset.sector_map,
            neutralize_sector=True,
            use_gaussian_rank=True,
        )
        for name, df in raw_signals.items()
    }


def compute_pit_fundamental_signals(
    dataset: MarketDataset,
    pit_fundamentals: dict[str, pd.DataFrame],
    unadj_close: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute strictly Point-in-Time SEC EDGAR fundamental quality & value signals.

    Split-invariant accounting quality/profitability ratios (ROE, OCF/Assets, Accruals,
    Low Leverage) are always computed on pure SEC USD figures. When unadjusted historical
    share prices are provided, split-consistent PIT Earnings Yield and OCF Yield are also included.
    """
    ni = pit_fundamentals.get("net_income")
    ocf = pit_fundamentals.get("ocf")
    equity = pit_fundamentals.get("equity")
    assets = pit_fundamentals.get("assets")
    liabilities = pit_fundamentals.get("liabilities")
    shares = pit_fundamentals.get("shares")

    raw_signals: dict[str, pd.DataFrame] = {}

    if ni is not None and equity is not None:
        pos_eq = equity.where(equity > 0.0)
        raw_signals["pit_roe"] = ni / pos_eq

    if ocf is not None and assets is not None:
        pos_assets = assets.where(assets > 0.0)
        raw_signals["pit_ocf_assets"] = ocf / pos_assets

    if ni is not None and ocf is not None and assets is not None:
        pos_assets = assets.where(assets > 0.0)
        # Sloan accruals anomaly: lower (NI - OCF)/Assets => higher cash-backed earnings quality
        raw_signals["pit_accruals"] = -(ni - ocf) / pos_assets

    if assets is not None and (liabilities is not None or equity is not None):
        pos_assets = assets.where(assets > 0.0)
        inferred_liab = (assets - equity) if equity is not None else None
        if liabilities is not None and inferred_liab is not None:
            eff_liab = liabilities.combine_first(inferred_liab)
        else:
            eff_liab = liabilities if liabilities is not None else inferred_liab
        raw_signals["pit_low_leverage"] = -(eff_liab / pos_assets)

    if unadj_close is not None and shares is not None:
        mkt_cap = (unadj_close * shares).where((unadj_close > 0) & (shares > 0))
        if ni is not None:
            raw_signals["pit_ey"] = ni / mkt_cap
        if ocf is not None:
            raw_signals["pit_ocfy"] = ocf / mkt_cap

    out: dict[str, pd.DataFrame] = {}
    for name, df in raw_signals.items():
        # Only keep fundamental signals with meaningful cross-sectional coverage
        aligned = df.reindex(index=dataset.adj_close.index, columns=dataset.tickers)
        if aligned.notna().mean().mean() >= 0.20:
            out[name] = standardize_signal(
                aligned,
                investable=dataset.investable,
                sector_map=dataset.sector_map,
                neutralize_sector=True,
                use_gaussian_rank=True,
            )
    return out


def build_signal_panel(
    dataset: MarketDataset,
    pit_fundamentals: dict[str, pd.DataFrame] | None = None,
    unadj_close: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Build complete dictionary of standardized, strictly causal alpha signals."""
    signals = compute_price_volume_signals(dataset)
    if pit_fundamentals:
        pit_sigs = compute_pit_fundamental_signals(
            dataset, pit_fundamentals, unadj_close=unadj_close
        )
        signals.update(pit_sigs)
    return signals
