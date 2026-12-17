"""Cached daily OHLCV loader with split/dividend-consistent open/close prices and investability masks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from equity_research.config import (
    ADV_LOOKBACK_DAYS,
    DATA_CACHE_DIR,
    END_DATE,
    HK_BENCHMARK,
    HK_BOARD_LOTS,
    HK_COST_CONFIG,
    HK_SECTOR_MAP,
    MIN_HISTORY_DAYS,
    START_DATE,
    US_BENCHMARK,
    US_COST_CONFIG,
    US_SECTOR_MAP,
    MarketCostConfig,
)


@dataclass
class MarketDataset:
    """Aligned daily panel for one equity market (US or HK)."""

    market: str
    cost_config: MarketCostConfig
    tickers: list[str]
    benchmark_ticker: str
    sector_map: dict[str, str]
    board_lots: dict[str, int]
    adj_close: pd.DataFrame       # Split + dividend adjusted close (for returns/signals)
    adj_open: pd.DataFrame        # Split + dividend adjusted open (for T+1 execution)
    adj_high: pd.DataFrame        # Split + dividend adjusted high
    adj_low: pd.DataFrame         # Split + dividend adjusted low
    raw_close: pd.DataFrame       # Unadjusted/split-only close (for price filter & lot rounding)
    dollar_volume: pd.DataFrame   # Close * Volume in local currency
    adv: pd.DataFrame             # Trailing 21d median dollar volume (strictly causal)
    investable: pd.DataFrame      # Boolean causal investability mask
    bench_adj_close: pd.Series    # Benchmark adjusted close
    bench_adj_open: pd.Series     # Benchmark adjusted open


def _download_ohlcv_batch(
    tickers: list[str],
    start: str,
    end: str,
    batch_size: int = 40,
) -> dict[str, pd.DataFrame]:
    """Download unadjusted OHLCV + Adj Close from yfinance in batches."""
    fields = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    collected: dict[str, list[pd.DataFrame]] = {f: [] for f in fields}

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        raw = yf.download(
            batch,
            start=start,
            end=end,
            auto_adjust=False,
            actions=False,
            progress=False,
            group_by="column",
            threads=True,
        )
        if raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            for f in fields:
                if f in raw.columns.get_level_values(0):
                    sub = raw[f].copy()
                    if isinstance(sub, pd.Series):
                        sub = sub.to_frame(name=batch[0])
                    collected[f].append(sub)
        else:
            # Single ticker response
            tkr = batch[0]
            for f in fields:
                if f in raw.columns:
                    collected[f].append(raw[[f]].rename(columns={f: tkr}))

    out: dict[str, pd.DataFrame] = {}
    for f in fields:
        if collected[f]:
            df = pd.concat(collected[f], axis=1)
            df = df.loc[:, ~df.columns.duplicated()]
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df = df.sort_index()
            out[f] = df
        else:
            out[f] = pd.DataFrame()
    return out


def build_investability_mask(
    raw_close: pd.DataFrame,
    adj_close: pd.DataFrame,
    adj_open: pd.DataFrame,
    dollar_volume: pd.DataFrame,
    cost_config: MarketCostConfig,
    min_history_days: int = MIN_HISTORY_DAYS,
    adv_window: int = ADV_LOOKBACK_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly causal trailing ADV and boolean investability mask.

    A stock is investable on date t iff using only data <= t:
      1. Valid adj_close, adj_open, and raw_close >= min_price_local
      2. At least min_history_days of non-null price observations up to t
      3. Trailing 21d median dollar volume >= min_adv_local
    """
    adv = dollar_volume.rolling(window=adv_window, min_periods=10).median()
    valid_px = adj_close.notna() & adj_open.notna() & (raw_close >= cost_config.min_price_local)
    hist_count = adj_close.notna().cumsum()
    has_history = hist_count >= min_history_days
    liquid = adv >= cost_config.min_adv_local
    investable = valid_px & has_history & liquid
    return adv, investable


def load_market_dataset(
    market: str,
    start: str = START_DATE,
    end: str = END_DATE,
    cache_dir: Path = DATA_CACHE_DIR,
    force_refresh: bool = False,
) -> MarketDataset:
    """Load or download a cleaned, cached MarketDataset for 'US' or 'HK'."""
    market = market.upper()
    if market == "US":
        sector_map = US_SECTOR_MAP
        benchmark_ticker = US_BENCHMARK
        cost_config = US_COST_CONFIG
        board_lots = {t: 1 for t in sector_map}
    elif market == "HK":
        sector_map = HK_SECTOR_MAP
        benchmark_ticker = HK_BENCHMARK
        cost_config = HK_COST_CONFIG
        board_lots = {t: HK_BOARD_LOTS.get(t, 100) for t in sector_map}
    else:
        raise ValueError(f"Unsupported market: {market}. Expected 'US' or 'HK'.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_prefix = cache_dir / f"{market.lower()}_ohlcv"
    fields = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    cache_files = {
        f: cache_prefix.parent / f"{cache_prefix.name}_{f.lower().replace(' ', '_')}.parquet"
        for f in fields
    }

    if not force_refresh and all(p.exists() for p in cache_files.values()):
        panels = {f: pd.read_parquet(p) for f, p in cache_files.items()}
    else:
        all_tickers = list(sector_map.keys()) + [benchmark_ticker]
        panels = _download_ohlcv_batch(all_tickers, start=start, end=end)
        for f, df in panels.items():
            df.to_parquet(cache_files[f])

    # Align calendar strictly to benchmark trading days so holidays are consistent
    bench_close_raw = panels["Close"][benchmark_ticker].dropna()
    bench_adj_close = panels["Adj Close"][benchmark_ticker].reindex(bench_close_raw.index)
    bench_open_raw = panels["Open"][benchmark_ticker].reindex(bench_close_raw.index)
    bench_adj_ratio = (bench_adj_close / bench_close_raw.replace(0, np.nan)).clip(lower=1e-4)
    bench_adj_open = (bench_open_raw * bench_adj_ratio).fillna(bench_adj_close)

    calendar = bench_close_raw.index
    available_tickers = [t for t in sector_map if t in panels["Adj Close"].columns]

    raw_close = panels["Close"][available_tickers].reindex(calendar)
    raw_open = panels["Open"][available_tickers].reindex(calendar)
    raw_high = panels["High"][available_tickers].reindex(calendar)
    raw_low = panels["Low"][available_tickers].reindex(calendar)
    adj_close = panels["Adj Close"][available_tickers].reindex(calendar)
    volume = panels["Volume"][available_tickers].reindex(calendar).fillna(0.0)

    # Apply split/dividend adjustment ratio consistently to Open/High/Low
    adj_ratio = (adj_close / raw_close.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    adj_open = raw_open * adj_ratio
    adj_high = raw_high * adj_ratio
    adj_low = raw_low * adj_ratio

    # Guard against rare vendor bad ticks where open is NaN or <= 0 while close exists
    bad_open = adj_open.isna() | (adj_open <= 0)
    adj_open = adj_open.where(~bad_open, adj_close)

    # Filter out tickers with < MIN_HISTORY_DAYS total valid observations
    valid_tickers = [t for t in available_tickers if adj_close[t].notna().sum() >= MIN_HISTORY_DAYS]
    raw_close = raw_close[valid_tickers]
    adj_close = adj_close[valid_tickers]
    adj_open = adj_open[valid_tickers]
    adj_high = adj_high[valid_tickers]
    adj_low = adj_low[valid_tickers]
    volume = volume[valid_tickers]

    dollar_volume = (raw_close * volume).clip(lower=0.0)
    adv, investable = build_investability_mask(
        raw_close=raw_close,
        adj_close=adj_close,
        adj_open=adj_open,
        dollar_volume=dollar_volume,
        cost_config=cost_config,
    )

    return MarketDataset(
        market=market,
        cost_config=cost_config,
        tickers=valid_tickers,
        benchmark_ticker=benchmark_ticker,
        sector_map={t: sector_map[t] for t in valid_tickers},
        board_lots={t: board_lots[t] for t in valid_tickers},
        adj_close=adj_close,
        adj_open=adj_open,
        adj_high=adj_high,
        adj_low=adj_low,
        raw_close=raw_close,
        dollar_volume=dollar_volume,
        adv=adv,
        investable=investable,
        bench_adj_close=bench_adj_close,
        bench_adj_open=bench_adj_open,
    )
