"""Point-in-time (PIT) US fundamental data loader via official SEC EDGAR XBRL Company Facts API.

Every fundamental observation is aligned strictly to its SEC `filed` timestamp + 1 business day
so that no earnings or balance-sheet report is ever visible before public SEC filing.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from equity_research.config import DATA_CACHE_DIR

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
DEFAULT_USER_AGENT = os.environ.get(
    "SEC_EDGAR_USER_AGENT",
    "AcademicQuantResearch/1.0 (chungkaho08@gmail.com)",
)

# Ordered XBRL tag preference lists (us-gaap / dei)
FLOW_TAGS: dict[str, list[tuple[str, str]]] = {
    "net_income": [
        ("us-gaap", "NetIncomeLoss"),
        ("us-gaap", "ProfitLoss"),
        ("us-gaap", "NetIncomeLossAvailableToCommonStockholdersBasic"),
    ],
    "ocf": [
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
    ],
}

BALANCE_TAGS: dict[str, list[tuple[str, str]]] = {
    "equity": [
        ("us-gaap", "StockholdersEquity"),
        ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
    ],
    "assets": [
        ("us-gaap", "Assets"),
    ],
    "liabilities": [
        ("us-gaap", "Liabilities"),
    ],
    "shares": [
        ("dei", "EntityCommonStockSharesOutstanding"),
        ("us-gaap", "CommonStockSharesOutstanding"),
        ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"),
    ],
}


def _sec_headers() -> dict[str, str]:
    return {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept-Encoding": "gzip, deflate",
    }


def _load_ticker_to_cik(cache_dir: Path) -> dict[str, int]:
    """Fetch and cache SEC official ticker -> CIK map."""
    cache_path = cache_dir / "sec_company_tickers.json"
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        resp = requests.get(SEC_TICKERS_URL, headers=_sec_headers(), timeout=20)
        resp.raise_for_status()
        raw = resp.json()
        cache_path.write_text(json.dumps(raw), encoding="utf-8")

    mapping: dict[str, int] = {}
    for entry in raw.values():
        tkr = str(entry.get("ticker", "")).upper().strip()
        cik = int(entry.get("cik_str"))
        if tkr:
            mapping[tkr] = cik
    return mapping


def _extract_raw_facts(
    facts_json: dict,
    tag_candidates: list[tuple[str, str]],
    unit_preference: tuple[str, ...] = ("USD", "shares"),
) -> pd.DataFrame:
    """Collect all 10-K / 10-Q XBRL facts matching tag preference order."""
    facts_root = facts_json.get("facts", {})
    rows: list[dict] = []
    for priority, (taxonomy, tag) in enumerate(tag_candidates):
        tag_obj = facts_root.get(taxonomy, {}).get(tag)
        if not tag_obj:
            continue
        units = tag_obj.get("units", {})
        chosen_unit = None
        for u in unit_preference:
            if u in units:
                chosen_unit = u
                break
        if chosen_unit is None:
            continue
        for item in units[chosen_unit]:
            form = str(item.get("form", ""))
            if not (form.startswith("10-K") or form.startswith("10-Q")):
                continue
            filed = item.get("filed")
            end = item.get("end")
            val = item.get("val")
            if filed is None or end is None or val is None:
                continue
            rows.append(
                {
                    "filed": pd.Timestamp(filed),
                    "start": pd.Timestamp(item["start"]) if item.get("start") else pd.NaT,
                    "end": pd.Timestamp(end),
                    "val": float(val),
                    "form": form,
                    "priority": priority,
                }
            )
    if not rows:
        return pd.DataFrame(columns=["filed", "start", "end", "val", "form", "priority"])
    df = pd.DataFrame(rows)
    df = df.sort_values(["filed", "priority", "end"]).reset_index(drop=True)
    return df


def _build_pit_ttm_series(df: pd.DataFrame) -> pd.Series:
    """Construct a strictly Point-in-Time TTM series indexed by `filed` date.

    At each distinct filing date `f`, only facts with `filed <= f` are visible.
    Prefers 4 distinct trailing quarters (70-115d duration) when available within
    the latest 400 days; otherwise falls back to the latest 10-K full-year fact
    (320-400d duration).
    """
    if df.empty:
        return pd.Series(dtype=float)

    df = df.dropna(subset=["start", "end", "filed", "val"]).copy()
    if df.empty:
        return pd.Series(dtype=float)

    df["dur"] = (df["end"] - df["start"]).dt.days
    is_annual = df["dur"].between(320, 405)
    is_quarter = df["dur"].between(70, 115)
    df = df[is_annual | is_quarter].copy()
    if df.empty:
        return pd.Series(dtype=float)

    df["kind"] = np.where(df["dur"] >= 320, "A", "Q")
    filing_dates = sorted(df["filed"].unique())

    pit_values: dict[pd.Timestamp, float] = {}
    # Incremental causal state: latest known value per (kind, period_end)
    known_annual: dict[pd.Timestamp, tuple[int, float]] = {}
    known_quarter: dict[pd.Timestamp, tuple[int, float]] = {}

    grouped = df.groupby("filed", sort=True)
    for fdate in filing_dates:
        batch = grouped.get_group(fdate)
        # Update known period values with facts filed on fdate (prefer higher-priority tag)
        for row in batch.itertuples(index=False):
            store = known_annual if row.kind == "A" else known_quarter
            prev = store.get(row.end)
            # Replace if unseen, same/higher tag priority, or restated in newer filing
            if prev is None or row.priority <= prev[0]:
                store[row.end] = (row.priority, row.val)

        # Compute TTM strictly from facts known as of fdate
        latest_a_end = max(known_annual.keys()) if known_annual else pd.NaT
        latest_q_end = max(known_quarter.keys()) if known_quarter else pd.NaT

        val_ttm = np.nan
        # If latest annual is as recent as or newer than latest quarter, use annual directly
        if pd.notna(latest_a_end) and (pd.isna(latest_q_end) or latest_a_end >= latest_q_end):
            val_ttm = known_annual[latest_a_end][1]
        elif pd.notna(latest_q_end):
            # Look for 4 distinct quarterly periods ending within 400 days of latest_q_end
            q_ends = sorted(
                [e for e in known_quarter if 0 <= (latest_q_end - e).days <= 400],
                reverse=True,
            )
            # Deduplicate near-identical quarter end dates (< 45 days apart)
            distinct_q: list[pd.Timestamp] = []
            for e in q_ends:
                if not distinct_q or (distinct_q[-1] - e).days >= 45:
                    distinct_q.append(e)
                if len(distinct_q) == 4:
                    break
            if len(distinct_q) == 4:
                val_ttm = float(sum(known_quarter[e][1] for e in distinct_q))
            elif pd.notna(latest_a_end):
                val_ttm = known_annual[latest_a_end][1]

        if np.isfinite(val_ttm):
            pit_values[fdate] = val_ttm

    if not pit_values:
        return pd.Series(dtype=float)
    s = pd.Series(pit_values).sort_index()
    return s


def _build_pit_balance_series(df: pd.DataFrame) -> pd.Series:
    """Construct a strictly Point-in-Time balance-sheet series indexed by `filed` date."""
    if df.empty:
        return pd.Series(dtype=float)

    df = df.dropna(subset=["end", "filed", "val"]).copy()
    if df.empty:
        return pd.Series(dtype=float)

    filing_dates = sorted(df["filed"].unique())
    known: dict[pd.Timestamp, tuple[int, float]] = {}
    pit_values: dict[pd.Timestamp, float] = {}

    grouped = df.groupby("filed", sort=True)
    for fdate in filing_dates:
        batch = grouped.get_group(fdate)
        for row in batch.itertuples(index=False):
            prev = known.get(row.end)
            if prev is None or row.priority <= prev[0]:
                known[row.end] = (row.priority, row.val)
        if known:
            latest_end = max(known.keys())
            pit_values[fdate] = known[latest_end][1]

    if not pit_values:
        return pd.Series(dtype=float)
    return pd.Series(pit_values).sort_index()


def _align_pit_to_calendar(
    pit_series: pd.Series,
    calendar: pd.DatetimeIndex,
    max_staleness_days: int = 210,
) -> pd.Series:
    """Align a filing-date-indexed series onto trading days with +1 BDay buffer (zero lookahead)."""
    if pit_series.empty:
        return pd.Series(np.nan, index=calendar, dtype=float)

    # Shift effective date by +1 business day so after-close / intraday filings are only used T+1
    s = pit_series.copy()
    s.index = pd.to_datetime(s.index).tz_localize(None) + pd.offsets.BDay(1)
    s = s.groupby(level=0).last().sort_index()

    left = pd.DataFrame({"date": calendar})
    right = pd.DataFrame({"date": s.index, "val": s.values, "eff_date": s.index})
    merged = pd.merge_asof(left, right, on="date", direction="backward")
    age_days = (merged["date"] - merged["eff_date"]).dt.days
    merged.loc[age_days > max_staleness_days, "val"] = np.nan
    return pd.Series(merged["val"].values, index=calendar, dtype=float)


def fetch_ticker_pit_fundamentals(
    ticker: str,
    cik: int,
    raw_cache_dir: Path,
    sleep_sec: float = 0.13,
) -> pd.DataFrame:
    """Fetch and parse raw PIT fundamental event table (indexed by `filed`) for one ticker."""
    raw_cache_dir.mkdir(parents=True, exist_ok=True)
    ticker_cache = raw_cache_dir / f"{ticker}.parquet"
    if ticker_cache.exists():
        return pd.read_parquet(ticker_cache)

    url = SEC_FACTS_URL.format(cik=cik)
    time.sleep(sleep_sec)
    resp = requests.get(url, headers=_sec_headers(), timeout=25)
    if resp.status_code != 200:
        empty = pd.DataFrame(
            columns=["net_income", "ocf", "equity", "assets", "liabilities", "shares"]
        )
        empty.to_parquet(ticker_cache)
        return empty

    facts_json = resp.json()
    series_map: dict[str, pd.Series] = {}
    for col, tags in FLOW_TAGS.items():
        df_facts = _extract_raw_facts(facts_json, tags, unit_preference=("USD",))
        series_map[col] = _build_pit_ttm_series(df_facts)
    for col, tags in BALANCE_TAGS.items():
        unit_pref = ("shares",) if col == "shares" else ("USD",)
        df_facts = _extract_raw_facts(facts_json, tags, unit_preference=unit_pref)
        series_map[col] = _build_pit_balance_series(df_facts)

    combined = pd.DataFrame(series_map).sort_index()
    combined.index.name = "filed"
    combined.to_parquet(ticker_cache)
    return combined


def align_pit_tables_to_calendar(
    pit_tables: dict[str, pd.DataFrame],
    tickers: list[str],
    calendar: pd.DatetimeIndex,
) -> dict[str, pd.DataFrame]:
    """Align per-ticker filing-date tables onto a common daily trading calendar."""
    fields = ["net_income", "ocf", "equity", "assets", "liabilities", "shares"]
    out: dict[str, dict[str, pd.Series]] = {f: {} for f in fields}

    for tkr in tickers:
        tbl = pit_tables.get(tkr)
        for f in fields:
            if tbl is not None and not tbl.empty and f in tbl.columns:
                s = tbl[f].dropna()
                out[f][tkr] = _align_pit_to_calendar(s, calendar)
            else:
                out[f][tkr] = pd.Series(np.nan, index=calendar, dtype=float)

    return {f: pd.DataFrame(out[f], index=calendar)[tickers] for f in fields}


def load_us_pit_fundamentals(
    tickers: list[str],
    calendar: pd.DatetimeIndex,
    cache_dir: Path = DATA_CACHE_DIR,
    force_refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Load strictly Point-in-Time US SEC EDGAR fundamentals aligned to `calendar`."""
    sec_dir = cache_dir / "sec_edgar"
    sec_dir.mkdir(parents=True, exist_ok=True)
    aligned_cache = {f: sec_dir / f"aligned_{f}.parquet" for f in ["net_income", "ocf", "equity", "assets", "liabilities", "shares"]}

    if not force_refresh and all(p.exists() for p in aligned_cache.values()):
        loaded = {f: pd.read_parquet(p) for f, p in aligned_cache.items()}
        if all(set(tickers).issubset(df.columns) for df in loaded.values()) and loaded["net_income"].index.equals(calendar):
            return {f: df[tickers] for f, df in loaded.items()}

    ticker_to_cik = _load_ticker_to_cik(sec_dir)
    raw_dir = sec_dir / "raw_pit"
    pit_tables: dict[str, pd.DataFrame] = {}

    for tkr in tickers:
        cik = ticker_to_cik.get(tkr.upper())
        if cik is None:
            continue
        try:
            pit_tables[tkr] = fetch_ticker_pit_fundamentals(tkr, cik, raw_dir)
        except Exception:
            continue

    aligned = align_pit_tables_to_calendar(pit_tables, tickers, calendar)
    for f, df in aligned.items():
        df.to_parquet(aligned_cache[f])
    return aligned
