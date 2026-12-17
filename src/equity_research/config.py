"""Market configurations, universes, sector maps, HKEX board lots, and cost schedules."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_CACHE_DIR = PROJECT_ROOT / "data_cache"
REPORTS_DIR = PROJECT_ROOT / "reports"
ORDERS_DIR = REPORTS_DIR / "orders"

# Chronological experiment splits (strictly enforced to prevent OOS leakage)
START_DATE = "2016-01-01"
IS_END_DATE = "2021-12-31"
OOS_START_DATE = "2022-01-01"
END_DATE = "2026-12-16"

# Signal & risk estimation parameters
MIN_HISTORY_DAYS = 252
COV_LOOKBACK_DAYS = 252
ADV_LOOKBACK_DAYS = 21
REBALANCE_FREQ = "W-FRI"  # Signal computed at Friday close, executed at next open (T+1)


@dataclass(frozen=True)
class MarketCostConfig:
    """Realistic market-specific execution friction parameters."""

    market: str
    currency: str
    stamp_duty_bps: float       # Charged per side (buy and sell)
    exchange_levy_bps: float    # SFC / HKEX / SEC / exchange levies per side
    base_half_spread_bps: float # Baseline half bid-ask spread for liquid names
    impact_coeff: float         # Square-root market impact coefficient kappa
    max_adv_participation: float
    default_nav: float          # Default portfolio capital base in local currency
    min_adv_local: float        # Minimum 21d median ADV in local currency to be investable
    min_price_local: float      # Minimum share price filter


US_COST_CONFIG = MarketCostConfig(
    market="US",
    currency="USD",
    stamp_duty_bps=0.0,
    exchange_levy_bps=0.10,
    base_half_spread_bps=2.0,
    impact_coeff=0.15,
    max_adv_participation=0.05,
    default_nav=10_000_000.0,
    min_adv_local=20_000_000.0,
    min_price_local=5.0,
)

# HKEX statutory fees: 0.10% (10 bps) ad valorem stamp duty per side
# + 0.00565% HKEX trading fee + 0.0027% SFC levy + 0.00015% AFRC levy (~0.85 bps)
HK_COST_CONFIG = MarketCostConfig(
    market="HK",
    currency="HKD",
    stamp_duty_bps=10.0,
    exchange_levy_bps=0.85,
    base_half_spread_bps=4.0,
    impact_coeff=0.20,
    max_adv_participation=0.05,
    default_nav=50_000_000.0,
    min_adv_local=30_000_000.0,
    min_price_local=1.0,
)

# 88 liquid US large-cap equities spanning all 11 GICS sectors (benchmarked to SPY)
US_SECTOR_MAP: dict[str, str] = {
    # Information Technology (12)
    "AAPL": "Tech", "MSFT": "Tech", "NVDA": "Tech", "AVGO": "Tech",
    "ORCL": "Tech", "CRM": "Tech", "AMD": "Tech", "ADBE": "Tech",
    "CSCO": "Tech", "ACN": "Tech", "TXN": "Tech", "QCOM": "Tech",
    # Financials (11)
    "JPM": "Financials", "BAC": "Financials", "WFC": "Financials", "GS": "Financials",
    "MS": "Financials", "BLK": "Financials", "C": "Financials", "SCHW": "Financials",
    "AXP": "Financials", "CB": "Financials", "PGR": "Financials",
    # Health Care (11)
    "UNH": "HealthCare", "JNJ": "HealthCare", "LLY": "HealthCare", "ABBV": "HealthCare",
    "MRK": "HealthCare", "TMO": "HealthCare", "ABT": "HealthCare", "DHR": "HealthCare",
    "PFE": "HealthCare", "AMGN": "HealthCare", "BMY": "HealthCare",
    # Consumer Discretionary (9)
    "AMZN": "ConsDisc", "TSLA": "ConsDisc", "HD": "ConsDisc", "MCD": "ConsDisc",
    "NKE": "ConsDisc", "LOW": "ConsDisc", "SBUX": "ConsDisc", "TJX": "ConsDisc",
    "BKNG": "ConsDisc",
    # Communication Services (7)
    "GOOGL": "CommServ", "META": "CommServ", "NFLX": "CommServ", "DIS": "CommServ",
    "CMCSA": "CommServ", "VZ": "CommServ", "T": "CommServ",
    # Industrials (10)
    "CAT": "Industrials", "UNP": "Industrials", "HON": "Industrials", "RTX": "Industrials",
    "DE": "Industrials", "GE": "Industrials", "BA": "Industrials", "LMT": "Industrials",
    "UPS": "Industrials", "ETN": "Industrials",
    # Consumer Staples (8)
    "WMT": "ConsStaples", "PG": "ConsStaples", "COST": "ConsStaples", "KO": "ConsStaples",
    "PEP": "ConsStaples", "PM": "ConsStaples", "CL": "ConsStaples", "MDLZ": "ConsStaples",
    # Energy (6)
    "XOM": "Energy", "CVX": "Energy", "COP": "Energy", "SLB": "Energy",
    "EOG": "Energy", "MPC": "Energy",
    # Utilities (5)
    "NEE": "Utilities", "DUK": "Utilities", "SO": "Utilities", "D": "Utilities",
    "AEP": "Utilities",
    # Real Estate (4)
    "PLD": "RealEstate", "AMT": "RealEstate", "EQIX": "RealEstate", "SPG": "RealEstate",
    # Materials (5)
    "LIN": "Materials", "APD": "Materials", "SHW": "Materials", "FCX": "Materials",
    "NEM": "Materials",
}

US_BENCHMARK = "SPY"

# 52 liquid HKEX / Hang Seng equities with sector classification and real HKEX board-lot sizes
HK_SECTOR_MAP: dict[str, str] = {
    # Technology & Internet
    "0700.HK": "Tech", "9988.HK": "Tech", "3690.HK": "Tech", "1810.HK": "Tech",
    "9618.HK": "Tech", "9999.HK": "Tech", "0992.HK": "Tech", "2382.HK": "Tech",
    "0981.HK": "Tech",
    # Financials & Insurance
    "0005.HK": "Financials", "1299.HK": "Financials", "0388.HK": "Financials",
    "0939.HK": "Financials", "1398.HK": "Financials", "3988.HK": "Financials",
    "2318.HK": "Financials", "2628.HK": "Financials", "3968.HK": "Financials",
    "2388.HK": "Financials", "0011.HK": "Financials",
    # Property & REITs
    "0016.HK": "Property", "1113.HK": "Property", "0688.HK": "Property",
    "1109.HK": "Property", "0823.HK": "Property", "0960.HK": "Property",
    "1997.HK": "Property", "0012.HK": "Property",
    # Energy & Materials
    "0883.HK": "Energy", "0857.HK": "Energy", "0386.HK": "Energy",
    "1088.HK": "Energy", "2899.HK": "Energy",
    # Utilities & Telecom
    "0941.HK": "TelecomUtil", "0762.HK": "TelecomUtil", "0002.HK": "TelecomUtil",
    "0003.HK": "TelecomUtil", "0006.HK": "TelecomUtil", "1038.HK": "TelecomUtil",
    # Consumer & Healthcare
    "1211.HK": "Consumer", "0175.HK": "Consumer", "2020.HK": "Consumer",
    "2313.HK": "Consumer", "2319.HK": "Consumer", "0288.HK": "Consumer",
    "1928.HK": "Consumer", "0027.HK": "Consumer", "1093.HK": "HealthCare",
    "1177.HK": "HealthCare", "2269.HK": "HealthCare",
    # Industrials & Conglomerates
    "0001.HK": "Industrials", "0066.HK": "Industrials", "0669.HK": "Industrials",
    "0267.HK": "Industrials",
}

HK_BOARD_LOTS: dict[str, int] = {
    "0700.HK": 100,  "9988.HK": 100,  "3690.HK": 100,  "1810.HK": 200,
    "9618.HK": 50,   "9999.HK": 100,  "0992.HK": 2000, "2382.HK": 100,
    "0981.HK": 500,  "0005.HK": 400,  "1299.HK": 200,  "0388.HK": 100,
    "0939.HK": 1000, "1398.HK": 1000, "3988.HK": 1000, "2318.HK": 500,
    "2628.HK": 1000, "3968.HK": 500,  "2388.HK": 500,  "0011.HK": 100,
    "0016.HK": 500,  "1113.HK": 500,  "0688.HK": 500,  "1109.HK": 500,
    "0823.HK": 100,  "0960.HK": 500,  "1997.HK": 1000, "0012.HK": 1000,
    "0883.HK": 1000, "0857.HK": 2000, "0386.HK": 2000, "1088.HK": 500,
    "2899.HK": 2000, "0941.HK": 500,  "0762.HK": 2000, "0002.HK": 500,
    "0003.HK": 1000, "0006.HK": 500,  "1038.HK": 500,  "1211.HK": 500,
    "0175.HK": 1000, "2020.HK": 200,  "2313.HK": 100,  "2319.HK": 1000,
    "0288.HK": 500,  "1928.HK": 400,  "0027.HK": 1000, "1093.HK": 2000,
    "1177.HK": 1000, "2269.HK": 500,  "0001.HK": 500,  "0066.HK": 500,
    "0669.HK": 500,  "0267.HK": 1000,
}

HK_BENCHMARK = "2800.HK"
