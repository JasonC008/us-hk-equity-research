"""Pre-fetch and cache US/HK market data and SEC EDGAR PIT fundamentals."""

from __future__ import annotations

from equity_research.data import load_market_dataset, load_us_pit_fundamentals


def main() -> None:
    print("Loading US market dataset...")
    us = load_market_dataset("US")
    print(
        f"US loaded: {len(us.tickers)} tickers, {len(us.adj_close)} trading days "
        f"({us.adj_close.index.min().date()} -> {us.adj_close.index.max().date()})"
    )

    print("Loading HK market dataset...")
    hk = load_market_dataset("HK")
    print(
        f"HK loaded: {len(hk.tickers)} tickers, {len(hk.adj_close)} trading days "
        f"({hk.adj_close.index.min().date()} -> {hk.adj_close.index.max().date()})"
    )

    print("Fetching SEC EDGAR Point-in-Time US fundamentals (this caches locally)...")
    pit = load_us_pit_fundamentals(us.tickers, us.adj_close.index)
    for field, df in pit.items():
        cov = df.notna().mean().mean() * 100.0
        n_ok = (df.notna().mean() > 0.3).sum()
        print(f"  SEC PIT {field:12s}: mean daily coverage={cov:5.1f}%, tickers>30%={n_ok}/{len(us.tickers)}")


if __name__ == "__main__":
    main()
