"""Whole-share (US) and HKEX board-lot (HK) target holdings allocator & order blotter exporter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class AllocationResult:
    """Discretized share/board-lot allocation and tracking-error diagnostics."""

    holdings_df: pd.DataFrame
    actual_weights: pd.Series
    cash_residual: float
    invested_notional: float
    l1_weight_error: float
    l2_weight_error: float


def allocate_target_holdings(
    target_weights: pd.Series,
    raw_prices: pd.Series,
    board_lots: dict[str, int],
    nav: float,
    prev_shares: pd.Series | None = None,
) -> AllocationResult:
    """Map continuous target weights into valid integer/board-lot shares under a cash constraint.

    Algorithm:
      1. Floor each target dollar allocation to the nearest whole board-lot multiple.
      2. Greedily allocate remaining investable cash (up to target equity notional) one board lot
         at a time to whichever position minimizes squared weight tracking error ||w_act - w_tgt||_2^2
         without violating non-negative cash.
    """
    tickers = list(target_weights.index)
    w_tgt = target_weights.fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    px = raw_prices.reindex(tickers).to_numpy(dtype=float)
    lots = np.array([max(int(board_lots.get(t, 1)), 1) for t in tickers], dtype=int)
    lot_cost = px * lots

    valid = np.isfinite(px) & (px > 0.0) & (w_tgt > 1e-8)
    target_equity_notional = float(np.sum(w_tgt[valid])) * nav

    # Step 1: Floor to board-lot multiples
    shares = np.zeros(len(tickers), dtype=int)
    for i in range(len(tickers)):
        if valid[i] and lot_cost[i] > 0:
            n_lots = int(np.floor((w_tgt[i] * nav) / lot_cost[i]))
            shares[i] = n_lots * lots[i]

    spent = float(np.sum(shares * np.nan_to_num(px, nan=0.0)))
    # Budget for greedy top-up: do not exceed target equity notional (or NAV)
    budget_cap = min(nav, target_equity_notional + 1e-6)

    # Step 2: Greedy L2 tracking-error reduction within remaining cash
    active_idxs = [i for i in range(len(tickers)) if valid[i]]
    max_iters = 500
    for _ in range(max_iters):
        rem_cash = budget_cap - spent
        best_i = -1
        best_gain = 0.0
        for i in active_idxs:
            c = lot_cost[i]
            if c <= rem_cash and c > 0:
                w_cur = (shares[i] * px[i]) / nav
                w_new = ((shares[i] + lots[i]) * px[i]) / nav
                err_before = (w_cur - w_tgt[i]) ** 2
                err_after = (w_new - w_tgt[i]) ** 2
                gain = err_before - err_after
                if gain > best_gain:
                    best_gain = gain
                    best_i = i
        if best_i < 0:
            break
        shares[best_i] += lots[best_i]
        spent += lot_cost[best_i]

    notional = shares * np.nan_to_num(px, nan=0.0)
    actual_w = notional / max(nav, 1.0)
    cash_res = nav - float(np.sum(notional))

    prev_s = (
        prev_shares.reindex(tickers).fillna(0).astype(int).to_numpy()
        if prev_shares is not None
        else np.zeros(len(tickers), dtype=int)
    )
    delta_shares = shares - prev_s
    trade_notional = delta_shares * np.nan_to_num(px, nan=0.0)

    holdings_df = pd.DataFrame(
        {
            "ticker": tickers,
            "board_lot": lots,
            "raw_price": px,
            "target_weight": w_tgt,
            "actual_weight": actual_w,
            "weight_diff": actual_w - w_tgt,
            "target_shares": shares,
            "prev_shares": prev_s,
            "order_shares": delta_shares,
            "holding_notional": notional,
            "order_notional": trade_notional,
        }
    )
    # Keep rows with either target weight or non-zero trade/holding
    keep = (
        (holdings_df["target_weight"] > 1e-6)
        | (holdings_df["target_shares"] > 0)
        | (holdings_df["order_shares"] != 0)
    )
    holdings_df = holdings_df.loc[keep].sort_values("actual_weight", ascending=False).reset_index(drop=True)

    l1_err = float(np.sum(np.abs(actual_w - w_tgt)))
    l2_err = float(np.sqrt(np.sum((actual_w - w_tgt) ** 2)))

    return AllocationResult(
        holdings_df=holdings_df,
        actual_weights=pd.Series(actual_w, index=tickers, dtype=float),
        cash_residual=float(cash_res),
        invested_notional=float(np.sum(notional)),
        l1_weight_error=l1_err,
        l2_weight_error=l2_err,
    )


def export_rebalance_blotter(
    allocation: AllocationResult,
    market: str,
    asof_date: pd.Timestamp,
    nav: float,
    currency: str,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Export clean CSV order blotter and JSON rebalance summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{market.lower()}_rebalance_{asof_date.strftime('%Y%m%d')}"
    csv_path = output_dir / f"{stem}.csv"
    json_path = output_dir / f"{stem}_summary.json"

    allocation.holdings_df.to_csv(csv_path, index=False)
    summary = {
        "market": market,
        "asof_signal_date": str(asof_date.date()),
        "currency": currency,
        "nav": nav,
        "invested_notional": round(allocation.invested_notional, 2),
        "cash_residual": round(allocation.cash_residual, 2),
        "invested_pct": round(100.0 * allocation.invested_notional / max(nav, 1.0), 4),
        "n_positions": int((allocation.holdings_df["target_shares"] > 0).sum()),
        "l1_weight_error_bps": round(allocation.l1_weight_error * 10_000.0, 2),
        "l2_weight_error_bps": round(allocation.l2_weight_error * 10_000.0, 2),
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return csv_path, json_path
