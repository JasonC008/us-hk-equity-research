"""Unit tests for HKEX board-lot rounding, cash conservation, and market-specific execution costs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from equity_research.backtest.costs import compute_rebalance_costs
from equity_research.config import HK_COST_CONFIG, US_COST_CONFIG
from equity_research.execution.allocator import allocate_target_holdings


def test_hk_board_lot_divisibility_and_cash_bounds() -> None:
    """Every HK allocated share count must be an exact multiple of its HKEX board lot with cash >= 0."""
    target_w = pd.Series(
        {
            "0700.HK": 0.25,
            "0005.HK": 0.20,
            "1299.HK": 0.20,
            "0939.HK": 0.20,
            "0941.HK": 0.15,
        }
    )
    prices = pd.Series(
        {
            "0700.HK": 410.0,
            "0005.HK": 72.5,
            "1299.HK": 58.0,
            "0939.HK": 6.10,
            "0941.HK": 74.0,
        }
    )
    lots = {
        "0700.HK": 100,
        "0005.HK": 400,
        "1299.HK": 200,
        "0939.HK": 1000,
        "0941.HK": 500,
    }
    nav = 5_000_000.0
    alloc = allocate_target_holdings(target_w, prices, lots, nav=nav)

    assert alloc.cash_residual >= -1e-6
    assert abs(alloc.invested_notional + alloc.cash_residual - nav) < 1e-4

    for row in alloc.holdings_df.itertuples(index=False):
        lot = lots[row.ticker]
        assert row.target_shares % lot == 0, f"{row.ticker} shares {row.target_shares} not divisible by lot {lot}"

    # Verify greedy refinement beats or matches pure floor L2 error
    pure_floor_w = []
    for t in target_w.index:
        lot_cost = prices[t] * lots[t]
        sh = int(np.floor((target_w[t] * nav) / lot_cost)) * lots[t]
        pure_floor_w.append((sh * prices[t]) / nav)
    floor_l2 = float(np.sqrt(np.sum((np.array(pure_floor_w) - target_w.to_numpy()) ** 2)))
    assert alloc.l2_weight_error <= floor_l2 + 1e-9


def test_hk_stamp_duty_and_cost_symmetry() -> None:
    """HK stamp duty must be charged at exactly 10 bps per side on both buys and sells."""
    # Buy +50% in stock 0, Sell -50% in stock 1 => two-way notional = 1.0 * NAV => 10 bps stamp duty
    delta_w = np.array([0.50, -0.50])
    adv = np.array([1e9, 1e9])
    vol = np.array([0.02, 0.02])

    hk_cost = compute_rebalance_costs(delta_w, nav=50_000_000.0, adv_local=adv, daily_vol=vol, cost_config=HK_COST_CONFIG)
    us_cost = compute_rebalance_costs(delta_w, nav=10_000_000.0, adv_local=adv, daily_vol=vol, cost_config=US_COST_CONFIG)

    assert abs(hk_cost.stamp_duty - 0.0010) < 1e-9  # 10 bps on 100% two-way turnover
    assert us_cost.stamp_duty == 0.0
    assert hk_cost.total_cost > us_cost.total_cost
    assert abs(hk_cost.one_way_turnover - 0.50) < 1e-9

    zero_cost = compute_rebalance_costs(np.zeros(2), nav=1e7, adv_local=adv, daily_vol=vol, cost_config=HK_COST_CONFIG)
    assert zero_cost.total_cost == 0.0
