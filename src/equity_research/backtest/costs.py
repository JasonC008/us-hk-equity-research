"""Market-specific execution friction model: stamp duty, levies, half-spread, and sqrt impact."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from equity_research.config import MarketCostConfig


@dataclass(frozen=True)
class CostBreakdown:
    """Per-rebalance execution cost components expressed as fractions of portfolio NAV."""

    total_cost: float
    stamp_duty: float
    levy_and_spread: float
    market_impact: float
    one_way_turnover: float


def compute_rebalance_costs(
    delta_w: np.ndarray,
    nav: float,
    adv_local: np.ndarray,
    daily_vol: np.ndarray,
    cost_config: MarketCostConfig,
) -> CostBreakdown:
    """Compute realistic execution costs for weight changes `delta_w = w_target - w_pre`.

    Components:
      1. Statutory stamp duty per side (10 bps/side on HKEX; 0 bps on US).
      2. Exchange/regulatory levies + baseline half bid-ask spread per side.
      3. Square-root market impact: kappa * sigma_daily * sqrt(notional / ADV), capped at 200 bps.
    """
    abs_dw = np.abs(np.asarray(delta_w, dtype=float))
    two_way = float(np.sum(abs_dw))
    if two_way <= 1e-12:
        return CostBreakdown(
            total_cost=0.0,
            stamp_duty=0.0,
            levy_and_spread=0.0,
            market_impact=0.0,
            one_way_turnover=0.0,
        )

    stamp_rate = cost_config.stamp_duty_bps / 10_000.0
    linear_rate = (cost_config.exchange_levy_bps + cost_config.base_half_spread_bps) / 10_000.0

    stamp_cost = float(np.sum(abs_dw * stamp_rate))
    levy_spread_cost = float(np.sum(abs_dw * linear_rate))

    notional = abs_dw * max(nav, 1.0)
    safe_adv = np.maximum(np.nan_to_num(adv_local, nan=cost_config.min_adv_local), 1.0)
    safe_vol = np.clip(np.nan_to_num(daily_vol, nan=0.02), 0.005, 0.15)
    participation = notional / safe_adv
    impact_rate = np.minimum(0.02, cost_config.impact_coeff * safe_vol * np.sqrt(participation))
    impact_cost = float(np.sum(abs_dw * impact_rate))

    total = stamp_cost + levy_spread_cost + impact_cost
    return CostBreakdown(
        total_cost=total,
        stamp_duty=stamp_cost,
        levy_and_spread=levy_spread_cost,
        market_impact=impact_cost,
        one_way_turnover=0.5 * two_way,
    )
