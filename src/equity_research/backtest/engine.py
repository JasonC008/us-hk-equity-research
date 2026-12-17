"""Strict T+1 open execution backtesting engine with daily weight drift and market-specific costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from equity_research.backtest.costs import compute_rebalance_costs
from equity_research.config import COV_LOOKBACK_DAYS
from equity_research.data.loader import MarketDataset
from equity_research.execution.allocator import allocate_target_holdings
from equity_research.optimizer.portfolio import OptimizerConfig, solve_convex_portfolio
from equity_research.risk.covariance import estimate_covariance
from equity_research.risk.overlays import (
    compute_hk_causal_regime_scalar,
    compute_us_vol_beta_overlay,
)


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration for one systematic portfolio sleeve."""

    name: str
    mode: str = "convex_mvo"            # 'baseline_top_quintile' or 'convex_mvo'
    risk_model: str = "ledoit_wolf"     # 'ledoit_wolf' or 'pca'
    pca_factors: int = 5
    use_overlay: bool = False
    hk_use_hmm: bool = False
    hk_vol_ratio_thresh: float = 1.15
    hk_min_exposure: float = 0.40
    us_target_vol: float = 0.16
    us_max_beta: float = 1.10
    discretize_lots: bool = False
    optimizer_config: OptimizerConfig | None = None
    top_quintile_frac: float = 0.20


@dataclass
class BacktestResult:
    """Complete daily PnL, weights, turnover, cost breakdown, and overlay telemetry."""

    name: str
    market: str
    gross_returns: pd.Series
    net_returns: pd.Series
    bench_returns: pd.Series
    weights_history: pd.DataFrame       # Target weights at each rebalance signal date
    rebalance_log: pd.DataFrame         # Per-rebalance turnover, costs, exposure, solver status
    annual_turnover: float              # Annualized 1-way turnover
    cost_drag_bps_yr: float
    stamp_drag_bps_yr: float
    impact_drag_bps_yr: float


def get_rebalance_dates(
    calendar: pd.DatetimeIndex,
    min_warmup_days: int = COV_LOOKBACK_DAYS + 5,
) -> pd.DatetimeIndex:
    """Return last trading day of each ISO week after warmup (handles Friday market holidays)."""
    s = pd.Series(calendar, index=calendar)
    iso = calendar.isocalendar()
    week_key = iso.year.astype(str) + "-" + iso.week.astype(str).str.zfill(2)
    weekly_last = s.groupby(week_key.to_numpy()).last().sort_values()
    cutoff = calendar[min(min_warmup_days, len(calendar) - 1)]
    # Exclude the very last calendar day because T+1 execution requires at least 1 subsequent day
    max_sig_date = calendar[-2]
    dates = weekly_last[(weekly_last >= cutoff) & (weekly_last <= max_sig_date)]
    return pd.DatetimeIndex(dates.values)


def compute_weekly_forward_returns(
    adj_open: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Compute strict T+1 open-to-next-T+1-open forward returns indexed by signal date `t_k`.

    For signal computed at close of `t_k`:
      entry price = adj_open at trading day after `t_k`
      exit price  = adj_open at trading day after `t_{k+1}`
    Zero overlap with close of `t_k`.
    """
    cal = adj_open.index
    exec_positions: list[tuple[pd.Timestamp, int]] = []
    for dt in rebalance_dates:
        pos = int(cal.searchsorted(dt, side="right"))
        if pos < len(cal):
            exec_positions.append((dt, pos))

    rows: dict[pd.Timestamp, pd.Series] = {}
    for idx in range(len(exec_positions) - 1):
        sig_dt, p_enter = exec_positions[idx]
        _, p_exit = exec_positions[idx + 1]
        enter_px = adj_open.iloc[p_enter]
        exit_px = adj_open.iloc[p_exit]
        ret = (exit_px / enter_px.replace(0.0, np.nan)) - 1.0
        rows[sig_dt] = ret.replace([np.inf, -np.inf], np.nan)

    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def _trailing_stock_betas(
    trailing_rets: pd.DataFrame,
    bench_trailing: pd.Series,
    tickers: list[str],
    window: int = 126,
) -> np.ndarray:
    """Compute trailing single-factor market beta for each ticker strictly from past data."""
    r = trailing_rets.iloc[-window:].reindex(columns=tickers)
    b = bench_trailing.reindex(r.index)
    var_b = float(b.var(ddof=1))
    if not np.isfinite(var_b) or var_b <= 1e-12:
        return np.ones(len(tickers), dtype=float)
    betas = np.ones(len(tickers), dtype=float)
    b_arr = b.to_numpy(dtype=float)
    for i, tkr in enumerate(tickers):
        s = r[tkr].to_numpy(dtype=float)
        mask = np.isfinite(s) & np.isfinite(b_arr)
        if mask.sum() >= 30:
            cov = float(np.cov(s[mask], b_arr[mask], ddof=1)[0, 1])
            betas[i] = float(np.clip(cov / var_b, -1.0, 3.0))
    return betas


def run_backtest(
    dataset: MarketDataset,
    alpha_scores: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    bt_config: BacktestConfig,
    start_date: str | None = None,
    end_date: str | None = None,
) -> BacktestResult:
    """Run strictly causal T+1 open execution backtest with daily weight drift and full cost tracking."""
    cal = dataset.adj_close.index
    tickers = dataset.tickers
    n_all = len(tickers)
    tkr_to_idx = {t: i for i, t in enumerate(tickers)}

    # Precompute daily returns strictly for simulation accounting
    cc_rets = dataset.adj_close.pct_change(fill_method=None).fillna(0.0)
    ov_rets = (dataset.adj_open / dataset.adj_close.shift(1) - 1.0).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    intra_rets = (dataset.adj_close / dataset.adj_open - 1.0).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    daily_vol_21 = cc_rets.rolling(21, min_periods=10).std().fillna(0.02)
    bench_cc = dataset.bench_adj_close.pct_change(fill_method=None).fillna(0.0)

    # Filter rebalance dates within optional evaluation window
    rebal = rebalance_dates.copy()
    if start_date is not None:
        rebal = rebal[rebal >= pd.Timestamp(start_date)]
    if end_date is not None:
        rebal = rebal[rebal <= pd.Timestamp(end_date)]

    # Map execution date (T+1 trading day after signal date) -> signal date
    exec_to_sig: dict[pd.Timestamp, pd.Timestamp] = {}
    for sig_dt in rebal:
        pos = int(cal.searchsorted(sig_dt, side="right"))
        if pos < len(cal):
            exec_dt = cal[pos]
            if end_date is None or exec_dt <= pd.Timestamp(end_date):
                exec_to_sig[exec_dt] = sig_dt

    if not exec_to_sig:
        raise ValueError("No valid execution dates found in backtest window.")

    first_exec = min(exec_to_sig.keys())
    last_day = cal[-1] if end_date is None else min(cal[-1], pd.Timestamp(end_date))
    sim_days = cal[(cal >= first_exec) & (cal <= last_day)]

    opt_cfg = bt_config.optimizer_config or OptimizerConfig(nav=dataset.cost_config.default_nav)

    # Portfolio state (weights across all tickers + implicit cash = 1 - sum(w))
    w_eod = np.zeros(n_all, dtype=float)
    nav_cur = dataset.cost_config.default_nav

    gross_ret_map: dict[pd.Timestamp, float] = {}
    net_ret_map: dict[pd.Timestamp, float] = {}
    target_w_records: dict[pd.Timestamp, np.ndarray] = {}
    rebal_logs: list[dict] = []

    for dt in sim_days:
        if dt in exec_to_sig:
            sig_dt = exec_to_sig[dt]
            sig_pos = int(cal.get_loc(sig_dt))

            # 1. Overnight drift from previous close (sig_dt) to current open (dt)
            r_ov = ov_rets.loc[dt].to_numpy(dtype=float)
            port_ov = float(np.dot(w_eod, r_ov))
            denom_ov = max(1.0 + port_ov, 1e-6)
            w_pre = (w_eod * (1.0 + r_ov)) / denom_ov

            # 2. Compute target weights strictly using data <= sig_dt (ZERO LOOKAHEAD)
            inv_mask = dataset.investable.loc[sig_dt]
            alpha_row = alpha_scores.loc[sig_dt] if sig_dt in alpha_scores.index else pd.Series(dtype=float)
            eligible = [
                t for t in tickers
                if bool(inv_mask.get(t, False)) and np.isfinite(alpha_row.get(t, np.nan))
            ]

            w_target = np.zeros(n_all, dtype=float)
            exposure_scalar = 1.0
            solver_status = "ok"
            relax_lvl = 0
            l1_lot_err = 0.0

            if len(eligible) >= 5:
                a_vec = alpha_row.reindex(eligible).to_numpy(dtype=float)
                elig_idx = [tkr_to_idx[t] for t in eligible]
                w_prev_elig = w_pre[elig_idx]

                # Causal HK regime overlay (computed strictly from benchmark prices <= sig_dt)
                if bt_config.use_overlay and dataset.market == "HK":
                    exposure_scalar, _ = compute_hk_causal_regime_scalar(
                        dataset.bench_adj_close.iloc[: sig_pos + 1],
                        vol_ratio_thresh=bt_config.hk_vol_ratio_thresh,
                        min_exposure=bt_config.hk_min_exposure,
                        use_hmm=bt_config.hk_use_hmm,
                    )

                if bt_config.mode == "baseline_top_quintile":
                    k = max(3, int(np.ceil(len(eligible) * bt_config.top_quintile_frac)))
                    top_local = np.argsort(a_vec)[-k:]
                    w_elig = np.zeros(len(eligible), dtype=float)
                    w_elig[top_local] = exposure_scalar / k
                    solver_status = "baseline_top_q"
                else:
                    # Strictly trailing covariance window ending at sig_dt (inclusive)
                    win_start = max(0, sig_pos - COV_LOOKBACK_DAYS + 1)
                    trail_rets = cc_rets.iloc[win_start : sig_pos + 1]
                    risk_res = estimate_covariance(
                        trail_rets,
                        eligible,
                        method=bt_config.risk_model,
                        n_factors=bt_config.pca_factors,
                    )
                    # Align to tickers retained by risk model
                    rm_tickers = risk_res.tickers
                    rm_idx = [tkr_to_idx[t] for t in rm_tickers]
                    a_rm = alpha_row.reindex(rm_tickers).to_numpy(dtype=float)
                    w_prev_rm = w_pre[rm_idx]
                    adv_rm = dataset.adv.loc[sig_dt, rm_tickers].to_numpy(dtype=float)

                    opt_res = solve_convex_portfolio(
                        alpha_z=a_rm,
                        cov_ann=risk_res.cov,
                        vols_ann=risk_res.vols,
                        w_prev=w_prev_rm,
                        tickers=rm_tickers,
                        sector_map=dataset.sector_map,
                        adv_local=adv_rm,
                        config=opt_cfg,
                        gross_exposure=exposure_scalar,
                    )
                    w_rm = opt_res.weights
                    solver_status = opt_res.status
                    relax_lvl = opt_res.relaxation_level

                    # Causal US ex-ante vol & beta targeting overlay
                    if bt_config.use_overlay and dataset.market == "US":
                        stock_betas = _trailing_stock_betas(
                            trail_rets,
                            bench_cc.iloc[win_start : sig_pos + 1],
                            rm_tickers,
                        )
                        us_scalar, _ = compute_us_vol_beta_overlay(
                            weights=w_rm,
                            cov_ann=risk_res.cov,
                            stock_betas=stock_betas,
                            target_vol=bt_config.us_target_vol,
                            max_beta=bt_config.us_max_beta,
                        )
                        exposure_scalar = us_scalar
                        w_rm = w_rm * us_scalar

                    w_elig = np.zeros(len(eligible), dtype=float)
                    rm_map = {t: w_rm[j] for j, t in enumerate(rm_tickers)}
                    for j, t in enumerate(eligible):
                        w_elig[j] = rm_map.get(t, 0.0)

                for j, idx_all in enumerate(elig_idx):
                    w_target[idx_all] = w_elig[j]

                # Optional board-lot / integer-share discretization (using causal sig_dt raw close)
                if bt_config.discretize_lots:
                    alloc = allocate_target_holdings(
                        target_weights=pd.Series(w_target, index=tickers),
                        raw_prices=dataset.raw_close.loc[sig_dt],
                        board_lots=dataset.board_lots,
                        nav=nav_cur,
                    )
                    w_target = alloc.actual_weights.reindex(tickers).fillna(0.0).to_numpy(dtype=float)
                    l1_lot_err = alloc.l1_weight_error

            # 3. Compute execution costs on actual trade delta = w_target - w_pre
            delta_w = w_target - w_pre
            adv_sig = dataset.adv.loc[sig_dt, tickers].to_numpy(dtype=float)
            vol_sig = daily_vol_21.loc[sig_dt, tickers].to_numpy(dtype=float)
            cost_bd = compute_rebalance_costs(
                delta_w=delta_w,
                nav=nav_cur,
                adv_local=adv_sig,
                daily_vol=vol_sig,
                cost_config=dataset.cost_config,
            )

            # 4. Intraday return on execution day dt (open -> close)
            r_intra = intra_rets.loc[dt].to_numpy(dtype=float)
            port_intra = float(np.dot(w_target, r_intra))

            gross_r = (1.0 + port_ov) * (1.0 + port_intra) - 1.0
            net_r = (1.0 + port_ov) * (1.0 - cost_bd.total_cost) * (1.0 + port_intra) - 1.0
            nav_cur = nav_cur * (1.0 + net_r)

            denom_intra = max(1.0 + port_intra, 1e-6)
            w_eod = (w_target * (1.0 + r_intra)) / denom_intra

            gross_ret_map[dt] = gross_r
            net_ret_map[dt] = net_r
            target_w_records[sig_dt] = w_target.copy()
            rebal_logs.append(
                {
                    "signal_date": sig_dt,
                    "exec_date": dt,
                    "n_holdings": int((w_target > 1e-4).sum()),
                    "gross_exposure": float(w_target.sum()),
                    "one_way_turnover": cost_bd.one_way_turnover,
                    "total_cost_bps": cost_bd.total_cost * 10_000.0,
                    "stamp_duty_bps": cost_bd.stamp_duty * 10_000.0,
                    "levy_spread_bps": cost_bd.levy_and_spread * 10_000.0,
                    "market_impact_bps": cost_bd.market_impact * 10_000.0,
                    "l1_lot_error_bps": l1_lot_err * 10_000.0,
                    "solver_status": solver_status,
                    "relaxation_level": relax_lvl,
                }
            )
        else:
            # Non-rebalance day: close-to-close return & natural weight drift
            r_day = cc_rets.loc[dt].to_numpy(dtype=float)
            port_r = float(np.dot(w_eod, r_day))
            denom = max(1.0 + port_r, 1e-6)
            w_eod = (w_eod * (1.0 + r_day)) / denom
            nav_cur = nav_cur * (1.0 + port_r)
            gross_ret_map[dt] = port_r
            net_ret_map[dt] = port_r

    gross_s = pd.Series(gross_ret_map, dtype=float).sort_index()
    net_s = pd.Series(net_ret_map, dtype=float).sort_index()
    bench_s = bench_cc.reindex(net_s.index).fillna(0.0)
    rebal_df = pd.DataFrame(rebal_logs)
    w_hist = pd.DataFrame.from_dict(target_w_records, orient="index", columns=tickers).sort_index()

    years = max(len(net_s) / 252.0, 1e-6)
    annual_turnover = float(rebal_df["one_way_turnover"].sum() / years) if not rebal_df.empty else 0.0
    cost_drag_bps = float(rebal_df["total_cost_bps"].sum() / years) if not rebal_df.empty else 0.0
    stamp_drag_bps = float(rebal_df["stamp_duty_bps"].sum() / years) if not rebal_df.empty else 0.0
    impact_drag_bps = float(rebal_df["market_impact_bps"].sum() / years) if not rebal_df.empty else 0.0

    return BacktestResult(
        name=bt_config.name,
        market=dataset.market,
        gross_returns=gross_s,
        net_returns=net_s,
        bench_returns=bench_s,
        weights_history=w_hist,
        rebalance_log=rebal_df,
        annual_turnover=annual_turnover,
        cost_drag_bps_yr=cost_drag_bps,
        stamp_drag_bps_yr=stamp_drag_bps,
        impact_drag_bps_yr=impact_drag_bps,
    )
