"""End-to-end reproducible research study for US and HK systematic equity sleeves.

Runs:
  1. Cached US/HK market data + SEC EDGAR Point-in-Time US fundamentals
  2. Pre-portfolio signal validation (Rank IC, ICIR, Newey-West t-stats, Q5-Q1, IC decay)
  3. Purged walk-forward alpha combiner comparison (Equal-Weight, IC-Weighted, Ridge, GBT)
  4. Controlled 4-stage ablation study (Baseline -> Convex MVO LW/PCA -> Risk Overlays -> Board Lots)
  5. HK causal overlay 2D parameter sensitivity check & multi-factor style attribution
  6. Latest whole-share / HKEX board-lot rebalance blotter export & publication figures
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from equity_research.backtest import (
    BacktestConfig,
    compute_weekly_forward_returns,
    get_rebalance_dates,
    run_backtest,
)
from equity_research.config import IS_END_DATE, OOS_START_DATE, ORDERS_DIR, REPORTS_DIR
from equity_research.data import load_market_dataset, load_us_pit_fundamentals
from equity_research.execution import allocate_target_holdings, export_rebalance_blotter
from equity_research.optimizer import OptimizerConfig
from equity_research.signals import (
    EqualWeightCombiner,
    ICWeightedCombiner,
    WalkForwardGBTCombiner,
    WalkForwardRidgeCombiner,
    build_signal_panel,
)
from equity_research.validation import (
    build_style_factor_returns,
    compute_ic_decay,
    compute_performance_summary,
    compute_signal_diagnostics,
    run_factor_attribution,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

FIG_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"


def _set_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "legend.frameon": False,
        }
    )


def _evaluate_market(market: str) -> dict:
    print(f"\n{'=' * 72}\nRUNNING {market} SYSTEMATIC EQUITY STUDY\n{'=' * 72}")
    ds = load_market_dataset(market)
    pit = load_us_pit_fundamentals(ds.tickers, ds.adj_close.index) if market == "US" else None

    signals = build_signal_panel(ds, pit_fundamentals=pit)
    rebal_dates = get_rebalance_dates(ds.adj_close.index)
    fwd_1w = compute_weekly_forward_returns(ds.adj_open, rebal_dates)

    rebal_is = rebal_dates[rebal_dates <= pd.Timestamp(IS_END_DATE)]
    rebal_oos = rebal_dates[rebal_dates >= pd.Timestamp(OOS_START_DATE)]

    print(
        f"[{market}] Tickers={len(ds.tickers)}, Signals={len(signals)} ({list(signals.keys())}), "
        f"Rebalance weeks: IS={len(rebal_is)}, OOS={len(rebal_oos)}"
    )

    # 1. Pre-portfolio signal validation (IS vs OOS) + IC Decay
    diag_is = compute_signal_diagnostics(signals, fwd_1w, rebal_is)
    diag_oos = compute_signal_diagnostics(signals, fwd_1w, rebal_oos)
    diag_full = compute_signal_diagnostics(signals, fwd_1w, rebal_dates)
    ic_decay = compute_ic_decay(signals, ds.adj_open, rebal_dates)

    diag_is.to_csv(TABLES_DIR / f"{market.lower()}_signal_diag_is.csv", index=False)
    diag_oos.to_csv(TABLES_DIR / f"{market.lower()}_signal_diag_oos.csv", index=False)
    diag_full.to_csv(TABLES_DIR / f"{market.lower()}_signal_diag_full.csv", index=False)
    ic_decay.to_csv(TABLES_DIR / f"{market.lower()}_ic_decay.csv")

    print(f"\n[{market}] Signal Diagnostics (In-Sample 2017-{IS_END_DATE[:4]}):")
    print(diag_is[["signal", "mean_rank_ic", "icir_ann", "nw_tstat", "q5_minus_q1_ann", "signal_autocorr_1w"]].to_string(index=False))

    # 2. Purged Walk-Forward Alpha Combiners
    combiners = [
        EqualWeightCombiner(),
        ICWeightedCombiner(purge_steps=2, min_train_weeks=26, shrinkage=0.5),
        WalkForwardRidgeCombiner(purge_steps=2, min_train_weeks=52, refit_every=8),
        WalkForwardGBTCombiner(purge_steps=2, min_train_weeks=52, refit_every=13),
    ]
    comb_alphas: dict[str, pd.DataFrame] = {}
    comb_rows: list[dict] = []
    import time as _t0
    for comb in combiners:
        tc = _t0.time()
        print(f"  Fitting combiner: {comb.name} ...", end=" ", flush=True)
        res = comb.fit_predict(signals, fwd_1w, rebal_dates)
        print(f"done ({_t0.time() - tc:.1f}s)", flush=True)
        comb_alphas[comb.name] = res.alpha
        oos_d = compute_signal_diagnostics({comb.name: res.alpha}, fwd_1w, rebal_oos)
        is_d = compute_signal_diagnostics({comb.name: res.alpha}, fwd_1w, rebal_is)
        comb_rows.append(
            {
                "combiner": comb.name,
                "is_rank_ic": float(is_d["mean_rank_ic"].iloc[0]) if not is_d.empty else np.nan,
                "is_icir": float(is_d["icir_ann"].iloc[0]) if not is_d.empty else np.nan,
                "oos_rank_ic": float(oos_d["mean_rank_ic"].iloc[0]) if not oos_d.empty else np.nan,
                "oos_icir": float(oos_d["icir_ann"].iloc[0]) if not oos_d.empty else np.nan,
                "oos_nw_tstat": float(oos_d["nw_tstat"].iloc[0]) if not oos_d.empty else np.nan,
                "oos_q5_q1_ann": float(oos_d["q5_minus_q1_ann"].iloc[0]) if not oos_d.empty else np.nan,
            }
        )
    comb_df = pd.DataFrame(comb_rows)
    comb_df.to_csv(TABLES_DIR / f"{market.lower()}_combiner_comparison.csv", index=False)
    print(f"\n[{market}] Purged Walk-Forward Combiner Comparison (IS vs OOS):")
    print(comb_df.to_string(index=False))

    # Choose principled primary alpha strictly by In-Sample ICIR between ICWeighted and Ridge (never peeking OOS)
    is_ic_w = comb_df.loc[comb_df["combiner"] == "ic_weighted", "is_icir"].iloc[0]
    is_ridge = comb_df.loc[comb_df["combiner"] == "walk_forward_ridge", "is_icir"].iloc[0]
    primary_comb = "walk_forward_ridge" if (np.isfinite(is_ridge) and is_ridge > is_ic_w) else "ic_weighted"
    primary_alpha = comb_alphas[primary_comb]
    print(f"[{market}] Primary alpha selected strictly on IS ICIR: {primary_comb}")

    # Market-aware optimizer config: HK penalizes turnover harder to reflect 10 bps/side stamp duty
    if market == "US":
        opt_cfg = OptimizerConfig(
            ic_prior=0.05,
            risk_aversion=3.0,
            turnover_penalty=0.015,
            max_weight=0.08,
            sector_active_bound=0.10,
            max_adv_participation=0.05,
            nav=ds.cost_config.default_nav,
        )
    else:
        opt_cfg = OptimizerConfig(
            ic_prior=0.05,
            risk_aversion=3.0,
            turnover_penalty=0.045,  # 3x US penalty to internalize 20 bps round-trip HK stamp duty
            max_weight=0.10,
            sector_active_bound=0.12,
            max_adv_participation=0.05,
            nav=ds.cost_config.default_nav,
        )

    # 3. Controlled 4-Stage Ablation Sleeves
    sleeve_configs: list[tuple[BacktestConfig, pd.DataFrame]] = [
        (
            BacktestConfig(
                name="1_Baseline_TopQuintile",
                mode="baseline_top_quintile",
                use_overlay=False,
                discretize_lots=False,
            ),
            primary_alpha,
        ),
        (
            BacktestConfig(
                name="2a_MVO_LedoitWolf",
                mode="convex_mvo",
                risk_model="ledoit_wolf",
                use_overlay=False,
                discretize_lots=False,
                optimizer_config=opt_cfg,
            ),
            primary_alpha,
        ),
        (
            BacktestConfig(
                name="2b_MVO_PCA5",
                mode="convex_mvo",
                risk_model="pca",
                pca_factors=5,
                use_overlay=False,
                discretize_lots=False,
                optimizer_config=opt_cfg,
            ),
            primary_alpha,
        ),
        (
            BacktestConfig(
                name="3a_MVO_Plus_Overlay",
                mode="convex_mvo",
                risk_model="ledoit_wolf",
                use_overlay=True,
                hk_use_hmm=False,
                discretize_lots=False,
                optimizer_config=opt_cfg,
            ),
            primary_alpha,
        ),
    ]

    if market == "HK":
        sleeve_configs.append(
            (
                BacktestConfig(
                    name="3b_MVO_Plus_HMM",
                    mode="convex_mvo",
                    risk_model="ledoit_wolf",
                    use_overlay=True,
                    hk_use_hmm=True,
                    discretize_lots=False,
                    optimizer_config=opt_cfg,
                ),
                primary_alpha,
            )
        )

    sleeve_configs.append(
        (
            BacktestConfig(
                name="4_MVO_Overlay_BoardLots",
                mode="convex_mvo",
                risk_model="ledoit_wolf",
                use_overlay=True,
                hk_use_hmm=False,
                discretize_lots=True,
                optimizer_config=opt_cfg,
            ),
            primary_alpha,
        )
    )

    # Also test alternative alpha combiners inside the same MVO engine for clean apples-to-apples comparison
    for alt_name in ("equal_weight", "walk_forward_ridge", "walk_forward_gbt"):
        if alt_name == primary_comb:
            continue
        sleeve_configs.append(
            (
                BacktestConfig(
                    name=f"AltAlpha_{alt_name}",
                    mode="convex_mvo",
                    risk_model="ledoit_wolf",
                    use_overlay=False,
                    discretize_lots=False,
                    optimizer_config=opt_cfg,
                ),
                comb_alphas[alt_name],
            )
        )

    n_trials_total = len(sleeve_configs)
    bt_results: dict[str, object] = {}
    full_rows: list[dict] = []
    oos_rows: list[dict] = []

    import time as _time
    for cfg, alpha_df in sleeve_configs:
        t_s = _time.time()
        print(f"  Running sleeve: {cfg.name} ...", end=" ", flush=True)
        res = run_backtest(ds, alpha_df, rebal_dates, cfg)
        print(f"done ({_time.time() - t_s:.1f}s)", flush=True)
        bt_results[cfg.name] = res

        # Full sample summary
        m_full = compute_performance_summary(
            net_returns=res.net_returns,
            bench_returns=res.bench_returns,
            gross_returns=res.gross_returns,
            annual_turnover=res.annual_turnover,
            cost_drag_bps_yr=res.cost_drag_bps_yr,
            stamp_drag_bps_yr=res.stamp_drag_bps_yr,
            impact_drag_bps_yr=res.impact_drag_bps_yr,
            n_trials=n_trials_total,
        )
        m_full["sleeve"] = cfg.name
        full_rows.append(m_full)

        # Strict OOS (2022-2026) summary
        oos_mask = res.net_returns.index >= pd.Timestamp(OOS_START_DATE)
        log_oos = res.rebalance_log[res.rebalance_log["exec_date"] >= pd.Timestamp(OOS_START_DATE)]
        oos_yrs = max(oos_mask.sum() / 252.0, 1e-6)
        m_oos = compute_performance_summary(
            net_returns=res.net_returns.loc[oos_mask],
            bench_returns=res.bench_returns.loc[oos_mask],
            gross_returns=res.gross_returns.loc[oos_mask],
            annual_turnover=float(log_oos["one_way_turnover"].sum() / oos_yrs) if not log_oos.empty else 0.0,
            cost_drag_bps_yr=float(log_oos["total_cost_bps"].sum() / oos_yrs) if not log_oos.empty else 0.0,
            stamp_drag_bps_yr=float(log_oos["stamp_duty_bps"].sum() / oos_yrs) if not log_oos.empty else 0.0,
            impact_drag_bps_yr=float(log_oos["market_impact_bps"].sum() / oos_yrs) if not log_oos.empty else 0.0,
            n_trials=n_trials_total,
        )
        m_oos["sleeve"] = cfg.name
        oos_rows.append(m_oos)

    df_full = pd.DataFrame(full_rows).set_index("sleeve")
    df_oos = pd.DataFrame(oos_rows).set_index("sleeve")
    df_full.to_csv(TABLES_DIR / f"{market.lower()}_ablation_full.csv")
    df_oos.to_csv(TABLES_DIR / f"{market.lower()}_ablation_oos.csv")

    cols_show = [
        "cagr", "bench_cagr", "sharpe", "max_drawdown", "active_return_ann",
        "information_ratio", "beta", "annual_turnover", "cost_drag_bps_yr", "dsr",
    ]
    print(f"\n[{market}] STRICT OUT-OF-SAMPLE (2022-2026) ABLATION SUMMARY:")
    print(df_oos[cols_show].round(4).to_string())

    # 4. Multi-Factor Style Attribution on Core MVO & Overlay Sleeves (OOS + Full)
    bench_cc = ds.bench_adj_close.pct_change(fill_method=None)
    style_factors = build_style_factor_returns(ds.adj_close, ds.dollar_volume, ds.investable, bench_cc)
    attr_mvo_full = run_factor_attribution(bt_results["2a_MVO_LedoitWolf"].net_returns, style_factors)
    attr_mvo_oos = run_factor_attribution(
        bt_results["2a_MVO_LedoitWolf"].net_returns.loc[lambda s: s.index >= pd.Timestamp(OOS_START_DATE)],
        style_factors,
    )
    attr_ov_oos = run_factor_attribution(
        bt_results["3a_MVO_Plus_Overlay"].net_returns.loc[lambda s: s.index >= pd.Timestamp(OOS_START_DATE)],
        style_factors,
    )
    attr_df = pd.DataFrame(
        {
            "MVO_Full": attr_mvo_full,
            "MVO_OOS": attr_mvo_oos,
            "MVO_Overlay_OOS": attr_ov_oos,
        }
    )
    attr_df.to_csv(TABLES_DIR / f"{market.lower()}_factor_attribution.csv")

    # 5. HK 2D Parameter Sensitivity Grid (strictly OOS 2022-2026)
    hk_sens_df = None
    if market == "HK":
        print("\n[HK] Running 2D causal overlay parameter sensitivity grid (OOS)...")
        sens_rows: list[dict] = []
        for vr in (1.05, 1.15, 1.25):
            for me in (0.30, 0.40, 0.50):
                scfg = BacktestConfig(
                    name=f"sens_vr{vr}_me{me}",
                    mode="convex_mvo",
                    risk_model="ledoit_wolf",
                    use_overlay=True,
                    hk_vol_ratio_thresh=vr,
                    hk_min_exposure=me,
                    optimizer_config=opt_cfg,
                )
                sres = run_backtest(ds, primary_alpha, rebal_dates, scfg, start_date=OOS_START_DATE)
                sm = compute_performance_summary(sres.net_returns, sres.bench_returns, n_trials=9)
                sens_rows.append(
                    {
                        "vol_ratio_thresh": vr,
                        "min_exposure": me,
                        "oos_sharpe": sm["sharpe"],
                        "oos_max_dd": sm["max_drawdown"],
                        "oos_cagr": sm["cagr"],
                        "oos_ir": sm["information_ratio"],
                    }
                )
        hk_sens_df = pd.DataFrame(sens_rows)
        hk_sens_df.to_csv(TABLES_DIR / "hk_overlay_sensitivity_oos.csv", index=False)
        print(hk_sens_df.round(4).to_string(index=False))

    # 6. Export latest rebalance order blotter (Whole-Share US / HKEX Board-Lots HK)
    flagship = bt_results["3a_MVO_Plus_Overlay"]
    last_sig_dt = flagship.weights_history.index[-1]
    prev_sig_dt = flagship.weights_history.index[-2]
    prev_alloc = allocate_target_holdings(
        target_weights=flagship.weights_history.loc[prev_sig_dt],
        raw_prices=ds.raw_close.loc[prev_sig_dt],
        board_lots=ds.board_lots,
        nav=ds.cost_config.default_nav,
    )
    prev_shares = prev_alloc.holdings_df.set_index("ticker")["target_shares"]
    latest_alloc = allocate_target_holdings(
        target_weights=flagship.weights_history.loc[last_sig_dt],
        raw_prices=ds.raw_close.loc[last_sig_dt],
        board_lots=ds.board_lots,
        nav=ds.cost_config.default_nav,
        prev_shares=prev_shares,
    )
    csv_p, json_p = export_rebalance_blotter(
        allocation=latest_alloc,
        market=market,
        asof_date=last_sig_dt,
        nav=ds.cost_config.default_nav,
        currency=ds.cost_config.currency,
        output_dir=ORDERS_DIR,
    )
    print(f"[{market}] Exported rebalance blotter: {csv_p.name} (L1 lot error = {latest_alloc.l1_weight_error * 1e4:.2f} bps)")

    return {
        "market": market,
        "dataset": ds,
        "primary_comb": primary_comb,
        "diag_is": diag_is,
        "diag_oos": diag_oos,
        "diag_full": diag_full,
        "ic_decay": ic_decay,
        "comb_df": comb_df,
        "bt_results": bt_results,
        "ablation_full": df_full,
        "ablation_oos": df_oos,
        "attribution": attr_df,
        "hk_sensitivity": hk_sens_df,
        "latest_blotter_summary": json.loads(json_p.read_text(encoding="utf-8")),
    }


def _generate_figures(us_res: dict, hk_res: dict) -> None:
    _set_plot_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: Signal Diagnostics (ICIR) & Multi-Horizon IC Decay ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for col_idx, res in enumerate((us_res, hk_res)):
        mkt = res["market"]
        d_is = res["diag_is"].set_index("signal")["icir_ann"]
        d_oos = res["diag_oos"].set_index("signal")["icir_ann"].reindex(d_is.index)
        x = np.arange(len(d_is))
        w = 0.36
        ax = axes[0, col_idx]
        ax.bar(x - w / 2, d_is.values, width=w, label="In-Sample (2017-2021)", color="#2b5c8f")
        ax.bar(x + w / 2, d_oos.values, width=w, label="Out-of-Sample (2022-2026)", color="#d97706")
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(d_is.index, rotation=32, ha="right", fontsize=8.5)
        ax.set_ylabel("Annualized Rank ICIR")
        ax.set_title(f"{mkt}: Pre-Portfolio Signal ICIR (IS vs. OOS)")
        ax.legend(fontsize=8)

        ax2 = axes[1, col_idx]
        decay = res["ic_decay"]
        horizons = [1, 2, 4, 8, 12]
        for sig_name in decay.index[:6]:
            ax2.plot(horizons, decay.loc[sig_name].values, marker="o", linewidth=1.6, label=sig_name)
        ax2.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
        ax2.set_xticks(horizons)
        ax2.set_xticklabels([f"{h}w" for h in horizons])
        ax2.set_xlabel("Forward Return Horizon (T+1 Open-to-Open)")
        ax2.set_ylabel("Mean Cross-Sectional Rank IC")
        ax2.set_title(f"{mkt}: Multi-Horizon Signal IC Decay")
        ax2.legend(fontsize=7.5, ncol=2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_signal_diagnostics.png")
    plt.close(fig)

    # --- Figure 2: US Out-of-Sample (2022-2026) Ablation ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    us_bt = us_res["bt_results"]
    oos_dt = pd.Timestamp(OOS_START_DATE)
    sleeves_plot = [
        ("1_Baseline_TopQuintile", "Baseline Top-Quintile EW", "#94a3b8", "--"),
        ("2a_MVO_LedoitWolf", "Convex MVO (Ledoit-Wolf)", "#1d4ed8", "-"),
        ("2b_MVO_PCA5", "Convex MVO (PCA 5-Factor)", "#0d9488", "-."),
        ("3a_MVO_Plus_Overlay", "MVO + Vol/Beta Overlay", "#b91c1c", "-"),
        ("4_MVO_Overlay_BoardLots", "MVO + Overlay + Whole Shares", "#7c3aed", ":"),
    ]

    bench_oos = us_bt["2a_MVO_LedoitWolf"].bench_returns.loc[lambda s: s.index >= oos_dt]
    axes[0, 0].plot((1 + bench_oos).cumprod(), label="SPY Benchmark", color="black", linewidth=2.0)
    for key, lbl, clr, ls in sleeves_plot:
        r = us_bt[key].net_returns.loc[lambda s: s.index >= oos_dt]
        eq = (1 + r).cumprod()
        axes[0, 0].plot(eq, label=lbl, color=clr, linestyle=ls, linewidth=1.6)
        dd = eq / eq.cummax() - 1.0
        axes[0, 1].plot(dd * 100.0, label=lbl, color=clr, linestyle=ls, linewidth=1.4)
        act_cum = (1 + (r - bench_oos.reindex(r.index).fillna(0.0))).cumprod() - 1.0
        axes[1, 0].plot(act_cum * 100.0, label=lbl, color=clr, linestyle=ls, linewidth=1.5)

    bench_dd = (1 + bench_oos).cumprod()
    bench_dd = (bench_dd / bench_dd.cummax() - 1.0) * 100.0
    axes[0, 1].plot(bench_dd, label="SPY Benchmark", color="black", linewidth=1.8)
    axes[0, 0].set_title("US OOS (2022–2026) Net Cumulative Wealth ($1)")
    axes[0, 0].legend(fontsize=7.5)
    axes[0, 1].set_title("US OOS Drawdown (%)")
    axes[0, 1].set_ylabel("Drawdown (%)")
    axes[1, 0].axhline(0.0, color="black", linewidth=0.8)
    axes[1, 0].set_title("US OOS Cumulative Active Return vs. SPY (%)")
    axes[1, 0].set_ylabel("Active Return (%)")

    # Bar chart: Turnover & Cost Drag across stages
    us_oos_tbl = us_res["ablation_oos"].loc[[s[0] for s in sleeves_plot]]
    x = np.arange(len(sleeves_plot))
    ax_bar = axes[1, 1]
    ax_bar.bar(x - 0.18, us_oos_tbl["annual_turnover"] * 100.0, width=0.35, color="#2563eb", label="1-Way Ann. Turnover (%)")
    ax_bar_r = ax_bar.twinx()
    ax_bar_r.bar(x + 0.18, us_oos_tbl["cost_drag_bps_yr"], width=0.35, color="#ea580c", label="Total Cost Drag (bps/yr)")
    ax_bar_r.spines["top"].set_visible(False)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(["Base", "MVO-LW", "MVO-PCA", "+Overlay", "+Shares"], fontsize=8.5)
    ax_bar.set_ylabel("1-Way Turnover (%/yr)", color="#2563eb")
    ax_bar_r.set_ylabel("Cost Drag (bps/yr)", color="#ea580c")
    ax_bar.set_title("US OOS Turnover & Execution Cost Reduction")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_us_ablation.png")
    plt.close(fig)

    # --- Figure 3: HK Out-of-Sample (2022-2026) Ablation & Regime Exposure ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    hk_bt = hk_res["bt_results"]
    hk_sleeves = [
        ("1_Baseline_TopQuintile", "Baseline Top-Quintile EW", "#94a3b8", "--"),
        ("2a_MVO_LedoitWolf", "Convex MVO (Ledoit-Wolf)", "#1d4ed8", "-"),
        ("3a_MVO_Plus_Overlay", "MVO + Vol-Trend Cash Overlay", "#b91c1c", "-"),
        ("3b_MVO_Plus_HMM", "MVO + Expanding HMM Overlay", "#059669", "-."),
        ("4_MVO_Overlay_BoardLots", "MVO + Overlay + HKEX Board Lots", "#7c3aed", ":"),
    ]
    hk_bench_oos = hk_bt["2a_MVO_LedoitWolf"].bench_returns.loc[lambda s: s.index >= oos_dt]
    axes[0, 0].plot((1 + hk_bench_oos).cumprod(), label="2800.HK Benchmark", color="black", linewidth=2.0)
    for key, lbl, clr, ls in hk_sleeves:
        r = hk_bt[key].net_returns.loc[lambda s: s.index >= oos_dt]
        eq = (1 + r).cumprod()
        axes[0, 0].plot(eq, label=lbl, color=clr, linestyle=ls, linewidth=1.6)
        dd = eq / eq.cummax() - 1.0
        axes[0, 1].plot(dd * 100.0, label=lbl, color=clr, linestyle=ls, linewidth=1.4)

    hk_bdd = (1 + hk_bench_oos).cumprod()
    hk_bdd = (hk_bdd / hk_bdd.cummax() - 1.0) * 100.0
    axes[0, 1].plot(hk_bdd, label="2800.HK Benchmark", color="black", linewidth=1.8)
    axes[0, 0].set_title("HK OOS (2022–2026) Net Cumulative Wealth (HK$1)")
    axes[0, 0].legend(fontsize=7.5)
    axes[0, 1].set_title("HK OOS Drawdown (%)")
    axes[0, 1].set_ylabel("Drawdown (%)")

    # Regime Exposure time series
    log_vt = hk_bt["3a_MVO_Plus_Overlay"].rebalance_log
    log_vt = log_vt[log_vt["exec_date"] >= oos_dt]
    log_hmm = hk_bt["3b_MVO_Plus_HMM"].rebalance_log
    log_hmm = log_hmm[log_hmm["exec_date"] >= oos_dt]
    axes[1, 0].plot(log_vt["exec_date"], log_vt["gross_exposure"] * 100.0, label="Vol-Trend Cash Defense", color="#b91c1c", linewidth=1.5)
    axes[1, 0].plot(log_hmm["exec_date"], log_hmm["gross_exposure"] * 100.0, label="Expanding 2-State HMM", color="#059669", linewidth=1.3, alpha=0.85)
    axes[1, 0].set_ylim(25, 108)
    axes[1, 0].set_ylabel("Gross Equity Exposure (%)")
    axes[1, 0].set_title("HK OOS Causal Cash-Defense Exposure Schedule")
    axes[1, 0].legend(fontsize=8)

    # Stacked Cost Drag Breakdown (Stamp Duty vs Spread/Levy vs Market Impact)
    hk_oos_tbl = hk_res["ablation_oos"].loc[[s[0] for s in hk_sleeves]]
    x = np.arange(len(hk_sleeves))
    stamp = hk_oos_tbl["stamp_drag_bps_yr"].to_numpy()
    imp = hk_oos_tbl["impact_drag_bps_yr"].to_numpy()
    other = np.maximum(hk_oos_tbl["cost_drag_bps_yr"].to_numpy() - stamp - imp, 0.0)
    axes[1, 1].bar(x, stamp, label="HK Stamp Duty (10 bps/side)", color="#dc2626")
    axes[1, 1].bar(x, other, bottom=stamp, label="Spread + HKEX/SFC Levies", color="#f59e0b")
    axes[1, 1].bar(x, imp, bottom=stamp + other, label="Sqrt Market Impact", color="#475569")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(["Base", "MVO-LW", "+VolTrend", "+HMM", "+Lots"], fontsize=8.5)
    axes[1, 1].set_ylabel("Annual Cost Drag (bps/yr)")
    axes[1, 1].set_title("HK OOS Execution Cost Breakdown (Stamp Duty Dominance)")
    axes[1, 1].legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_hk_ablation.png")
    plt.close(fig)

    # --- Figure 4: HK 2D Sensitivity Heatmap & Multi-Factor Style Attribution ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sens = hk_res["hk_sensitivity"]
    piv_sh = sens.pivot(index="vol_ratio_thresh", columns="min_exposure", values="oos_sharpe")
    piv_dd = sens.pivot(index="vol_ratio_thresh", columns="min_exposure", values="oos_max_dd")
    im = axes[0].imshow(piv_sh.to_numpy(), cmap="YlGnBu", aspect="auto")
    axes[0].set_xticks(range(len(piv_sh.columns)))
    axes[0].set_xticklabels([f"{c:.0%}" for c in piv_sh.columns])
    axes[0].set_yticks(range(len(piv_sh.index)))
    axes[0].set_yticklabels([f"{r:.2f}" for r in piv_sh.index])
    axes[0].set_xlabel("Minimum Equity Exposure Floor")
    axes[0].set_ylabel("Vol Ratio Threshold (21d / 126d)")
    axes[0].set_title("HK OOS Regime Overlay Sensitivity (Sharpe / MaxDD)")
    for i in range(len(piv_sh.index)):
        for j in range(len(piv_sh.columns)):
            sh_v = piv_sh.iloc[i, j]
            dd_v = piv_dd.iloc[i, j] * 100.0
            axes[0].text(j, i, f"SR {sh_v:.2f}\nDD {dd_v:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold")
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label="OOS Sharpe")

    # Style Factor Betas (US vs HK MVO OOS)
    factors = ["MKT", "MOM", "LOW_VOL", "LIQ_SIZE", "ST_REV"]
    us_b = [us_res["attribution"].loc[f"beta_{f}", "MVO_OOS"] for f in factors]
    hk_b = [hk_res["attribution"].loc[f"beta_{f}", "MVO_OOS"] for f in factors]
    xf = np.arange(len(factors))
    axes[1].bar(xf - 0.18, us_b, width=0.35, label="US MVO (OOS)", color="#1d4ed8")
    axes[1].bar(xf + 0.18, hk_b, width=0.35, label="HK MVO (OOS)", color="#b91c1c")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(xf)
    axes[1].set_xticklabels(factors)
    axes[1].set_ylabel("OLS Factor Loading (Beta)")
    axes[1].set_title("OOS Multi-Factor Style Exposure (MVO Ledoit-Wolf)")
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_sensitivity_and_attribution.png")
    plt.close(fig)
    print(f"\nSaved 4 publication figures to {FIG_DIR}")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    us_res = _evaluate_market("US")
    hk_res = _evaluate_market("HK")
    _generate_figures(us_res, hk_res)

    summary = {
        "us_primary_combiner": us_res["primary_comb"],
        "hk_primary_combiner": hk_res["primary_comb"],
        "us_blotter": us_res["latest_blotter_summary"],
        "hk_blotter": hk_res["latest_blotter_summary"],
    }
    (REPORTS_DIR / "study_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nStudy completed successfully.")


if __name__ == "__main__":
    main()
