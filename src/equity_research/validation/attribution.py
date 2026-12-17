"""Benchmark-relative performance summaries and multi-factor style return attribution."""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hac

from equity_research.validation.diagnostics import compute_deflated_sharpe_ratio, newey_west_tstat


def compute_performance_summary(
    net_returns: pd.Series,
    bench_returns: pd.Series,
    gross_returns: pd.Series | None = None,
    annual_turnover: float = np.nan,
    cost_drag_bps_yr: float = np.nan,
    stamp_drag_bps_yr: float = np.nan,
    impact_drag_bps_yr: float = np.nan,
    n_trials: int = 8,
    periods_per_year: float = 252.0,
) -> dict[str, float]:
    """Compute institutional benchmark-relative & risk-adjusted metrics."""
    df = pd.concat({"port": net_returns, "bench": bench_returns}, axis=1).dropna()
    if len(df) < 20:
        return {}

    r = df["port"]
    b = df["bench"]
    active = r - b
    n = len(df)

    # Compounded annual growth rate (CAGR)
    eq = (1.0 + r).cumprod()
    beq = (1.0 + b).cumprod()
    years = n / periods_per_year
    cagr = float(eq.iloc[-1] ** (1.0 / years) - 1.0) if eq.iloc[-1] > 0 else np.nan
    bench_cagr = float(beq.iloc[-1] ** (1.0 / years) - 1.0) if beq.iloc[-1] > 0 else np.nan

    vol = float(r.std(ddof=1) * np.sqrt(periods_per_year))
    sharpe = float((r.mean() / r.std(ddof=1)) * np.sqrt(periods_per_year)) if vol > 1e-12 else np.nan

    downside = r[r < 0.0]
    down_vol = float(downside.std(ddof=1) * np.sqrt(periods_per_year)) if len(downside) > 2 else np.nan
    sortino = float((r.mean() * periods_per_year) / down_vol) if (np.isfinite(down_vol) and down_vol > 1e-12) else np.nan

    dd = eq / eq.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-8 else np.nan

    # Benchmark-relative metrics
    active_ann = float(active.mean() * periods_per_year)
    te_ann = float(active.std(ddof=1) * np.sqrt(periods_per_year))
    ir = float(active_ann / te_ann) if te_ann > 1e-12 else np.nan
    active_tstat = newey_west_tstat(active)

    # CAPM Beta & Jensen's Alpha (with Newey-West HAC t-stat)
    X = np.column_stack([np.ones(n), b.to_numpy()])
    ols = OLS(r.to_numpy(), X).fit()
    lags = max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    hac_cov = cov_hac(ols, nlags=min(lags, n - 2))
    alpha_daily = float(ols.params[0])
    beta = float(ols.params[1])
    alpha_ann = alpha_daily * periods_per_year
    alpha_tstat = float(alpha_daily / np.sqrt(max(hac_cov[0, 0], 1e-16)))

    dsr_info = compute_deflated_sharpe_ratio(r, n_trials=n_trials, periods_per_year=periods_per_year)

    gross_cagr = np.nan
    gross_ir = np.nan
    if gross_returns is not None:
        gdf = pd.concat({"g": gross_returns, "b": bench_returns}, axis=1).dropna()
        if len(gdf) >= 20:
            geq = (1.0 + gdf["g"]).cumprod()
            gy = len(gdf) / periods_per_year
            gross_cagr = float(geq.iloc[-1] ** (1.0 / gy) - 1.0)
            g_act = gdf["g"] - gdf["b"]
            g_te = float(g_act.std(ddof=1) * np.sqrt(periods_per_year))
            gross_ir = float((g_act.mean() * periods_per_year) / g_te) if g_te > 1e-12 else np.nan

    return {
        "n_days": float(n),
        "cagr": cagr,
        "gross_cagr": gross_cagr,
        "bench_cagr": bench_cagr,
        "ann_vol": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "active_return_ann": active_ann,
        "tracking_error_ann": te_ann,
        "information_ratio": ir,
        "gross_ir": gross_ir,
        "active_nw_tstat": active_tstat,
        "beta": beta,
        "jensen_alpha_ann": alpha_ann,
        "jensen_alpha_nw_tstat": alpha_tstat,
        "annual_turnover": annual_turnover,
        "cost_drag_bps_yr": cost_drag_bps_yr,
        "stamp_drag_bps_yr": stamp_drag_bps_yr,
        "impact_drag_bps_yr": impact_drag_bps_yr,
        "psr": dsr_info["psr"],
        "dsr": dsr_info["dsr"],
    }


def build_style_factor_returns(
    adj_close: pd.DataFrame,
    dollar_volume: pd.DataFrame,
    investable: pd.DataFrame,
    bench_returns: pd.Series,
) -> pd.DataFrame:
    """Construct causal daily long-short style factor proxies (Market, Size/Liq, Momentum, LowVol, Reversal).

    Uses strictly lagged (t-1) factor rankings so style attribution has zero lookahead.
    """
    rets = adj_close.pct_change(fill_method=None)
    # 1-day lagged signals for daily factor mimicking portfolios (Q5 - Q1)
    inv_lag = investable.shift(1, fill_value=False).astype(bool)
    mom = (adj_close.shift(21) / adj_close.shift(252) - 1.0).shift(1).where(inv_lag)
    low_vol = (-rets.rolling(63, min_periods=30).std()).shift(1).where(inv_lag)
    liq_size = np.log(dollar_volume.rolling(21, min_periods=10).median().clip(lower=1.0)).shift(1).where(inv_lag)
    st_rev = (-adj_close.pct_change(5, fill_method=None)).shift(1).where(inv_lag)

    def _ls_factor(score_df: pd.DataFrame) -> pd.Series:
        out: dict[pd.Timestamp, float] = {}
        for dt in rets.index:
            s = score_df.loc[dt].dropna()
            r = rets.loc[dt].reindex(s.index).dropna()
            s = s.reindex(r.index)
            if len(s) < 15:
                continue
            k = max(3, int(len(s) * 0.25))
            ranked = s.sort_values()
            short_leg = r.loc[ranked.index[:k]].mean()
            long_leg = r.loc[ranked.index[-k:]].mean()
            out[dt] = float(long_leg - short_leg)
        return pd.Series(out, dtype=float)

    factors = pd.DataFrame(
        {
            "MKT": bench_returns.reindex(rets.index),
            "MOM": _ls_factor(mom),
            "LOW_VOL": _ls_factor(low_vol),
            "LIQ_SIZE": _ls_factor(liq_size),
            "ST_REV": _ls_factor(st_rev),
        },
        index=rets.index,
    )
    return factors


def run_factor_attribution(
    port_returns: pd.Series,
    style_factors: pd.DataFrame,
    periods_per_year: float = 252.0,
) -> dict[str, float]:
    """Decompose portfolio returns into Market + Style Factor betas and idiosyncratic alpha (HAC)."""
    df = pd.concat([port_returns.rename("port"), style_factors], axis=1).dropna()
    if len(df) < 30:
        return {}

    y = df["port"].to_numpy(dtype=float)
    f_cols = list(style_factors.columns)
    X = np.column_stack([np.ones(len(df)), df[f_cols].to_numpy(dtype=float)])
    ols = OLS(y, X).fit()
    lags = max(1, int(np.floor(4.0 * (len(df) / 100.0) ** (2.0 / 9.0))))
    hac = cov_hac(ols, nlags=min(lags, len(df) - 2))
    se = np.sqrt(np.maximum(np.diag(hac), 1e-16))
    tstats = ols.params / se

    out: dict[str, float] = {
        "r_squared": float(ols.rsquared),
        "idio_alpha_ann": float(ols.params[0] * periods_per_year),
        "idio_alpha_nw_tstat": float(tstats[0]),
    }
    for j, col in enumerate(f_cols, start=1):
        out[f"beta_{col}"] = float(ols.params[j])
        out[f"tstat_{col}"] = float(tstats[j])
        out[f"contrib_ann_{col}"] = float(ols.params[j] * df[col].mean() * periods_per_year)
    return out
