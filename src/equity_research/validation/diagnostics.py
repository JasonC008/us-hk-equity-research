"""Pre-portfolio signal validation: Rank IC, ICIR, Newey-West t-stats, Q1-Q5 spreads, IC decay, and DSR."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew, spearmanr
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hac


def newey_west_tstat(series: pd.Series, maxlags: int | None = None) -> float:
    """Compute Newey-West HAC autocorrelation-robust t-statistic for mean != 0."""
    s = series.dropna().to_numpy(dtype=float)
    n = len(s)
    if n < 8 or np.std(s, ddof=1) < 1e-12:
        return np.nan
    lags = maxlags if maxlags is not None else max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    lags = min(lags, n - 2)
    X = np.ones((n, 1))
    res = OLS(s, X).fit()
    cov = cov_hac(res, nlags=lags)
    se = float(np.sqrt(max(cov[0, 0], 1e-16)))
    return float(s.mean() / se)


def compute_rank_ic_series(
    signal: pd.DataFrame,
    forward_returns: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    min_names: int = 10,
) -> pd.Series:
    """Compute cross-sectional Spearman Rank IC on each rebalance date."""
    ics: dict[pd.Timestamp, float] = {}
    for dt in rebalance_dates:
        if dt not in signal.index or dt not in forward_returns.index:
            continue
        pair = pd.concat([signal.loc[dt], forward_returns.loc[dt]], axis=1).dropna()
        if len(pair) < min_names:
            continue
        s_vals = pair.iloc[:, 0].to_numpy()
        r_vals = pair.iloc[:, 1].to_numpy()
        if np.std(s_vals) < 1e-12 or np.std(r_vals) < 1e-12:
            continue
        corr, _ = spearmanr(s_vals, r_vals)
        if np.isfinite(corr):
            ics[dt] = float(corr)
    return pd.Series(ics, dtype=float).sort_index()


def compute_quantile_spreads(
    signal: pd.DataFrame,
    forward_returns: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    n_quantiles: int = 5,
    periods_per_year: float = 52.0,
) -> tuple[pd.Series, float, float]:
    """Compute annualized Q1..Q5 mean forward returns, Q5-Q1 spread, and monotonicity score."""
    q_rows: list[pd.Series] = []
    for dt in rebalance_dates:
        if dt not in signal.index or dt not in forward_returns.index:
            continue
        pair = pd.concat(
            {"sig": signal.loc[dt], "ret": forward_returns.loc[dt]}, axis=1
        ).dropna()
        if len(pair) < n_quantiles * 3:
            continue
        try:
            bins = pd.qcut(pair["sig"].rank(method="first"), q=n_quantiles, labels=False)
        except ValueError:
            continue
        q_ret = pair.groupby(bins)["ret"].mean()
        q_rows.append(q_ret)

    if not q_rows:
        empty = pd.Series(np.nan, index=range(1, n_quantiles + 1))
        return empty, np.nan, np.nan

    q_df = pd.DataFrame(q_rows)
    q_means_ann = q_df.mean(axis=0) * periods_per_year
    q_means_ann.index = [int(i) + 1 for i in q_means_ann.index]
    spread_ann = float(q_means_ann.iloc[-1] - q_means_ann.iloc[0])
    mono, _ = spearmanr(np.arange(1, len(q_means_ann) + 1), q_means_ann.to_numpy())
    return q_means_ann, spread_ann, float(mono) if np.isfinite(mono) else np.nan


def compute_signal_diagnostics(
    signals: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    periods_per_year: float = 52.0,
) -> pd.DataFrame:
    """Generate full pre-portfolio diagnostic table for every signal in `signals`."""
    rows: list[dict] = []
    for name, sig_df in signals.items():
        ic_s = compute_rank_ic_series(sig_df, forward_returns, rebalance_dates)
        if ic_s.empty:
            continue
        mean_ic = float(ic_s.mean())
        std_ic = float(ic_s.std(ddof=1))
        icir = float((mean_ic / std_ic) * np.sqrt(periods_per_year)) if std_ic > 1e-12 else np.nan
        nw_t = newey_west_tstat(ic_s)
        hit_rate = float((ic_s > 0).mean())

        # Autocorrelation of cross-sectional signal across consecutive rebalances (persistence/turnover proxy)
        sub_sig = sig_df.reindex(rebalance_dates)
        autocorrs: list[float] = []
        for i in range(1, len(sub_sig)):
            p = pd.concat([sub_sig.iloc[i - 1], sub_sig.iloc[i]], axis=1).dropna()
            if len(p) >= 10 and p.iloc[:, 0].std() > 1e-12 and p.iloc[:, 1].std() > 1e-12:
                c, _ = spearmanr(p.iloc[:, 0], p.iloc[:, 1])
                if np.isfinite(c):
                    autocorrs.append(float(c))
        sig_autocorr = float(np.mean(autocorrs)) if autocorrs else np.nan

        _, q5_q1_ann, mono = compute_quantile_spreads(
            sig_df, forward_returns, rebalance_dates, n_quantiles=5, periods_per_year=periods_per_year
        )

        rows.append(
            {
                "signal": name,
                "n_weeks": len(ic_s),
                "mean_rank_ic": mean_ic,
                "ic_std": std_ic,
                "icir_ann": icir,
                "nw_tstat": nw_t,
                "ic_hit_rate": hit_rate,
                "q5_minus_q1_ann": q5_q1_ann,
                "q_monotonicity": mono,
                "signal_autocorr_1w": sig_autocorr,
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("icir_ann", ascending=False).reset_index(drop=True)
    return df


def compute_ic_decay(
    signals: dict[str, pd.DataFrame],
    adj_open: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    horizons_weeks: tuple[int, ...] = (1, 2, 4, 8, 12),
) -> pd.DataFrame:
    """Measure multi-horizon Rank IC decay using strict T+1 open-to-open forward returns."""
    cal = adj_open.index
    # Map each rebalance date t to its T+1 execution date index
    exec_pos: dict[pd.Timestamp, int] = {}
    for dt in rebalance_dates:
        pos = cal.searchsorted(dt, side="right")
        if pos < len(cal):
            exec_pos[dt] = int(pos)

    valid_dates = pd.DatetimeIndex(exec_pos.keys())
    decay_rows: dict[str, dict[str, float]] = {name: {} for name in signals}

    for h in horizons_weeks:
        step_days = h * 5
        fwd_rows: dict[pd.Timestamp, pd.Series] = {}
        for dt in valid_dates:
            p0 = exec_pos[dt]
            p1 = p0 + step_days
            if p1 < len(cal):
                fwd_rows[dt] = adj_open.iloc[p1] / adj_open.iloc[p0] - 1.0
        fwd_df = pd.DataFrame.from_dict(fwd_rows, orient="index")
        for name, sig_df in signals.items():
            ic_s = compute_rank_ic_series(sig_df, fwd_df, fwd_df.index)
            decay_rows[name][f"{h}w"] = float(ic_s.mean()) if not ic_s.empty else np.nan

    return pd.DataFrame.from_dict(decay_rows, orient="index")


def compute_deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int = 1,
    periods_per_year: float = 252.0,
) -> dict[str, float]:
    """Compute Probabilistic Sharpe Ratio (PSR) and Deflated Sharpe Ratio (DSR).

    Implements Bailey & Lopez de Prado (2014) accounting for sample skewness,
    kurtosis, observation count T, and multiple-testing selection bias across N trials.
    """
    r = returns.dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 20 or np.std(r, ddof=1) < 1e-12:
        return {"sr_per_period": np.nan, "sr_threshold": np.nan, "psr": np.nan, "dsr": np.nan}

    sr = float(np.mean(r) / np.std(r, ddof=1))
    g3 = float(skew(r, bias=False))
    # scipy kurtosis(fisher=False) gives raw kurtosis (3.0 for normal)
    g4 = float(kurtosis(r, fisher=False, bias=False))

    # Expected maximum Sharpe ratio under N independent zero-skill trials
    euler_gamma = 0.5772156649015329
    if n_trials <= 1:
        sr_star = 0.0
    else:
        # Cross-sectional variance of trial Sharpe ratios approximated conservatively by 1/T
        sr_std = np.sqrt(1.0 / n)
        z1 = norm.ppf(1.0 - 1.0 / n_trials)
        z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        sr_star = float(sr_std * ((1.0 - euler_gamma) * z1 + euler_gamma * z2))

    def _psr_vs(benchmark_sr: float) -> float:
        denom_sq = 1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * (sr ** 2)
        denom = float(np.sqrt(max(denom_sq, 1e-8)))
        z = (sr - benchmark_sr) * np.sqrt(n - 1.0) / denom
        return float(norm.cdf(z))

    return {
        "sr_per_period": sr,
        "sr_annualized": float(sr * np.sqrt(periods_per_year)),
        "sr_threshold_ann": float(sr_star * np.sqrt(periods_per_year)),
        "psr": _psr_vs(0.0),
        "dsr": _psr_vs(sr_star),
    }
