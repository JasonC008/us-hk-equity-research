"""Strictly causal portfolio risk overlays: US volatility/beta targeting and HK regime cash scaling."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def compute_us_vol_beta_overlay(
    weights: np.ndarray,
    cov_ann: np.ndarray,
    stock_betas: np.ndarray,
    target_vol: float = 0.16,
    max_beta: float = 1.10,
    min_exposure: float = 0.40,
) -> tuple[float, dict[str, float]]:
    """Compute causal gross equity exposure scalar for US vol & beta targeting.

    Caps ex-ante portfolio volatility at `target_vol` and ex-ante market beta at `max_beta`.
    Uninvested capital (1 - scalar) sits in cash (0% conservative proxy).
    """
    ex_ante_vol = float(np.sqrt(max(float(weights @ cov_ann @ weights), 1e-10)))
    ex_ante_beta = float(np.dot(weights, stock_betas))

    vol_scale = min(1.0, target_vol / ex_ante_vol) if ex_ante_vol > 1e-8 else 1.0
    beta_scale = min(1.0, max_beta / ex_ante_beta) if ex_ante_beta > 1e-8 else 1.0

    scalar = float(np.clip(min(vol_scale, beta_scale), min_exposure, 1.0))
    info = {
        "ex_ante_vol": ex_ante_vol,
        "ex_ante_beta": ex_ante_beta,
        "exposure_scalar": scalar,
    }
    return scalar, info


def compute_hk_causal_regime_scalar(
    bench_prices_past: pd.Series,
    vol_short: int = 21,
    vol_long: int = 126,
    trend_window: int = 126,
    vol_ratio_thresh: float = 1.15,
    min_exposure: float = 0.40,
    use_hmm: bool = False,
) -> tuple[float, dict[str, float]]:
    """Compute strictly causal HK cash-defense equity exposure scalar using ONLY data <= t.

    Default mode (low-parameter vol-trend regime):
      - Measures short/long realized volatility ratio (vol_21 / vol_126) and price vs 126d SMA.
      - When trend is negative and/or realized volatility spikes above threshold, smoothly
        scales equity allocation toward `min_exposure`.

    Optional HMM mode (`use_hmm=True`):
      - Fits a 2-state Gaussian HMM strictly on expanding past benchmark returns (<= t)
        and scales exposure inversely with the filtered posterior high-volatility probability.
    """
    px = bench_prices_past.dropna()
    rets = px.pct_change().dropna()
    if len(rets) < max(vol_long, trend_window):
        return 1.0, {"vol_ratio": 1.0, "trend_signal": 0.0, "exposure_scalar": 1.0}

    vol_s = float(rets.iloc[-vol_short:].std(ddof=1) * np.sqrt(252.0))
    vol_l = float(rets.iloc[-vol_long:].std(ddof=1) * np.sqrt(252.0))
    vol_ratio = vol_s / max(vol_l, 1e-8)

    sma = float(px.iloc[-trend_window:].mean())
    trend_gap = float(px.iloc[-1] / max(sma, 1e-8) - 1.0)

    if use_hmm:
        try:
            from hmmlearn.hmm import GaussianHMM

            obs = rets.iloc[-756:].to_numpy().reshape(-1, 1) * 100.0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = GaussianHMM(
                    n_components=2,
                    covariance_type="diag",
                    n_iter=60,
                    random_state=42,
                )
                model.fit(obs)
                post = model.predict_proba(obs)[-1]
                variances = model.covars_.reshape(-1)
                stress_state = int(np.argmax(variances))
                p_stress = float(post[stress_state])
            # Combine HMM stress probability with negative trend confirmation
            stress = p_stress if trend_gap < 0.0 else 0.5 * p_stress
            scalar = float(np.clip(1.0 - (1.0 - min_exposure) * stress, min_exposure, 1.0))
            return scalar, {
                "vol_ratio": vol_ratio,
                "trend_signal": trend_gap,
                "hmm_stress_prob": p_stress,
                "exposure_scalar": scalar,
            }
        except Exception:
            pass

    # Smooth, continuous, low-parameter causal stress score in [0, 1]
    # Component 1: Negative trend stress (0 when price >= SMA, ramps to 1 at -10% below SMA)
    trend_stress = float(np.clip(-trend_gap / 0.10, 0.0, 1.0))
    # Component 2: Volatility spike stress (0 below threshold, ramps to 1 at threshold + 0.5)
    vol_stress = float(np.clip((vol_ratio - vol_ratio_thresh) / 0.50, 0.0, 1.0))

    # Combined stress: trend breakdown drives baseline defense; vol spike amplifies it
    combined_stress = float(np.clip(0.65 * trend_stress + 0.35 * vol_stress, 0.0, 1.0))
    scalar = float(np.clip(1.0 - (1.0 - min_exposure) * combined_stress, min_exposure, 1.0))

    return scalar, {
        "vol_ratio": vol_ratio,
        "trend_signal": trend_gap,
        "stress_score": combined_stress,
        "exposure_scalar": scalar,
    }
