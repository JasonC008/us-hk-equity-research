"""Strictly causal rolling covariance estimators: Ledoit-Wolf shrinkage & PCA statistical factor model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


@dataclass
class RiskModelResult:
    """Annualized positive-definite covariance matrix and diagnostics."""

    cov: np.ndarray              # (N, N) annualized PSD covariance matrix
    vols: np.ndarray             # (N,) annualized stock volatilities
    tickers: list[str]
    method: str
    diagnostics: dict[str, float]


def _clean_trailing_returns(
    trailing_returns: pd.DataFrame,
    tickers: list[str],
    min_obs: int = 60,
) -> tuple[np.ndarray, list[str]]:
    """Extract clean numeric return matrix for `tickers` strictly from trailing window."""
    sub = trailing_returns.reindex(columns=tickers).copy()
    # Clip extreme single-day vendor anomalies beyond +/- 40% before risk estimation
    sub = sub.clip(lower=-0.40, upper=0.40)
    # Fill isolated missing days with cross-sectional median or 0.0
    valid_counts = sub.notna().sum(axis=0)
    good_cols = [c for c in tickers if valid_counts.get(c, 0) >= min_obs]
    if not good_cols:
        good_cols = tickers
    mat = sub[good_cols].fillna(0.0).to_numpy(dtype=float)
    return mat, good_cols


def _ensure_psd(cov: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    """Symmetrize and floor eigenvalues to guarantee strict positive definiteness for cvxpy."""
    sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals_clipped = np.maximum(eigvals, floor)
    psd = (eigvecs * eigvals_clipped) @ eigvecs.T
    return 0.5 * (psd + psd.T)


def estimate_ledoit_wolf_cov(
    trailing_returns: pd.DataFrame,
    tickers: list[str],
    annualize: float = 252.0,
) -> RiskModelResult:
    """Ledoit-Wolf linear shrinkage covariance estimator (strictly causal on trailing_returns)."""
    mat, good_cols = _clean_trailing_returns(trailing_returns, tickers)
    n = len(good_cols)
    if mat.shape[0] < 20 or n == 0:
        cov = np.eye(n) * 0.04
        return RiskModelResult(
            cov=cov,
            vols=np.sqrt(np.diag(cov)),
            tickers=good_cols,
            method="ledoit_wolf",
            diagnostics={"shrinkage": 1.0, "cond_number": 1.0},
        )

    lw = LedoitWolf(assume_centered=False)
    lw.fit(mat)
    cov_ann = _ensure_psd(lw.covariance_ * annualize, floor=1e-5)
    eigvals = np.linalg.eigvalsh(cov_ann)
    cond = float(eigvals[-1] / max(eigvals[0], 1e-12))

    return RiskModelResult(
        cov=cov_ann,
        vols=np.sqrt(np.diag(cov_ann)),
        tickers=good_cols,
        method="ledoit_wolf",
        diagnostics={"shrinkage": float(lw.shrinkage_), "cond_number": cond},
    )


def estimate_pca_factor_cov(
    trailing_returns: pd.DataFrame,
    tickers: list[str],
    n_factors: int = 5,
    annualize: float = 252.0,
) -> RiskModelResult:
    """Statistical K-factor PCA risk model: Sigma = B Sigma_f B^T + D (strictly causal).

    Decomposes trailing returns via SVD into K orthogonal statistical factors plus a
    diagonal idiosyncratic variance matrix D, reducing estimation noise in high dimensions.
    """
    mat, good_cols = _clean_trailing_returns(trailing_returns, tickers)
    t_obs, n = mat.shape
    if t_obs < 30 or n < 3:
        return estimate_ledoit_wolf_cov(trailing_returns, tickers, annualize=annualize)

    k = min(n_factors, n - 1, t_obs - 2)
    centered = mat - mat.mean(axis=0, keepdims=True)
    # Sample covariance via SVD: centered = U S Vt => (1/(T-1)) centered^T centered = V (S^2/(T-1)) V^T
    _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    eigvals = (s_vals ** 2) / max(t_obs - 1, 1)
    total_var = float(np.sum(eigvals))

    # Top-K factor covariance
    v_k = vt[:k, :].T                  # (N, K)
    lam_k = eigvals[:k]                # (K,)
    factor_cov = (v_k * lam_k) @ v_k.T # (N, N)

    # Diagonal specific variance from residuals
    sample_diag = np.var(centered, axis=0, ddof=1)
    factor_diag = np.diag(factor_cov)
    idio_var = np.maximum(sample_diag - factor_diag, 1e-6)

    cov_daily = factor_cov + np.diag(idio_var)
    cov_ann = _ensure_psd(cov_daily * annualize, floor=1e-5)

    explained = float(np.sum(lam_k) / max(total_var, 1e-12))
    eigs_final = np.linalg.eigvalsh(cov_ann)
    cond = float(eigs_final[-1] / max(eigs_final[0], 1e-12))

    return RiskModelResult(
        cov=cov_ann,
        vols=np.sqrt(np.diag(cov_ann)),
        tickers=good_cols,
        method=f"pca_{k}f",
        diagnostics={"explained_var_ratio": explained, "cond_number": cond},
    )


def estimate_covariance(
    trailing_returns: pd.DataFrame,
    tickers: list[str],
    method: str = "ledoit_wolf",
    n_factors: int = 5,
    annualize: float = 252.0,
) -> RiskModelResult:
    """Dispatch to either 'ledoit_wolf' or 'pca' risk model."""
    if method == "ledoit_wolf":
        return estimate_ledoit_wolf_cov(trailing_returns, tickers, annualize=annualize)
    if method == "pca":
        return estimate_pca_factor_cov(
            trailing_returns, tickers, n_factors=n_factors, annualize=annualize
        )
    raise ValueError(f"Unknown risk model method: {method}")
