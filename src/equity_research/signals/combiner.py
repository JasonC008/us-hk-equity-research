"""Purged walk-forward cross-sectional alpha combiners (Equal-Weight, IC-Weighted, Ridge, GBT).

Every combiner enforces a strict embargo/purge gap: when predicting alpha at rebalance
date `t`, training targets consist exclusively of forward returns whose realization window
ended on or before `t` (zero forward-return overlap or lookahead).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor


@dataclass
class CombinerResult:
    """Combined cross-sectional alpha scores indexed by rebalance dates."""

    alpha: pd.DataFrame
    feature_weights: pd.DataFrame | None = None
    diagnostics: dict[str, float] | None = None


def _precompute_weekly_panel(
    signals: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
) -> tuple[list[np.ndarray | None], list[np.ndarray | None], list[str]]:
    """Precompute per-rebalance-date standardized (X_k, y_k) slices once for fast causal slicing.

    Each slice k depends strictly on signals at date k and forward_returns[k] (zero cross-date mixing).
    """
    feat_names = list(signals.keys())
    n_f = len(feat_names)
    X_list: list[np.ndarray | None] = []
    y_list: list[np.ndarray | None] = []

    for dt in rebalance_dates:
        if dt not in forward_returns.index:
            X_list.append(None)
            y_list.append(None)
            continue
        y_row = forward_returns.loc[dt].dropna()
        if len(y_row) < 10:
            X_list.append(None)
            y_list.append(None)
            continue
        y_cs = (y_row - y_row.mean()) / (y_row.std(ddof=1) + 1e-8)
        mat = pd.DataFrame({f: signals[f].loc[dt] for f in feat_names}).reindex(y_cs.index)
        enough = mat.notna().sum(axis=1) >= max(1, n_f // 2)
        mat = mat.loc[enough].fillna(0.0)
        y_aligned = y_cs.loc[mat.index]
        if len(mat) < 8:
            X_list.append(None)
            y_list.append(None)
            continue
        X_list.append(mat.to_numpy(dtype=float))
        y_list.append(y_aligned.to_numpy(dtype=float))

    return X_list, y_list, feat_names


def _slice_training_rows(
    X_list: list[np.ndarray | None],
    y_list: list[np.ndarray | None],
    current_idx: int,
    purge_steps: int = 2,
    max_lookback_weeks: int | None = 208,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate precomputed slices strictly over [start_idx, current_idx - purge_steps]."""
    end_idx = current_idx - purge_steps
    if end_idx < 0:
        return np.empty((0, 0)), np.empty((0,)), np.empty((0,), dtype=int)
    start_idx = 0 if max_lookback_weeks is None else max(0, end_idx - max_lookback_weeks + 1)

    X_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    d_chunks: list[np.ndarray] = []
    for k in range(start_idx, end_idx + 1):
        xk = X_list[k]
        yk = y_list[k]
        if xk is not None and yk is not None:
            X_chunks.append(xk)
            y_chunks.append(yk)
            d_chunks.append(np.full(len(yk), k, dtype=int))

    if not X_chunks:
        return np.empty((0, 0)), np.empty((0,)), np.empty((0,), dtype=int)
    return np.vstack(X_chunks), np.concatenate(y_chunks), np.concatenate(d_chunks)


def _extract_feature_matrix(
    signals: dict[str, pd.DataFrame],
    dt: pd.Timestamp,
    tickers: list[str],
    feat_names: list[str],
) -> tuple[np.ndarray, pd.Index]:
    mat = pd.DataFrame({f: signals[f].loc[dt] for f in feat_names}).reindex(tickers)
    enough = mat.notna().sum(axis=1) >= max(1, len(feat_names) // 2)
    mat = mat.loc[enough].fillna(0.0)
    return mat.to_numpy(dtype=float), mat.index


def _standardize_row(s: pd.Series) -> pd.Series:
    valid = s.dropna()
    if len(valid) < 3 or valid.std(ddof=1) == 0:
        return s
    return (s - valid.mean()) / valid.std(ddof=1)


class BaseAlphaCombiner(ABC):
    """Interface for strictly causal cross-sectional alpha combiners."""

    name: str = "base"

    @abstractmethod
    def fit_predict(
        self,
        signals: dict[str, pd.DataFrame],
        forward_returns: pd.DataFrame,
        rebalance_dates: pd.DatetimeIndex,
    ) -> CombinerResult:
        """Produce standardized cross-sectional alpha scores on `rebalance_dates`."""


class EqualWeightCombiner(BaseAlphaCombiner):
    """Zero-parameter equal-weighted average of standardized cross-sectional signals."""

    name = "equal_weight"

    def fit_predict(
        self,
        signals: dict[str, pd.DataFrame],
        forward_returns: pd.DataFrame,
        rebalance_dates: pd.DatetimeIndex,
    ) -> CombinerResult:
        feat_names = list(signals.keys())
        tickers = list(next(iter(signals.values())).columns)
        alpha = pd.DataFrame(np.nan, index=rebalance_dates, columns=tickers, dtype=float)
        weights = pd.DataFrame(
            1.0 / len(feat_names), index=rebalance_dates, columns=feat_names, dtype=float
        )

        for dt in rebalance_dates:
            X, idx = _extract_feature_matrix(signals, dt, tickers, feat_names)
            if len(idx) == 0:
                continue
            raw = pd.Series(X.mean(axis=1), index=idx)
            alpha.loc[dt, idx] = _standardize_row(raw)

        return CombinerResult(alpha=alpha, feature_weights=weights)


class ICWeightedCombiner(BaseAlphaCombiner):
    """Expanding-window Rank-IC-weighted blend shrunk toward equal weight (strictly purged)."""

    name = "ic_weighted"

    def __init__(
        self,
        purge_steps: int = 2,
        min_train_weeks: int = 26,
        shrinkage: float = 0.5,
    ) -> None:
        self.purge_steps = purge_steps
        self.min_train_weeks = min_train_weeks
        self.shrinkage = shrinkage

    def fit_predict(
        self,
        signals: dict[str, pd.DataFrame],
        forward_returns: pd.DataFrame,
        rebalance_dates: pd.DatetimeIndex,
    ) -> CombinerResult:
        feat_names = list(signals.keys())
        tickers = list(next(iter(signals.values())).columns)
        n_f = len(feat_names)

        # Precompute per-date realized Rank IC for each signal (vectorized cross-sectional Spearman)
        fwd_sub = forward_returns.reindex(rebalance_dates)
        ic_hist = pd.DataFrame(np.nan, index=rebalance_dates, columns=feat_names, dtype=float)
        for f in feat_names:
            sig_sub = signals[f].reindex(rebalance_dates)
            both = sig_sub.notna() & fwd_sub.notna()
            s_rank = sig_sub.where(both).rank(axis=1, method="average")
            y_rank = fwd_sub.where(both).rank(axis=1, method="average")
            corr_s = s_rank.corrwith(y_rank, axis=1)
            ic_hist[f] = corr_s.where(both.sum(axis=1) >= 10)

        alpha = pd.DataFrame(np.nan, index=rebalance_dates, columns=tickers, dtype=float)
        weights = pd.DataFrame(np.nan, index=rebalance_dates, columns=feat_names, dtype=float)
        eq_w = np.ones(n_f) / n_f

        for i, dt in enumerate(rebalance_dates):
            end_i = i - self.purge_steps
            if end_i + 1 < self.min_train_weeks:
                w = eq_w.copy()
            else:
                past_ic = ic_hist.iloc[: end_i + 1]
                mean_ic = past_ic.mean(axis=0).fillna(0.0).to_numpy()
                # Positive-part IC weighting shrunk toward equal weight to prevent flip-flopping
                pos_ic = np.maximum(mean_ic, 0.0)
                ic_w = pos_ic / pos_ic.sum() if pos_ic.sum() > 1e-8 else eq_w
                w = (1.0 - self.shrinkage) * ic_w + self.shrinkage * eq_w

            weights.loc[dt] = w
            X, idx = _extract_feature_matrix(signals, dt, tickers, feat_names)
            if len(idx) == 0:
                continue
            pred = pd.Series(X @ w, index=idx)
            alpha.loc[dt, idx] = _standardize_row(pred)

        return CombinerResult(alpha=alpha, feature_weights=weights)


def _fit_ridge_closed_form(X: np.ndarray, y: np.ndarray, reg: float) -> np.ndarray:
    """Exact closed-form L2 Ridge solution (X^T X + reg * I)^{-1} X^T y (avoids BLAS/SVD overhead)."""
    p = X.shape[1]
    xtx = X.T @ X
    xtx[np.diag_indices(p)] += reg
    xty = X.T @ y
    return np.linalg.solve(xtx, xty)


class WalkForwardRidgeCombiner(BaseAlphaCombiner):
    """Purged walk-forward cross-sectional Ridge regression with inner time-series CV."""

    name = "walk_forward_ridge"

    def __init__(
        self,
        alphas: tuple[float, ...] = (50.0, 250.0, 1000.0, 5000.0),
        purge_steps: int = 2,
        min_train_weeks: int = 52,
        refit_every: int = 4,
        max_lookback_weeks: int = 208,
    ) -> None:
        self.alphas = alphas
        self.purge_steps = purge_steps
        self.min_train_weeks = min_train_weeks
        self.refit_every = refit_every
        self.max_lookback_weeks = max_lookback_weeks

    def _select_alpha(self, X: np.ndarray, y: np.ndarray, d_idx: np.ndarray) -> float:
        unique_d = np.unique(d_idx)
        if len(unique_d) < 30:
            return self.alphas[len(self.alphas) // 2]

        # 3-fold chronological purged validation inside the training window
        split_pts = np.linspace(int(len(unique_d) * 0.45), len(unique_d), 4, dtype=int)
        best_alpha = self.alphas[len(self.alphas) // 2]
        best_score = -np.inf

        for reg in self.alphas:
            fold_ics: list[float] = []
            for f in range(3):
                val_start = unique_d[split_pts[f]]
                val_end = unique_d[min(split_pts[f + 1] - 1, len(unique_d) - 1)]
                tr_mask = d_idx <= (val_start - self.purge_steps)
                va_mask = (d_idx >= val_start) & (d_idx <= val_end)
                if tr_mask.sum() < 100 or va_mask.sum() < 30:
                    continue
                coef = _fit_ridge_closed_form(X[tr_mask], y[tr_mask], reg)
                preds = X[va_mask] @ coef
                if np.std(preds) > 1e-10:
                    corr, _ = spearmanr(preds, y[va_mask])
                    if np.isfinite(corr):
                        fold_ics.append(float(corr))
            score = float(np.mean(fold_ics)) if fold_ics else -np.inf
            if score > best_score:
                best_score = score
                best_alpha = reg
        return best_alpha

    def fit_predict(
        self,
        signals: dict[str, pd.DataFrame],
        forward_returns: pd.DataFrame,
        rebalance_dates: pd.DatetimeIndex,
    ) -> CombinerResult:
        X_list, y_list, feat_names = _precompute_weekly_panel(signals, forward_returns, rebalance_dates)
        tickers = list(next(iter(signals.values())).columns)
        n_f = len(feat_names)

        alpha = pd.DataFrame(np.nan, index=rebalance_dates, columns=tickers, dtype=float)
        coefs = pd.DataFrame(np.nan, index=rebalance_dates, columns=feat_names, dtype=float)

        cached_coef: np.ndarray | None = None
        last_fit_i = -999
        chosen_regs: list[float] = []

        for i, dt in enumerate(rebalance_dates):
            X_cur, idx = _extract_feature_matrix(signals, dt, tickers, feat_names)
            if len(idx) == 0:
                continue

            if i - self.purge_steps + 1 < self.min_train_weeks:
                # Warm-up fallback: equal-weighted prior before sufficient history exists
                w = np.ones(n_f) / n_f
            else:
                if cached_coef is None or (i - last_fit_i) >= self.refit_every:
                    X_tr, y_tr, d_tr = _slice_training_rows(
                        X_list,
                        y_list,
                        current_idx=i,
                        purge_steps=self.purge_steps,
                        max_lookback_weeks=self.max_lookback_weeks,
                    )
                    if len(y_tr) >= 200:
                        reg = self._select_alpha(X_tr, y_tr, d_tr)
                        chosen_regs.append(reg)
                        c = _fit_ridge_closed_form(X_tr, y_tr, reg).astype(float)
                        norm_c = np.linalg.norm(c, ord=1)
                        cached_coef = c / norm_c if norm_c > 1e-10 else np.ones(n_f) / n_f
                        last_fit_i = i
                w = cached_coef if cached_coef is not None else np.ones(n_f) / n_f

            coefs.loc[dt] = w
            pred = pd.Series(X_cur @ w, index=idx)
            alpha.loc[dt, idx] = _standardize_row(pred)

        diag = {"median_ridge_alpha": float(np.median(chosen_regs)) if chosen_regs else np.nan}
        return CombinerResult(alpha=alpha, feature_weights=coefs, diagnostics=diag)


class WalkForwardGBTCombiner(BaseAlphaCombiner):
    """Purged walk-forward regularized Gradient Boosted Trees for nonlinear benchmark comparison."""

    name = "walk_forward_gbt"

    def __init__(
        self,
        purge_steps: int = 2,
        min_train_weeks: int = 52,
        refit_every: int = 8,
        max_lookback_weeks: int = 208,
        random_state: int = 42,
    ) -> None:
        self.purge_steps = purge_steps
        self.min_train_weeks = min_train_weeks
        self.refit_every = refit_every
        self.max_lookback_weeks = max_lookback_weeks
        self.random_state = random_state

    def fit_predict(
        self,
        signals: dict[str, pd.DataFrame],
        forward_returns: pd.DataFrame,
        rebalance_dates: pd.DatetimeIndex,
    ) -> CombinerResult:
        X_list, y_list, feat_names = _precompute_weekly_panel(signals, forward_returns, rebalance_dates)
        tickers = list(next(iter(signals.values())).columns)

        alpha = pd.DataFrame(np.nan, index=rebalance_dates, columns=tickers, dtype=float)
        cached_model: HistGradientBoostingRegressor | None = None
        last_fit_i = -999

        for i, dt in enumerate(rebalance_dates):
            X_cur, idx = _extract_feature_matrix(signals, dt, tickers, feat_names)
            if len(idx) == 0:
                continue

            if i - self.purge_steps + 1 < self.min_train_weeks:
                pred = pd.Series(X_cur.mean(axis=1), index=idx)
            else:
                if cached_model is None or (i - last_fit_i) >= self.refit_every:
                    X_tr, y_tr, _ = _slice_training_rows(
                        X_list,
                        y_list,
                        current_idx=i,
                        purge_steps=self.purge_steps,
                        max_lookback_weeks=self.max_lookback_weeks,
                    )
                    if len(y_tr) >= 300:
                        model = HistGradientBoostingRegressor(
                            max_depth=3,
                            max_iter=45,
                            max_bins=64,
                            learning_rate=0.04,
                            min_samples_leaf=80,
                            l2_regularization=15.0,
                            early_stopping=False,
                            random_state=self.random_state,
                        )
                        model.fit(X_tr, y_tr)
                        cached_model = model
                        last_fit_i = i
                if cached_model is not None:
                    pred = pd.Series(cached_model.predict(X_cur), index=idx)
                else:
                    pred = pd.Series(X_cur.mean(axis=1), index=idx)

            alpha.loc[dt, idx] = _standardize_row(pred)

        return CombinerResult(alpha=alpha, feature_weights=None)
