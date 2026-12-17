"""Constrained convex Mean-Variance portfolio optimizer with L1 turnover/cost penalties.

Formulates the weekly rebalance problem in annualized return units via Grinold-Kahn scaling:
    max_w  mu^T w - (gamma / 2) w^T Sigma w - lambda_tc ||w - w_prev||_1
subject to:
    w >= 0                          (long-only)
    sum(w) == gross_exposure        (equity budget; 1 - gross_exposure in cash)
    w_i <= max_weight               (single-name concentration cap)
    |S^T (w - gross * w_ref)| <= d  (sector active-weight bounds)
    |w_i - w_prev_i| <= adv_cap_i   (liquidity / ADV participation limit)
"""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np


@dataclass(frozen=True)
class OptimizerConfig:
    """Convex MVO hyperparameters."""

    ic_prior: float = 0.05              # Grinold-Kahn IC scale: mu_i = ic_prior * sigma_i * z_i
    risk_aversion: float = 3.0          # Quadratic variance aversion gamma
    turnover_penalty: float = 0.015     # Annualized L1 penalty lambda_tc on |w - w_prev|
    max_weight: float = 0.08            # Single-stock weight cap
    sector_active_bound: float = 0.12   # Max +/- sector weight deviation vs equal-sector/universe ref
    max_adv_participation: float = 0.05 # Max trade size as fraction of 21d ADV
    nav: float = 10_000_000.0           # Capital base for ADV cap conversion


@dataclass
class OptimizationResult:
    """Solved portfolio weights and solver metadata."""

    weights: np.ndarray
    tickers: list[str]
    status: str
    relaxation_level: int               # 0=all hard constraints, 1=relaxed ADV, 2=relaxed sector
    expected_alpha_ann: float
    ex_ante_vol_ann: float
    planned_turnover: float


def _solve_problem(
    mu: np.ndarray,
    cov_ann: np.ndarray,
    w_prev: np.ndarray,
    gross_exposure: float,
    max_weight: float,
    turnover_penalty: float,
    risk_aversion: float,
    sector_indices: dict[str, list[int]] | None = None,
    sector_ref: dict[str, float] | None = None,
    sector_bound: float | None = None,
    adv_delta_cap: np.ndarray | None = None,
) -> tuple[np.ndarray | None, str]:
    """Build and solve one cvxpy convex program with CLARABEL -> OSQP -> SCS fallback."""
    n = len(mu)
    w = cp.Variable(n, nonneg=True)

    # Cholesky factorization: w^T Sigma w == ||L^T w||_2^2 (avoids slow cvxpy eigendecomposition)
    try:
        L = np.linalg.cholesky(cov_ann)
        risk_expr = cp.sum_squares(L.T @ w)
    except np.linalg.LinAlgError:
        risk_expr = cp.quad_form(w, cp.psd_wrap(cov_ann))

    tc_expr = cp.norm1(w - w_prev)
    obj = cp.Maximize(mu @ w - 0.5 * risk_aversion * risk_expr - turnover_penalty * tc_expr)

    eff_max_w = max(max_weight, gross_exposure / max(n, 1) + 0.01)
    constraints = [
        cp.sum(w) == gross_exposure,
        w <= eff_max_w,
    ]

    if sector_indices and sector_ref and sector_bound is not None:
        for sec, idxs in sector_indices.items():
            if not idxs:
                continue
            ref_w = gross_exposure * sector_ref.get(sec, len(idxs) / n)
            sec_sum = cp.sum(w[idxs])
            upper = min(gross_exposure, ref_w + sector_bound, len(idxs) * eff_max_w)
            lower = max(0.0, ref_w - sector_bound)
            constraints.append(sec_sum <= upper + 1e-6)
            constraints.append(sec_sum >= lower - 1e-6)

    if adv_delta_cap is not None:
        constraints.append(cp.abs(w - w_prev) <= adv_delta_cap + 1e-6)

    prob = cp.Problem(obj, constraints)
    for solver in (cp.CLARABEL, cp.OSQP, cp.SCS):
        try:
            prob.solve(solver=solver, warm_start=False)
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and w.value is not None:
                sol = np.clip(np.asarray(w.value, dtype=float), 0.0, None)
                s = float(sol.sum())
                if s > 1e-8:
                    sol = sol * (gross_exposure / s)
                return sol, str(prob.status)
        except Exception:
            continue

    return None, str(prob.status)


def solve_convex_portfolio(
    alpha_z: np.ndarray,
    cov_ann: np.ndarray,
    vols_ann: np.ndarray,
    w_prev: np.ndarray,
    tickers: list[str],
    sector_map: dict[str, str],
    adv_local: np.ndarray | None,
    config: OptimizerConfig,
    gross_exposure: float = 1.0,
) -> OptimizationResult:
    """Solve constrained long-only MVO with graceful constraint fallback if transiently infeasible."""
    n = len(tickers)
    if n == 0 or gross_exposure <= 1e-6:
        return OptimizationResult(
            weights=np.zeros(n),
            tickers=tickers,
            status="empty",
            relaxation_level=0,
            expected_alpha_ann=0.0,
            ex_ante_vol_ann=0.0,
            planned_turnover=float(np.sum(np.abs(w_prev))),
        )

    # Grinold-Kahn alpha scaling: mu_i = IC_prior * sigma_i * z_i (annualized return units)
    mu = config.ic_prior * vols_ann * alpha_z

    # Sector groups & universe-proportional reference weights
    sector_indices: dict[str, list[int]] = {}
    for idx, tkr in enumerate(tickers):
        sec = sector_map.get(tkr, "Other")
        sector_indices.setdefault(sec, []).append(idx)
    sector_ref = {sec: len(idxs) / n for sec, idxs in sector_indices.items()}

    # Convert ADV liquidity limit into max per-stock weight change
    adv_delta_cap: np.ndarray | None = None
    if adv_local is not None and config.nav > 0:
        cap = (config.max_adv_participation * np.maximum(adv_local, 0.0)) / config.nav
        # Only enforce ADV cap if it allows reaching target gross_exposure from w_prev
        if float(np.sum(cap)) >= abs(gross_exposure - float(np.sum(w_prev))) + 0.05:
            adv_delta_cap = np.maximum(cap, 0.002)

    # Attempt 0: All constraints (box + sector + ADV)
    sol, status = _solve_problem(
        mu=mu,
        cov_ann=cov_ann,
        w_prev=w_prev,
        gross_exposure=gross_exposure,
        max_weight=config.max_weight,
        turnover_penalty=config.turnover_penalty,
        risk_aversion=config.risk_aversion,
        sector_indices=sector_indices,
        sector_ref=sector_ref,
        sector_bound=config.sector_active_bound,
        adv_delta_cap=adv_delta_cap,
    )
    relax = 0

    # Attempt 1: Relax ADV participation cap (e.g. cold-start initial entry)
    if sol is None:
        sol, status = _solve_problem(
            mu=mu,
            cov_ann=cov_ann,
            w_prev=w_prev,
            gross_exposure=gross_exposure,
            max_weight=config.max_weight,
            turnover_penalty=config.turnover_penalty,
            risk_aversion=config.risk_aversion,
            sector_indices=sector_indices,
            sector_ref=sector_ref,
            sector_bound=config.sector_active_bound,
            adv_delta_cap=None,
        )
        relax = 1

    # Attempt 2: Relax sector bounds, retain box & budget constraints
    if sol is None:
        sol, status = _solve_problem(
            mu=mu,
            cov_ann=cov_ann,
            w_prev=w_prev,
            gross_exposure=gross_exposure,
            max_weight=config.max_weight,
            turnover_penalty=config.turnover_penalty,
            risk_aversion=config.risk_aversion,
            sector_indices=None,
            sector_ref=None,
            sector_bound=None,
            adv_delta_cap=None,
        )
        relax = 2

    # Final safe fallback: equal-weight top quintile
    if sol is None:
        k = max(1, n // 5)
        top_idx = np.argsort(alpha_z)[-k:]
        sol = np.zeros(n)
        sol[top_idx] = gross_exposure / k
        status = "fallback_top_quintile"
        relax = 3

    exp_alpha = float(np.dot(mu, sol))
    ex_vol = float(np.sqrt(max(float(sol @ cov_ann @ sol), 0.0)))
    turnover = float(np.sum(np.abs(sol - w_prev)))

    return OptimizationResult(
        weights=sol,
        tickers=tickers,
        status=status,
        relaxation_level=relax,
        expected_alpha_ann=exp_alpha,
        ex_ante_vol_ann=ex_vol,
        planned_turnover=turnover,
    )
