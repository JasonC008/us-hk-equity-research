"""Unit tests for convex portfolio optimizer constraints, PSD risk models, and turnover monotonicity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from equity_research.optimizer.portfolio import OptimizerConfig, solve_convex_portfolio
from equity_research.risk.covariance import estimate_ledoit_wolf_cov, estimate_pca_factor_cov


def _sample_inputs(n: int = 30, seed: int = 42):
    rng = np.random.default_rng(seed)
    tickers = [f"T{i:02d}" for i in range(n)]
    sectors = ["Tech", "Financials", "Energy", "HealthCare", "Industrials"]
    sector_map = {t: sectors[i % len(sectors)] for i, t in enumerate(tickers)}

    # Factor-driven returns
    f = rng.normal(0.0, 0.01, size=(252, 3))
    loadings = rng.normal(0.8, 0.3, size=(3, n))
    rets = pd.DataFrame(f @ loadings + rng.normal(0.0, 0.015, size=(252, n)), columns=tickers)
    risk = estimate_ledoit_wolf_cov(rets, tickers)
    alpha = rng.normal(0.0, 1.0, size=n)
    w_prev = np.full(n, 1.0 / n)
    adv = np.full(n, 1e8)
    return tickers, sector_map, rets, risk, alpha, w_prev, adv


def test_risk_models_are_symmetric_psd() -> None:
    tickers, _, rets, lw, _, _, _ = _sample_inputs()
    pca = estimate_pca_factor_cov(rets, tickers, n_factors=5)

    for res in (lw, pca):
        np.testing.assert_allclose(res.cov, res.cov.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(res.cov)
        assert float(eigvals.min()) > 0.0
        assert res.vols.shape == (len(tickers),)


def test_optimizer_hard_constraints() -> None:
    tickers, sector_map, _, risk, alpha, w_prev, adv = _sample_inputs(n=30)
    cfg = OptimizerConfig(
        risk_aversion=3.0,
        turnover_penalty=0.01,
        max_weight=0.08,
        sector_active_bound=0.10,
        max_adv_participation=0.05,
        nav=10_000_000.0,
    )
    gross = 0.85
    res = solve_convex_portfolio(
        alpha_z=alpha,
        cov_ann=risk.cov,
        vols_ann=risk.vols,
        w_prev=w_prev * gross,
        tickers=tickers,
        sector_map=sector_map,
        adv_local=adv,
        config=cfg,
        gross_exposure=gross,
    )

    assert res.relaxation_level == 0
    assert float(res.weights.min()) >= -1e-7
    assert abs(float(res.weights.sum()) - gross) < 1e-5
    assert float(res.weights.max()) <= cfg.max_weight + 1e-5

    # Verify sector active bounds (each of 5 sectors has ref = 6/30 = 0.20 * gross)
    for sec in set(sector_map.values()):
        idxs = [i for i, t in enumerate(tickers) if sector_map[t] == sec]
        sec_w = float(res.weights[idxs].sum())
        ref_w = gross * (len(idxs) / len(tickers))
        assert abs(sec_w - ref_w) <= cfg.sector_active_bound + 1e-4


def test_turnover_penalty_monotonicity() -> None:
    """Increasing L1 turnover penalty must monotonically reduce (or hold constant) planned turnover."""
    tickers, sector_map, _, risk, alpha, w_prev, adv = _sample_inputs(n=30, seed=99)
    turnovers: list[float] = []
    for lam in (0.0, 0.01, 0.05, 0.20):
        cfg = OptimizerConfig(turnover_penalty=lam, max_weight=0.10, sector_active_bound=0.15)
        res = solve_convex_portfolio(
            alpha_z=alpha,
            cov_ann=risk.cov,
            vols_ann=risk.vols,
            w_prev=w_prev,
            tickers=tickers,
            sector_map=sector_map,
            adv_local=adv,
            config=cfg,
            gross_exposure=1.0,
        )
        turnovers.append(res.planned_turnover)

    assert turnovers[0] >= turnovers[1] - 1e-5
    assert turnovers[1] >= turnovers[2] - 1e-5
    assert turnovers[2] >= turnovers[3] - 1e-5
    assert turnovers[0] > turnovers[-1] + 0.05
