"""Statistical risk models (Ledoit-Wolf shrinkage & PCA factor model) and causal risk overlays."""

from equity_research.risk.covariance import (
    RiskModelResult,
    estimate_covariance,
    estimate_ledoit_wolf_cov,
    estimate_pca_factor_cov,
)
from equity_research.risk.overlays import (
    compute_hk_causal_regime_scalar,
    compute_us_vol_beta_overlay,
)

__all__ = [
    "RiskModelResult",
    "compute_hk_causal_regime_scalar",
    "compute_us_vol_beta_overlay",
    "estimate_covariance",
    "estimate_ledoit_wolf_cov",
    "estimate_pca_factor_cov",
]
