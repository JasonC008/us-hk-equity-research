"""Pre-portfolio signal diagnostics, multiple-testing statistics, and factor attribution."""

from equity_research.validation.attribution import (
    build_style_factor_returns,
    compute_performance_summary,
    run_factor_attribution,
)
from equity_research.validation.diagnostics import (
    compute_deflated_sharpe_ratio,
    compute_ic_decay,
    compute_signal_diagnostics,
    newey_west_tstat,
)

__all__ = [
    "build_style_factor_returns",
    "compute_deflated_sharpe_ratio",
    "compute_ic_decay",
    "compute_performance_summary",
    "compute_signal_diagnostics",
    "newey_west_tstat",
    "run_factor_attribution",
]
