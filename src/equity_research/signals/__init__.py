"""Cross-sectional alpha signals, preprocessing, and purged walk-forward combiners."""

from equity_research.signals.combiner import (
    BaseAlphaCombiner,
    EqualWeightCombiner,
    ICWeightedCombiner,
    WalkForwardGBTCombiner,
    WalkForwardRidgeCombiner,
)
from equity_research.signals.library import build_signal_panel
from equity_research.signals.preprocess import (
    gaussian_rank_normalize,
    mad_winsorize,
    sector_neutralize,
    standardize_signal,
)

__all__ = [
    "BaseAlphaCombiner",
    "EqualWeightCombiner",
    "ICWeightedCombiner",
    "WalkForwardGBTCombiner",
    "WalkForwardRidgeCombiner",
    "build_signal_panel",
    "gaussian_rank_normalize",
    "mad_winsorize",
    "sector_neutralize",
    "standardize_signal",
]
