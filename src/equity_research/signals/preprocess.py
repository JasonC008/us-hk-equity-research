"""Strictly causal cross-sectional signal preprocessing utilities.

All transformations operate purely cross-sectionally (row-by-row on date t) so zero
information ever leaks across time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def mad_winsorize(df: pd.DataFrame, n_mad: float = 3.5) -> pd.DataFrame:
    """Cross-sectional Median Absolute Deviation (MAD) Winsorization."""
    med = df.median(axis=1)
    mad = df.sub(med, axis=0).abs().median(axis=1)
    scale = (1.4826 * mad).replace(0.0, np.nan)
    lower = med - n_mad * scale
    upper = med + n_mad * scale
    clipped = df.clip(lower=lower, upper=upper, axis=0)
    # Where MAD == 0 (mostly constant cross-section), fall back to unclipped values
    return clipped.where(scale.notna(), df)


def sector_neutralize(
    df: pd.DataFrame,
    sector_map: dict[str, str],
    min_group_size: int = 3,
) -> pd.DataFrame:
    """Demean cross-sectional signal within each sector on each date t."""
    out = pd.DataFrame(np.nan, index=df.index, columns=df.columns, dtype=float)
    global_mean = df.mean(axis=1)

    sectors = pd.Series({c: sector_map.get(c, "Other") for c in df.columns})
    for _, cols in sectors.groupby(sectors).groups.items():
        sub = df[list(cols)]
        cnt = sub.notna().sum(axis=1)
        sec_mean = sub.mean(axis=1)
        ref_mean = sec_mean.where(cnt >= min_group_size, global_mean)
        out[list(cols)] = sub.sub(ref_mean, axis=0)

    return out


def gaussian_rank_normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional Gaussian rank normalization Phi^{-1}(rank / (N + 1))."""
    ranks = df.rank(axis=1, method="average", na_option="keep")
    counts = df.notna().sum(axis=1)
    u = ranks.div(counts + 1.0, axis=0).clip(lower=1e-4, upper=1.0 - 1e-4)
    arr = np.where(u.notna().to_numpy(), norm.ppf(np.nan_to_num(u.to_numpy(), nan=0.5)), np.nan)
    return pd.DataFrame(arr, index=df.index, columns=df.columns)


def zscore_normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional mean-0, std-1 z-score."""
    mu = df.mean(axis=1)
    sd = df.std(axis=1, ddof=1).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0)


def standardize_signal(
    raw: pd.DataFrame,
    investable: pd.DataFrame,
    sector_map: dict[str, str],
    neutralize_sector: bool = True,
    use_gaussian_rank: bool = True,
) -> pd.DataFrame:
    """Apply investability mask -> MAD Winsorize -> sector neutralize -> rank/z-score."""
    masked = raw.where(investable)
    wins = mad_winsorize(masked, n_mad=3.5)
    neut = sector_neutralize(wins, sector_map) if neutralize_sector else wins
    return gaussian_rank_normalize(neut) if use_gaussian_rank else zscore_normalize(neut)
