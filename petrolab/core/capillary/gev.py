"""GEV fitting helpers for pore-throat or capillary-pressure populations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class GEVFit:
    """Fitted generalized extreme-value distribution."""

    shape: float
    loc: float
    scale: float
    sample_count: int
    ks_statistic: float


def fit_gev(data: list[float] | np.ndarray) -> GEVFit:
    """Fit a single GEV distribution by maximum likelihood."""
    values = np.asarray(data, dtype=float)
    if values.ndim != 1:
        raise ValueError("data must be one-dimensional")
    values = values[np.isfinite(values)]
    if values.size < 5:
        raise ValueError("at least five finite values are required")
    if np.allclose(values, values[0]):
        raise ValueError("data must have non-zero spread")
    shape, loc, scale = stats.genextreme.fit(values)
    if scale <= 0:
        raise ValueError("GEV fit returned non-positive scale")
    ks = stats.kstest(values, "genextreme", args=(shape, loc, scale)).statistic
    return GEVFit(float(shape), float(loc), float(scale), int(values.size), float(ks))


def gev_cdf(x: list[float] | np.ndarray | float, fit: GEVFit) -> np.ndarray:
    """Evaluate fitted GEV CDF."""
    return stats.genextreme.cdf(x, fit.shape, loc=fit.loc, scale=fit.scale)


def gev_pdf(x: list[float] | np.ndarray | float, fit: GEVFit) -> np.ndarray:
    """Evaluate fitted GEV PDF."""
    return stats.genextreme.pdf(x, fit.shape, loc=fit.loc, scale=fit.scale)


def gev_quantile(probability: list[float] | np.ndarray | float, fit: GEVFit) -> np.ndarray:
    """Evaluate fitted GEV quantiles."""
    return stats.genextreme.ppf(probability, fit.shape, loc=fit.loc, scale=fit.scale)
