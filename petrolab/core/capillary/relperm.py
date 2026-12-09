"""MICP-derived relative-permeability estimators.

The functions here implement practical Purcell/Burdine-style screening curves
from a capillary-pressure table. They are intended for sensitivity work and must
be calibrated to SCAL data before field decisions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from petrolab.core.validation import require_finite


@dataclass(frozen=True)
class RelativePermeabilityCurve:
    """Water and hydrocarbon relative permeability at supplied Sw samples."""

    sw: np.ndarray
    krw: np.ndarray
    kro: np.ndarray
    method: str


def effective_saturation(sw: np.ndarray, swc: float = 0.0, sor: float = 0.0) -> np.ndarray:
    """Return normalized wetting-phase saturation clipped to [0, 1]."""
    require_finite(swc, "swc")
    require_finite(sor, "sor")
    if swc < 0 or sor < 0 or swc + sor >= 1:
        raise ValueError("swc and sor must be non-negative and sum to less than 1")
    sw_array = np.asarray(sw, dtype=float)
    return np.clip((sw_array - swc) / (1.0 - swc - sor), 0.0, 1.0)


def _prepare_pc_curve(
    sw: list[float] | np.ndarray,
    pc_psi: list[float] | np.ndarray,
    swc: float,
    sor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sw_array = np.asarray(sw, dtype=float)
    pc_array = np.asarray(pc_psi, dtype=float)
    if sw_array.ndim != 1 or pc_array.ndim != 1:
        raise ValueError("sw and pc_psi must be one-dimensional")
    if sw_array.size != pc_array.size:
        raise ValueError("sw and pc_psi must have the same length")
    if sw_array.size < 3:
        raise ValueError("at least three Sw/Pc points are required")
    if np.any(~np.isfinite(sw_array)) or np.any(~np.isfinite(pc_array)):
        raise ValueError("sw and pc_psi must be finite")
    if np.any(pc_array <= 0):
        raise ValueError("pc_psi values must be positive")
    se = effective_saturation(sw_array, swc, sor)
    order = np.argsort(se)
    se_sorted = se[order]
    pc_sorted = pc_array[order]
    sw_sorted = sw_array[order]
    if np.any(np.diff(se_sorted) < 0):  # defensive after sorting
        raise ValueError("effective saturation could not be sorted")
    if np.unique(se_sorted).size < 3:
        raise ValueError("at least three distinct effective-saturation points are required")
    return sw_sorted, se_sorted, pc_sorted


def _cumulative_trapezoid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    areas = 0.5 * (y[1:] + y[:-1]) * np.diff(x)
    return np.concatenate(([0.0], np.cumsum(areas)))


def purcell_relative_permeability(
    sw: list[float] | np.ndarray,
    pc_psi: list[float] | np.ndarray,
    swc: float = 0.0,
    sor: float = 0.0,
) -> RelativePermeabilityCurve:
    """Purcell wetting/non-wetting relative-permeability screening curves."""
    sw_sorted, se, pc_sorted = _prepare_pc_curve(sw, pc_psi, swc, sor)
    integrand = 1.0 / (pc_sorted**2)
    cumulative = _cumulative_trapezoid(integrand, se)
    total = cumulative[-1]
    if total <= 0:
        raise ValueError("capillary-pressure integral is zero")
    krw = np.clip(cumulative / total, 0.0, 1.0)
    kro = np.clip((total - cumulative) / total, 0.0, 1.0)
    krw[se <= 0.0] = 0.0
    krw[se >= 1.0] = 1.0
    kro[se <= 0.0] = 1.0
    kro[se >= 1.0] = 0.0
    return RelativePermeabilityCurve(sw_sorted, krw, kro, "Purcell")


def burdine_relative_permeability(
    sw: list[float] | np.ndarray,
    pc_psi: list[float] | np.ndarray,
    swc: float = 0.0,
    sor: float = 0.0,
) -> RelativePermeabilityCurve:
    """Burdine-corrected Purcell curves using tortuosity factors."""
    base = purcell_relative_permeability(sw, pc_psi, swc, sor)
    se = effective_saturation(base.sw, swc, sor)
    krw = np.clip((se**2) * base.krw, 0.0, 1.0)
    kro = np.clip(((1.0 - se) ** 2) * base.kro, 0.0, 1.0)
    krw[se >= 1.0] = 1.0
    kro[se <= 0.0] = 1.0
    return RelativePermeabilityCurve(base.sw, krw, kro, "Burdine")


def brooks_corey_relative_permeability(
    sw: list[float] | np.ndarray,
    swc: float = 0.2,
    sor: float = 0.2,
    lambda_index: float = 2.0,
) -> RelativePermeabilityCurve:
    """Analytical Brooks-Corey oil/water rel-perm curves for comparison."""
    require_finite(lambda_index, "lambda_index")
    if lambda_index <= 0:
        raise ValueError("lambda_index must be positive")
    sw_array = np.asarray(sw, dtype=float)
    se = effective_saturation(sw_array, swc, sor)
    krw = se ** ((2.0 + 3.0 * lambda_index) / lambda_index)
    kro = (1.0 - se) ** 2 * (1.0 - se ** ((2.0 + lambda_index) / lambda_index))
    return RelativePermeabilityCurve(sw_array, np.clip(krw, 0.0, 1.0), np.clip(kro, 0.0, 1.0), "Brooks-Corey")
