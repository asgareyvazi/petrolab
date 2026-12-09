"""Depth-profile PPFG workflow, calibration and casing-seat screening."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize_scalar

from petrolab.core.geomech.ppfg import (
    drilling_window,
    eaton_fracture_gradient,
    eaton_pore_pressure_gradient,
    overburden_gradient,
)


@dataclass(frozen=True)
class PPFGProfile:
    depth_ft: np.ndarray
    overburden_ppg: np.ndarray
    pore_pressure_ppg: np.ndarray
    fracture_gradient_ppg: np.ndarray
    min_mw_ppg: np.ndarray
    max_mw_ppg: np.ndarray
    window_open: np.ndarray


def normal_compaction_trend(depth_ft, intercept_us_ft: float, slope_us_ft_per_ft: float) -> np.ndarray:
    """Linear sonic NCT. Negative slope is usual for normally compacting shale."""
    depth = np.asarray(depth_ft, dtype=float)
    if depth.ndim != 1 or depth.size < 2 or np.any(np.diff(depth) <= 0):
        raise ValueError("depth_ft must be a strictly increasing one-dimensional array")
    trend = intercept_us_ft + slope_us_ft_per_ft * depth
    if np.any(trend <= 0):
        raise ValueError("normal compaction trend must remain positive")
    return trend


def build_ppfg_profile(
    depth_ft,
    bulk_density_ppg,
    observed_sonic_us_ft,
    normal_sonic_us_ft,
    *,
    hydrostatic_ppg: float = 8.6,
    eaton_exponent: float = 3.0,
    poisson_ratio: float = 0.25,
    kick_margin_ppg: float = 0.2,
    loss_margin_ppg: float = 0.2,
) -> PPFGProfile:
    """Calculate deterministic PP/FG and safe mud-window arrays along TVD."""
    depth = np.asarray(depth_ft, dtype=float)
    density = np.asarray(bulk_density_ppg, dtype=float)
    sonic = np.asarray(observed_sonic_us_ft, dtype=float)
    normal = np.asarray(normal_sonic_us_ft, dtype=float)
    if not (depth.ndim == density.ndim == sonic.ndim == normal.ndim == 1):
        raise ValueError("all profile inputs must be one-dimensional")
    if len({depth.size, density.size, sonic.size, normal.size}) != 1 or depth.size < 2:
        raise ValueError("all profile inputs must have the same length of at least two")
    if np.any(~np.isfinite(np.column_stack((depth, density, sonic, normal)))):
        raise ValueError("profile inputs must be finite")
    if np.any(np.diff(depth) <= 0) or depth[0] < 0:
        raise ValueError("depth_ft must be strictly increasing and non-negative")
    if np.any(density <= 0) or np.any(sonic <= 0) or np.any(normal <= 0):
        raise ValueError("density and sonic values must be positive")

    obg = np.asarray(overburden_gradient(depth.tolist(), density.tolist()))
    pp = np.asarray([
        eaton_pore_pressure_gradient(o, hydrostatic_ppg, d, n, eaton_exponent)
        for o, d, n in zip(obg, sonic, normal)
    ])
    pp = np.clip(pp, hydrostatic_ppg, obg)
    fg = np.asarray([eaton_fracture_gradient(o, p, poisson_ratio) for o, p in zip(obg, pp)])
    windows = [drilling_window(p, f, kick_margin_ppg, loss_margin_ppg) for p, f in zip(pp, fg)]
    return PPFGProfile(
        depth, obg, pp, fg,
        np.asarray([w["min_mw_ppg"] for w in windows]),
        np.asarray([w["max_mw_ppg"] for w in windows]),
        np.asarray([w["is_open"] for w in windows], dtype=bool),
    )


def calibrate_eaton_exponent(depth_ft, overburden_ppg, hydrostatic_ppg, observed_sonic, normal_sonic, pressure_points) -> float:
    """Fit Eaton exponent to iterable of (depth_ft, measured_pressure_ppg)."""
    depth = np.asarray(depth_ft, dtype=float)
    obg = np.asarray(overburden_ppg, dtype=float)
    obs = np.asarray(observed_sonic, dtype=float)
    nct = np.asarray(normal_sonic, dtype=float)
    points = list(pressure_points)
    if not points:
        raise ValueError("at least one pressure calibration point is required")

    def objective(exponent: float) -> float:
        error = 0.0
        for point_depth, measured in points:
            index = int(np.argmin(np.abs(depth - point_depth)))
            predicted = eaton_pore_pressure_gradient(obg[index], hydrostatic_ppg, obs[index], nct[index], exponent)
            error += (predicted - measured) ** 2
        return error

    result = minimize_scalar(objective, bounds=(0.1, 10.0), method="bounded")
    if not result.success:
        raise RuntimeError("Eaton exponent calibration failed")
    return float(result.x)


def calibrate_poisson_ratio_from_lot(overburden_ppg: float, pore_pressure_ppg: float, lot_ppg: float) -> float:
    """Infer Poisson ratio from one LOT/FIT equivalent gradient."""
    denominator = overburden_ppg - pore_pressure_ppg
    if denominator <= 0 or not pore_pressure_ppg < lot_ppg < overburden_ppg:
        raise ValueError("LOT must lie between pore pressure and overburden gradients")
    k = (lot_ppg - pore_pressure_ppg) / denominator
    return k / (1.0 + k)


def recommend_casing_seats(profile: PPFGProfile, *, minimum_window_ppg: float = 0.5, min_spacing_ft: float = 500.0) -> list[float]:
    """Screen bottom-up casing seats where the usable window closes below threshold."""
    usable = profile.max_mw_ppg - profile.min_mw_ppg
    bad = np.where((usable < minimum_window_ppg) | ~profile.window_open)[0]
    if bad.size == 0:
        return []
    seats: list[float] = []
    for index in bad[::-1]:
        depth = float(profile.depth_ft[max(0, index - 1)])
        if not seats or seats[-1] - depth >= min_spacing_ft:
            seats.append(depth)
    return sorted(seats)
