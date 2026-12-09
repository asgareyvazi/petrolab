"""Depth-profile PPFG workflow, calibration and casing-seat screening.

Units: TVD in ft, gradients in ppg, sonic slowness in us/ft.
Overburden is integrated from the surface (depth 0). Above the first log
sample an average density is assumed (`surface_density_ppg`, defaulting to the
first log value). For offshore wells set `water_depth_ft` and `seawater_ppg`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from petrolab.core.geomech.ppfg import (
    PSI_PER_FT_PER_PPG,
    drilling_window,
    eaton_fracture_gradient,
    eaton_pore_pressure_gradient,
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


def overburden_gradient_from_surface(
    depth_ft,
    bulk_density_ppg,
    *,
    surface_density_ppg: float | None = None,
    water_depth_ft: float = 0.0,
    seawater_ppg: float = 8.55,
) -> np.ndarray:
    """Overburden equivalent gradient (ppg) integrated from surface.

    Water column (0..water_depth) uses seawater density; water_depth..first
    sample uses `surface_density_ppg`; below that the log is integrated with
    the trapezoidal rule.
    """
    depth = np.asarray(depth_ft, dtype=float)
    rho = np.asarray(bulk_density_ppg, dtype=float)
    if depth.size != rho.size or depth.size == 0:
        raise ValueError("depth and density must have the same non-zero length")
    if depth[0] <= 0:
        raise ValueError("first depth must be greater than zero")
    if water_depth_ft < 0 or water_depth_ft > depth[0]:
        raise ValueError("water_depth_ft must be between 0 and the first log depth")
    top_rho = float(rho[0] if surface_density_ppg is None else surface_density_ppg)
    if top_rho <= 0 or seawater_ppg <= 0 or np.any(rho <= 0):
        raise ValueError("densities must be positive")
    stress = np.empty_like(depth)
    stress[0] = PSI_PER_FT_PER_PPG * (
        seawater_ppg * water_depth_ft + top_rho * (depth[0] - water_depth_ft)
    )
    for i in range(1, depth.size):
        stress[i] = stress[i - 1] + PSI_PER_FT_PER_PPG * 0.5 * (rho[i] + rho[i - 1]) * (depth[i] - depth[i - 1])
    return stress / (PSI_PER_FT_PER_PPG * depth)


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
    surface_density_ppg: float | None = None,
    water_depth_ft: float = 0.0,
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
    if np.any(np.diff(depth) <= 0) or depth[0] <= 0:
        raise ValueError("depth_ft must be strictly increasing and positive")
    if np.any(density <= 0) or np.any(sonic <= 0) or np.any(normal <= 0):
        raise ValueError("density and sonic values must be positive")

    obg = overburden_gradient_from_surface(
        depth, density, surface_density_ppg=surface_density_ppg, water_depth_ft=water_depth_ft
    )
    if np.any(obg <= hydrostatic_ppg):
        raise ValueError("overburden gradient must exceed hydrostatic gradient at every depth")
    pp = np.asarray([
        eaton_pore_pressure_gradient(o, hydrostatic_ppg, d, n, eaton_exponent)
        for o, d, n in zip(obg, sonic, normal)
    ])
    # Faster-than-trend sonic would imply sub-hydrostatic PP; Eaton is not valid there.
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
    """Fit Eaton exponent to iterable of (depth_ft, measured_pressure_ppg), e.g. MDT/RFT points."""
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
    """Infer the Eaton-equivalent Poisson ratio from one LOT/FIT equivalent gradient."""
    denominator = overburden_ppg - pore_pressure_ppg
    if denominator <= 0 or not pore_pressure_ppg < lot_ppg < overburden_ppg:
        raise ValueError("LOT must lie between pore pressure and overburden gradients")
    k = (lot_ppg - pore_pressure_ppg) / denominator
    return k / (1.0 + k)


def recommend_casing_seats(profile: PPFGProfile, *, minimum_window_ppg: float = 0.5, min_spacing_ft: float = 500.0) -> list[float]:
    """Screening only: shallowest depths just above where the usable window falls below threshold."""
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
