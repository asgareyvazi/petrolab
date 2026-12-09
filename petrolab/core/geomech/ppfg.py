"""Pore-pressure and fracture-gradient calculations.

Depths are in ft, pressures in psi, gradients/equivalent mud weights in ppg,
velocities in ft/s, sonic slowness in us/ft.
"""

from __future__ import annotations

import numpy as np

from petrolab.core.validation import require_finite, require_positive

PSI_PER_FT_PER_PPG = 0.052


def pressure_from_gradient(depth_ft: float, gradient_ppg: float) -> float:
    """Convert a ppg gradient to pressure in psi at TVD."""
    if depth_ft < 0:
        raise ValueError("depth_ft must be non-negative")
    require_finite(gradient_ppg, "gradient_ppg")
    return PSI_PER_FT_PER_PPG * gradient_ppg * depth_ft


def gradient_from_pressure(pressure_psi: float, depth_ft: float) -> float:
    """Convert pressure in psi to equivalent mud weight in ppg."""
    require_finite(pressure_psi, "pressure_psi")
    require_positive(depth_ft, "depth_ft")
    return pressure_psi / (PSI_PER_FT_PER_PPG * depth_ft)


def overburden_pressure(depths_ft: list[float], bulk_density_ppg: list[float]) -> list[float]:
    """Integrate bulk-density log into overburden pressure in psi (trapezoidal rule)."""
    if len(depths_ft) != len(bulk_density_ppg):
        raise ValueError("depths_ft and bulk_density_ppg must have the same length")
    if not depths_ft:
        return []
    depths = np.asarray(depths_ft, dtype=float)
    density = np.asarray(bulk_density_ppg, dtype=float)
    if np.any(np.diff(depths) < 0):
        raise ValueError("depths_ft must be monotonically increasing")
    if np.any(density <= 0):
        raise ValueError("bulk_density_ppg values must be positive")
    pressure = np.zeros_like(depths)
    for index in range(1, len(depths)):
        delta_depth = depths[index] - depths[index - 1]
        pressure[index] = pressure[index - 1] + PSI_PER_FT_PER_PPG * 0.5 * (
            density[index] + density[index - 1]
        ) * delta_depth
    return pressure.tolist()


def overburden_gradient(depths_ft: list[float], bulk_density_ppg: list[float]) -> list[float]:
    """Integrate bulk density and return overburden equivalent gradient in ppg."""
    pressure = overburden_pressure(depths_ft, bulk_density_ppg)
    gradients: list[float] = []
    for depth, stress in zip(depths_ft, pressure):
        gradients.append(gradient_from_pressure(stress, depth) if depth > 0 else bulk_density_ppg[0])
    return gradients


def eaton_pore_pressure_gradient(
    overburden_ppg: float,
    hydrostatic_ppg: float,
    observed_sonic_us_ft: float,
    normal_sonic_us_ft: float,
    exponent: float = 3.0,
) -> float:
    """Eaton sonic pore-pressure estimate as equivalent gradient in ppg."""
    require_finite(overburden_ppg, "overburden_ppg")
    require_finite(hydrostatic_ppg, "hydrostatic_ppg")
    require_positive(observed_sonic_us_ft, "observed_sonic_us_ft")
    require_positive(normal_sonic_us_ft, "normal_sonic_us_ft")
    require_positive(exponent, "exponent")
    return overburden_ppg - (overburden_ppg - hydrostatic_ppg) * (
        normal_sonic_us_ft / observed_sonic_us_ft
    ) ** exponent


def eaton_resistivity_pore_pressure_gradient(
    overburden_ppg: float,
    hydrostatic_ppg: float,
    observed_resistivity_ohm_m: float,
    normal_resistivity_ohm_m: float,
    exponent: float = 1.2,
) -> float:
    """Eaton resistivity pore-pressure estimate as equivalent gradient in ppg."""
    require_finite(overburden_ppg, "overburden_ppg")
    require_finite(hydrostatic_ppg, "hydrostatic_ppg")
    require_positive(observed_resistivity_ohm_m, "observed_resistivity_ohm_m")
    require_positive(normal_resistivity_ohm_m, "normal_resistivity_ohm_m")
    require_positive(exponent, "exponent")
    return overburden_ppg - (overburden_ppg - hydrostatic_ppg) * (
        observed_resistivity_ohm_m / normal_resistivity_ohm_m
    ) ** exponent


def bowers_effective_stress_psi(
    observed_velocity_ft_s: float,
    normal_velocity_ft_s: float = 5000.0,
    a_factor: float = 10.0,
    b_exponent: float = 0.8,
) -> float:
    """Bowers loading curve inverted for vertical effective stress in psi.

    V = V0 + A * sigma_e**B  ->  sigma_e = ((V - V0) / A) ** (1 / B)
    A and B are basin-specific and must be calibrated; defaults are placeholders.
    """
    require_positive(observed_velocity_ft_s, "observed_velocity_ft_s")
    require_positive(normal_velocity_ft_s, "normal_velocity_ft_s")
    require_positive(a_factor, "a_factor")
    require_positive(b_exponent, "b_exponent")
    velocity_delta = observed_velocity_ft_s - normal_velocity_ft_s
    if velocity_delta < 0:
        raise ValueError(
            "observed_velocity_ft_s must be >= normal_velocity_ft_s for the loading curve"
        )
    return (velocity_delta / a_factor) ** (1.0 / b_exponent)


def bowers_loading_pore_pressure_gradient(
    overburden_ppg: float,
    depth_ft: float,
    observed_velocity_ft_s: float,
    normal_velocity_ft_s: float = 5000.0,
    a_factor: float = 10.0,
    b_exponent: float = 0.8,
) -> float:
    """Bowers loading-curve pore pressure as equivalent gradient in ppg.

    Effective stress is computed in psi, converted to ppg at the given TVD,
    then subtracted from the overburden gradient.
    """
    require_finite(overburden_ppg, "overburden_ppg")
    require_positive(depth_ft, "depth_ft")
    sigma_e_psi = bowers_effective_stress_psi(
        observed_velocity_ft_s, normal_velocity_ft_s, a_factor, b_exponent
    )
    return overburden_ppg - gradient_from_pressure(sigma_e_psi, depth_ft)


def eaton_fracture_gradient(
    overburden_ppg: float,
    pore_pressure_ppg: float,
    poisson_ratio: float = 0.25,
) -> float:
    """Eaton/K-based fracture-gradient estimate in ppg."""
    require_finite(overburden_ppg, "overburden_ppg")
    require_finite(pore_pressure_ppg, "pore_pressure_ppg")
    require_finite(poisson_ratio, "poisson_ratio")
    if not 0.0 < poisson_ratio < 0.5:
        raise ValueError("poisson_ratio must be between 0 and 0.5")
    k_ratio = poisson_ratio / (1.0 - poisson_ratio)
    return k_ratio * (overburden_ppg - pore_pressure_ppg) + pore_pressure_ppg


def drilling_window(
    pore_pressure_ppg: float,
    fracture_gradient_ppg: float,
    kick_margin_ppg: float = 0.2,
    lost_circulation_margin_ppg: float = 0.2,
) -> dict[str, float | bool]:
    """Return the safe mud-weight window after kick/loss margins (user-editable)."""
    for value, name in (
        (pore_pressure_ppg, "pore_pressure_ppg"),
        (fracture_gradient_ppg, "fracture_gradient_ppg"),
        (kick_margin_ppg, "kick_margin_ppg"),
        (lost_circulation_margin_ppg, "lost_circulation_margin_ppg"),
    ):
        require_finite(value, name)
    min_mw = pore_pressure_ppg + kick_margin_ppg
    max_mw = fracture_gradient_ppg - lost_circulation_margin_ppg
    return {
        "min_mw_ppg": min_mw,
        "max_mw_ppg": max_mw,
        "window_ppg": max(0.0, max_mw - min_mw),
        "is_open": max_mw > min_mw,
    }
