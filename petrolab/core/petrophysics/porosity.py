"""Density-porosity calculations."""

from __future__ import annotations

from petrolab.core.validation import require_finite

MATRIX_DENSITIES_G_CC: dict[str, float] = {
    "Sandstone": 2.65,
    "Limestone": 2.71,
    "Dolomite": 2.87,
    "Anhydrite": 2.98,
}


def density_porosity(rho_bulk: float, rho_matrix: float = 2.65, rho_fluid: float = 1.0) -> float:
    """Calculate density porosity as a fraction; densities are in g/cc."""
    for value, name in (
        (rho_bulk, "rho_bulk"),
        (rho_matrix, "rho_matrix"),
        (rho_fluid, "rho_fluid"),
    ):
        require_finite(value, name)
    if rho_matrix <= rho_fluid:
        raise ValueError("rho_matrix must be greater than rho_fluid")
    return (rho_matrix - rho_bulk) / (rho_matrix - rho_fluid)


def fluid_density_from_salinity(ppm_nacl: float) -> float:
    """Approximate surface brine density in g/cc from NaCl ppm."""
    if ppm_nacl < 0:
        raise ValueError("ppm_nacl must be non-negative")
    return 1.0 + 0.73 * ppm_nacl * 1e-6


def convert_matrix_density(
    porosity: float,
    rho_matrix_old: float,
    rho_matrix_new: float,
    rho_fluid: float = 1.0,
) -> float:
    """Recalculate porosity after changing the assumed matrix density."""
    rho_bulk = rho_matrix_old - porosity * (rho_matrix_old - rho_fluid)
    return density_porosity(rho_bulk, rho_matrix_new, rho_fluid)
