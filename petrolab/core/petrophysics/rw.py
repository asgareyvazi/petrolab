"""Formation-water resistivity from salinity and temperature."""

from __future__ import annotations

from petrolab.core.validation import require_finite, require_positive


def rw75_from_salinity(salinity_ppm: float) -> float:
    """Estimate Rw at 75°F in ohm-m from NaCl-equivalent salinity in ppm."""
    require_positive(salinity_ppm, "salinity_ppm")
    return 0.0123 + 3647.5 / salinity_ppm**0.955


def salinity_from_rw75(rw75_ohm_m: float) -> float:
    """Invert the salinity correlation for Rw measured at 75°F."""
    require_finite(rw75_ohm_m, "rw75_ohm_m")
    if rw75_ohm_m <= 0.0123:
        raise ValueError("rw75_ohm_m must be greater than 0.0123 ohm-m")
    return (3647.5 / (rw75_ohm_m - 0.0123)) ** (1.0 / 0.955)


def arps_temperature_correction(rw1_ohm_m: float, t1_f: float, t2_f: float) -> float:
    """Correct water resistivity from temperature `t1_f` to `t2_f`."""
    require_positive(rw1_ohm_m, "rw1_ohm_m")
    require_finite(t1_f, "t1_f")
    require_finite(t2_f, "t2_f")
    if t1_f <= -6.77 or t2_f <= -6.77:
        raise ValueError("temperature must be greater than -6.77°F for this correlation")
    return rw1_ohm_m * (t1_f + 6.77) / (t2_f + 6.77)


def rw_at_temperature(rw75_ohm_m: float, temperature_f: float) -> float:
    """Correct Rw at 75°F to another Fahrenheit temperature."""
    return arps_temperature_correction(rw75_ohm_m, 75.0, temperature_f)
