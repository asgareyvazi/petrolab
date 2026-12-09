"""Total-organic-carbon estimates from Delta-log-R and density."""

from __future__ import annotations

import math

from petrolab.core.validation import require_finite, require_positive


def delta_log_r(
    resistivity_ohm_m: float,
    baseline_resistivity_ohm_m: float,
    sonic_us_ft: float,
    baseline_sonic_us_ft: float,
    sonic_scale: float = 0.02,
) -> float:
    """Calculate Passey Delta-log-R using base-10 logarithms."""
    require_positive(resistivity_ohm_m, "resistivity_ohm_m")
    require_positive(baseline_resistivity_ohm_m, "baseline_resistivity_ohm_m")
    for value, name in (
        (sonic_us_ft, "sonic_us_ft"),
        (baseline_sonic_us_ft, "baseline_sonic_us_ft"),
        (sonic_scale, "sonic_scale"),
    ):
        require_finite(value, name)
    return math.log10(resistivity_ohm_m / baseline_resistivity_ohm_m) + sonic_scale * (
        sonic_us_ft - baseline_sonic_us_ft
    )


def toc_passey(delta_log_r_value: float, lom: float) -> float:
    """Estimate TOC in weight percent from Delta-log-R and LOM."""
    require_finite(delta_log_r_value, "delta_log_r_value")
    require_finite(lom, "lom")
    return delta_log_r_value * 10 ** (2.297 - 0.1688 * lom)


def toc_schmoker(rho_bulk_g_cc: float) -> float:
    """Simple density-based TOC screening estimate in weight percent."""
    require_positive(rho_bulk_g_cc, "rho_bulk_g_cc")
    return max(0.0, (2.85 - rho_bulk_g_cc) / 0.025)
