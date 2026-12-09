"""Archie water-saturation and formation-factor calculations."""

from __future__ import annotations

from petrolab.core.validation import clamp, require_fraction, require_positive


def formation_factor(porosity: float, a: float = 1.0, m: float = 2.0) -> float:
    """Calculate formation factor `F = a / phi**m`."""
    require_fraction(porosity, "porosity", closed=False)
    require_positive(a, "a")
    require_positive(m, "m")
    return a / porosity**m


def archie_sw(
    rw_ohm_m: float,
    rt_ohm_m: float,
    porosity: float,
    a: float = 1.0,
    m: float = 2.0,
    n: float = 2.0,
    *,
    clip: bool = True,
) -> float:
    """Calculate Archie water saturation as a fraction."""
    require_positive(rw_ohm_m, "rw_ohm_m")
    require_positive(rt_ohm_m, "rt_ohm_m")
    require_fraction(porosity, "porosity", closed=False)
    require_positive(a, "a")
    require_positive(m, "m")
    require_positive(n, "n")
    value = (a * rw_ohm_m / (porosity**m * rt_ohm_m)) ** (1.0 / n)
    return clamp(value) if clip else value


def resistivity_index(sw: float, n: float = 2.0) -> float:
    """Calculate Archie resistivity index `I = 1 / Sw**n`."""
    require_fraction(sw, "sw", closed=False)
    require_positive(n, "n")
    return 1.0 / sw**n
