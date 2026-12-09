"""Empirical permeability estimators from porosity and irreducible water saturation."""

from __future__ import annotations

from petrolab.core.validation import require_fraction


def _validate(porosity: float, swi: float) -> None:
    require_fraction(porosity, "porosity", closed=False)
    require_fraction(swi, "swi", closed=False)


def timur(porosity: float, swi: float) -> float:
    """Timur-style permeability estimate in mD."""
    _validate(porosity, swi)
    return 10_000.0 * porosity**4.5 / swi**2


def tixier(porosity: float, swi: float, *, fluid: str = "oil") -> float:
    """Tixier permeability estimate in mD for oil or gas constants."""
    _validate(porosity, swi)
    constants = {"oil": 250.0, "gas": 79.0}
    key = fluid.strip().lower()
    if key not in constants:
        raise ValueError("fluid must be 'oil' or 'gas'")
    return (constants[key] * porosity**3 / swi) ** 2


def coates(porosity: float, swi: float) -> float:
    """Coates-style permeability estimate in mD."""
    _validate(porosity, swi)
    return (100.0 * porosity**2 * (1.0 - swi) / swi) ** 2
