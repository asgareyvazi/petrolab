"""Unit conversion helpers used by the engineering core."""

from __future__ import annotations

_FACTORS: dict[tuple[str, str], float] = {
    ("ft", "m"): 0.3048,
    ("m", "ft"): 1 / 0.3048,
    ("in", "m"): 0.0254,
    ("m", "in"): 1 / 0.0254,
    ("g/cc", "ppg"): 8.33,
    ("ppg", "g/cc"): 1 / 8.33,
    ("sg", "ppg"): 8.33,
    ("ppg", "sg"): 1 / 8.33,
    ("g/cc", "sg"): 1.0,
    ("sg", "g/cc"): 1.0,
    ("psi", "kpa"): 6.89476,
    ("kpa", "psi"): 1 / 6.89476,
    ("psi", "mpa"): 0.00689476,
    ("mpa", "psi"): 1 / 0.00689476,
    ("psi/ft", "ppg"): 1 / 0.052,
    ("ppg", "psi/ft"): 0.052,
    ("us/ft", "us/m"): 1 / 0.3048,
    ("us/m", "us/ft"): 0.3048,
    ("ohm.m", "ohm-m"): 1.0,
    ("ohm-m", "ohm.m"): 1.0,
}


def _norm(unit: str) -> str:
    return unit.strip().lower().replace("μ", "u").replace("°", "")


def convert(value: float, from_unit: str, to_unit: str) -> float:
    """Convert a scalar value between supported oilfield/SI units."""
    src = _norm(from_unit)
    dst = _norm(to_unit)
    if src == dst:
        return value
    key = (src, dst)
    if key not in _FACTORS:
        raise ValueError(f"No conversion defined: {from_unit!r} -> {to_unit!r}")
    return value * _FACTORS[key]


def f_to_c(t_f: float) -> float:
    """Convert Fahrenheit to Celsius."""
    return (t_f - 32.0) * 5.0 / 9.0


def c_to_f(t_c: float) -> float:
    """Convert Celsius to Fahrenheit."""
    return t_c * 9.0 / 5.0 + 32.0


def pressure_gradient_psi(depth_ft: float, mud_weight_ppg: float) -> float:
    """Pressure in psi from TVD and fluid gradient in ppg."""
    if depth_ft < 0:
        raise ValueError("depth_ft must be non-negative")
    return 0.052 * mud_weight_ppg * depth_ft


def gradient_ppg(pressure_psi: float, depth_ft: float) -> float:
    """Equivalent mud weight in ppg from pressure and TVD."""
    if depth_ft <= 0:
        raise ValueError("depth_ft must be positive")
    return pressure_psi / (0.052 * depth_ft)
