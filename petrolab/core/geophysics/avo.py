"""AVO approximation and wavelet helpers."""

from __future__ import annotations

import math

import numpy as np

from petrolab.core.validation import require_finite, require_positive


def shuey_two_term(
    vp1: float,
    vs1: float,
    rho1: float,
    vp2: float,
    vs2: float,
    rho2: float,
    angle_deg: float,
) -> float:
    """Calculate Shuey two-term reflection coefficient at incidence angle."""
    for value, name in (
        (vp1, "vp1"),
        (vs1, "vs1"),
        (rho1, "rho1"),
        (vp2, "vp2"),
        (vs2, "vs2"),
        (rho2, "rho2"),
    ):
        require_positive(value, name)
    require_finite(angle_deg, "angle_deg")
    vp_average = 0.5 * (vp1 + vp2)
    vs_average = 0.5 * (vs1 + vs2)
    rho_average = 0.5 * (rho1 + rho2)
    delta_vp = vp2 - vp1
    delta_vs = vs2 - vs1
    delta_rho = rho2 - rho1
    intercept = 0.5 * (delta_vp / vp_average + delta_rho / rho_average)
    gradient = 0.5 * delta_vp / vp_average - 2.0 * (vs_average / vp_average) ** 2 * (
        delta_rho / rho_average + 2.0 * delta_vs / vs_average
    )
    theta = math.radians(angle_deg)
    return intercept + gradient * math.sin(theta) ** 2


def ricker_wavelet(frequency_hz: float, time_s: np.ndarray) -> np.ndarray:
    """Return a Ricker wavelet for the supplied time vector."""
    require_positive(frequency_hz, "frequency_hz")
    argument = (math.pi * frequency_hz * time_s) ** 2
    return (1.0 - 2.0 * argument) * np.exp(-argument)
