"""AVO, Zoeppritz, reflectivity and synthetic-seismogram helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from petrolab.core.validation import require_finite, require_positive


@dataclass(frozen=True)
class AVOResponse:
    """Reflection coefficients over an incidence-angle sweep."""

    angles_deg: np.ndarray
    zoeppritz_pp: np.ndarray
    shuey_two_term: np.ndarray
    aki_richards: np.ndarray


def _validate_elastic(vp: float, vs: float, rho: float, prefix: str) -> None:
    require_positive(vp, f"{prefix}_vp")
    require_positive(vs, f"{prefix}_vs")
    require_positive(rho, f"{prefix}_rho")
    if vs >= vp:
        raise ValueError(f"{prefix}_vs must be less than {prefix}_vp")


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
    _validate_elastic(vp1, vs1, rho1, "upper")
    _validate_elastic(vp2, vs2, rho2, "lower")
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


def aki_richards_three_term(
    vp1: float,
    vs1: float,
    rho1: float,
    vp2: float,
    vs2: float,
    rho2: float,
    angle_deg: float,
) -> float:
    """Aki-Richards/Shuey-style three-term PP reflectivity approximation."""
    _validate_elastic(vp1, vs1, rho1, "upper")
    _validate_elastic(vp2, vs2, rho2, "lower")
    require_finite(angle_deg, "angle_deg")

    vp = 0.5 * (vp1 + vp2)
    vs = 0.5 * (vs1 + vs2)
    rho = 0.5 * (rho1 + rho2)
    delta_vp = vp2 - vp1
    delta_vs = vs2 - vs1
    delta_rho = rho2 - rho1
    theta = math.radians(angle_deg)

    intercept = 0.5 * (delta_vp / vp + delta_rho / rho)
    gradient = 0.5 * delta_vp / vp - 2.0 * (vs / vp) ** 2 * (
        delta_rho / rho + 2.0 * delta_vs / vs
    )
    curvature = 0.5 * delta_vp / vp
    return intercept + gradient * math.sin(theta) ** 2 + curvature * (
        math.tan(theta) ** 2 - math.sin(theta) ** 2
    )


# Short alias used by the UI and tests.
aki_richards = aki_richards_three_term


def zoeppritz_pp(
    vp1: float,
    vs1: float,
    rho1: float,
    vp2: float,
    vs2: float,
    rho2: float,
    angle_deg: float,
) -> float:
    """Exact plane-wave Zoeppritz PP reflection coefficient.

    The function raises ValueError for post-critical angles rather than silently
    returning complex amplitudes, because the desktop tool is meant for routine
    pre-stack screening.
    """
    _validate_elastic(vp1, vs1, rho1, "upper")
    _validate_elastic(vp2, vs2, rho2, "lower")
    require_finite(angle_deg, "angle_deg")
    if angle_deg < 0 or angle_deg >= 90:
        raise ValueError("angle_deg must be in [0, 90)")

    theta1 = math.radians(angle_deg)
    p = math.sin(theta1) / vp1

    terms = {
        "transmitted P": p * vp2,
        "reflected S": p * vs1,
        "transmitted S": p * vs2,
    }
    for name, value in terms.items():
        if abs(value) >= 1.0:
            raise ValueError(f"post-critical angle for {name}")

    theta2 = math.asin(p * vp2)
    phi1 = math.asin(p * vs1)
    phi2 = math.asin(p * vs2)

    matrix = np.array(
        [
            [-math.sin(theta1), -math.cos(phi1), math.sin(theta2), math.cos(phi2)],
            [math.cos(theta1), -math.sin(phi1), math.cos(theta2), -math.sin(phi2)],
            [
                2.0 * rho1 * vs1 * math.sin(phi1) * math.cos(theta1),
                rho1 * vs1 * (1.0 - 2.0 * math.sin(phi1) ** 2),
                2.0 * rho2 * vs2 * math.sin(phi2) * math.cos(theta2),
                rho2 * vs2 * (1.0 - 2.0 * math.sin(phi2) ** 2),
            ],
            [
                -rho1 * vp1 * (1.0 - 2.0 * math.sin(phi1) ** 2),
                rho1 * vs1 * math.sin(2.0 * phi1),
                rho2 * vp2 * (1.0 - 2.0 * math.sin(phi2) ** 2),
                -rho2 * vs2 * math.sin(2.0 * phi2),
            ],
        ],
        dtype=float,
    )
    vector = np.array(
        [
            math.sin(theta1),
            math.cos(theta1),
            2.0 * rho1 * vs1 * math.sin(phi1) * math.cos(theta1),
            rho1 * vp1 * (1.0 - 2.0 * math.sin(phi1) ** 2),
        ],
        dtype=float,
    )
    solution = np.linalg.solve(matrix, vector)
    return float(solution[0])


def angle_sweep(
    vp1: float,
    vs1: float,
    rho1: float,
    vp2: float,
    vs2: float,
    rho2: float,
    max_angle_deg: float = 40.0,
    step_deg: float = 2.0,
) -> AVOResponse:
    """Calculate exact and approximate PP reflectivity over an angle sweep."""
    require_positive(step_deg, "step_deg")
    if max_angle_deg <= 0:
        raise ValueError("max_angle_deg must be positive")
    angles = np.arange(0.0, max_angle_deg + 0.5 * step_deg, step_deg)
    exact: list[float] = []
    shuey: list[float] = []
    aki: list[float] = []
    for angle in angles:
        try:
            exact.append(zoeppritz_pp(vp1, vs1, rho1, vp2, vs2, rho2, float(angle)))
        except ValueError:
            exact.append(float("nan"))
        shuey.append(shuey_two_term(vp1, vs1, rho1, vp2, vs2, rho2, float(angle)))
        aki.append(aki_richards_three_term(vp1, vs1, rho1, vp2, vs2, rho2, float(angle)))
    return AVOResponse(angles, np.asarray(exact), np.asarray(shuey), np.asarray(aki))


def acoustic_impedance(vp: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Return acoustic impedance from velocity and density arrays."""
    vp_array = np.asarray(vp, dtype=float)
    rho_array = np.asarray(rho, dtype=float)
    if vp_array.shape != rho_array.shape:
        raise ValueError("vp and rho must have the same shape")
    if np.any(vp_array <= 0) or np.any(rho_array <= 0):
        raise ValueError("vp and rho values must be positive")
    return vp_array * rho_array


def reflection_coefficients_from_ai(ai: np.ndarray) -> np.ndarray:
    """Normal-incidence reflection coefficients from acoustic impedance."""
    ai_array = np.asarray(ai, dtype=float)
    if ai_array.ndim != 1 or ai_array.size < 2:
        raise ValueError("ai must be a one-dimensional array with at least two samples")
    upper = ai_array[:-1]
    lower = ai_array[1:]
    denom = lower + upper
    if np.any(denom == 0):
        raise ValueError("adjacent impedance sum must be non-zero")
    return (lower - upper) / denom


def ricker_wavelet(frequency_hz: float, time_s: np.ndarray) -> np.ndarray:
    """Return a Ricker wavelet for the supplied time vector."""
    require_positive(frequency_hz, "frequency_hz")
    time_array = np.asarray(time_s, dtype=float)
    argument = (math.pi * frequency_hz * time_array) ** 2
    return (1.0 - 2.0 * argument) * np.exp(-argument)


def synthetic_trace(reflectivity: np.ndarray, wavelet: np.ndarray) -> np.ndarray:
    """Convolve a reflectivity series with a wavelet, returning same length."""
    refl = np.asarray(reflectivity, dtype=float)
    wav = np.asarray(wavelet, dtype=float)
    if refl.ndim != 1 or wav.ndim != 1:
        raise ValueError("reflectivity and wavelet must be one-dimensional")
    if refl.size == 0 or wav.size == 0:
        raise ValueError("reflectivity and wavelet must not be empty")
    return np.convolve(refl, wav, mode="same")
