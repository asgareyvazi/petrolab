"""NMR T2 spectrum simulation and non-negative inversion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from petrolab.core.validation import require_positive


@dataclass(frozen=True)
class NMRInversionResult:
    """Recovered T2 amplitudes and fit diagnostics."""

    amplitudes: np.ndarray
    predicted_echo: np.ndarray
    residual_norm: float
    porosity: float


def lognormal_t2_distribution(
    t2_ms: list[float] | np.ndarray,
    mean_log10_ms: float,
    sigma_log10: float,
    porosity: float,
) -> np.ndarray:
    """Return a discrete lognormal T2 amplitude spectrum summing to porosity."""
    require_positive(sigma_log10, "sigma_log10")
    require_positive(porosity, "porosity")
    t2 = np.asarray(t2_ms, dtype=float)
    if t2.ndim != 1 or t2.size < 2:
        raise ValueError("t2_ms must be a one-dimensional array with at least two bins")
    if np.any(t2 <= 0):
        raise ValueError("t2_ms values must be positive")
    log_t2 = np.log10(t2)
    spectrum = np.exp(-0.5 * ((log_t2 - mean_log10_ms) / sigma_log10) ** 2)
    total = spectrum.sum()
    if total <= 0:
        raise ValueError("spectrum has zero area")
    return porosity * spectrum / total


def multi_component_t2_distribution(
    t2_ms: list[float] | np.ndarray,
    components: list[tuple[float, float, float]],
) -> np.ndarray:
    """Sum lognormal components: `(porosity, mean_log10_ms, sigma_log10)`."""
    t2 = np.asarray(t2_ms, dtype=float)
    total = np.zeros_like(t2, dtype=float)
    if not components:
        raise ValueError("components must not be empty")
    for porosity, mean_log10_ms, sigma_log10 in components:
        total += lognormal_t2_distribution(t2, mean_log10_ms, sigma_log10, porosity)
    return total


def relaxation_kernel(echo_times_ms: list[float] | np.ndarray, t2_ms: list[float] | np.ndarray) -> np.ndarray:
    """Return the exponential decay kernel `exp(-TE/T2)`."""
    echo = np.asarray(echo_times_ms, dtype=float)
    t2 = np.asarray(t2_ms, dtype=float)
    if echo.ndim != 1 or t2.ndim != 1:
        raise ValueError("echo_times_ms and t2_ms must be one-dimensional")
    if np.any(echo < 0) or np.any(t2 <= 0):
        raise ValueError("echo times must be non-negative and T2 bins must be positive")
    return np.exp(-echo[:, None] / t2[None, :])


def synthesize_echo_train(
    t2_ms: list[float] | np.ndarray,
    amplitudes: list[float] | np.ndarray,
    echo_times_ms: list[float] | np.ndarray,
    noise_std: float = 0.0,
    seed: int | None = None,
) -> np.ndarray:
    """Generate an NMR echo train from a discrete T2 spectrum."""
    amp = np.asarray(amplitudes, dtype=float)
    if np.any(amp < 0):
        raise ValueError("amplitudes must be non-negative")
    kernel = relaxation_kernel(echo_times_ms, t2_ms)
    if kernel.shape[1] != amp.size:
        raise ValueError("amplitudes length must match T2 bins")
    echo = kernel @ amp
    if noise_std > 0:
        rng = np.random.default_rng(seed)
        echo = echo + rng.normal(0.0, noise_std, size=echo.shape)
    return echo


def invert_echo_train(
    t2_ms: list[float] | np.ndarray,
    echo_times_ms: list[float] | np.ndarray,
    echo_amplitudes: list[float] | np.ndarray,
    damping: float = 0.0,
) -> NMRInversionResult:
    """Invert an echo train using non-negative least squares."""
    if damping < 0:
        raise ValueError("damping must be non-negative")
    kernel = relaxation_kernel(echo_times_ms, t2_ms)
    echo = np.asarray(echo_amplitudes, dtype=float)
    if echo.ndim != 1 or echo.size != kernel.shape[0]:
        raise ValueError("echo_amplitudes length must match echo_times_ms")
    matrix = kernel
    rhs = echo
    if damping > 0:
        matrix = np.vstack([kernel, np.sqrt(damping) * np.eye(kernel.shape[1])])
        rhs = np.concatenate([echo, np.zeros(kernel.shape[1])])
    amplitudes, residual = nnls(matrix, rhs)
    predicted = kernel @ amplitudes
    return NMRInversionResult(amplitudes, predicted, float(residual), float(amplitudes.sum()))
