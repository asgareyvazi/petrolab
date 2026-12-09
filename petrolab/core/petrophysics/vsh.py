"""Shale-volume estimators from the gamma-ray index."""

from __future__ import annotations

import math

from petrolab.core.validation import clamp, require_fraction


def gr_index(gr: float, gr_clean: float, gr_shale: float, *, clip: bool = True) -> float:
    """Calculate the gamma-ray index `(GR-GRclean)/(GRshale-GRclean)`."""
    if gr_shale <= gr_clean:
        raise ValueError("gr_shale must be greater than gr_clean")
    value = (gr - gr_clean) / (gr_shale - gr_clean)
    return clamp(value) if clip else value


def _check_index(index: float) -> None:
    require_fraction(index, "index")


def vsh_linear(index: float) -> float:
    """Linear shale-volume estimate."""
    _check_index(index)
    return index


def vsh_larionov_tertiary(index: float) -> float:
    """Larionov correction for Tertiary rocks."""
    _check_index(index)
    return clamp(0.083 * (2 ** (3.7 * index) - 1.0))


def vsh_larionov_older(index: float) -> float:
    """Larionov correction for older consolidated rocks."""
    _check_index(index)
    return clamp(0.33 * (2 ** (2.0 * index) - 1.0))


def vsh_clavier(index: float) -> float:
    """Clavier correction."""
    _check_index(index)
    radicand = 3.38 - (index + 0.7) ** 2
    if radicand < 0:
        raise ValueError("index is outside the Clavier equation domain")
    return clamp(1.7 - math.sqrt(radicand))


def vsh_stieber(index: float) -> float:
    """Stieber correction: `Igr / (3 - 2*Igr)`."""
    _check_index(index)
    return clamp(index / (3.0 - 2.0 * index))


def all_models(index: float) -> dict[str, float]:
    """Return all supported Vsh model results for one GR index."""
    return {
        "Linear": vsh_linear(index),
        "Larionov Tertiary": vsh_larionov_tertiary(index),
        "Larionov Older": vsh_larionov_older(index),
        "Clavier": vsh_clavier(index),
        "Stieber": vsh_stieber(index),
    }
