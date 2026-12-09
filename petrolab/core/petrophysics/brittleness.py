"""Elastic-property and shale-brittleness helpers."""

from __future__ import annotations

from petrolab.core.validation import clamp, require_finite, require_positive


def dynamic_moduli(vp_m_s: float, vs_m_s: float, rho_kg_m3: float) -> tuple[float, float]:
    """Return dynamic Young's modulus in GPa and Poisson's ratio."""
    require_positive(vp_m_s, "vp_m_s")
    require_positive(vs_m_s, "vs_m_s")
    require_positive(rho_kg_m3, "rho_kg_m3")
    if vp_m_s <= vs_m_s:
        raise ValueError("vp_m_s must be greater than vs_m_s")
    vp2 = vp_m_s**2
    vs2 = vs_m_s**2
    young_pa = rho_kg_m3 * vs2 * (3.0 * vp2 - 4.0 * vs2) / (vp2 - vs2)
    poisson = (vp2 - 2.0 * vs2) / (2.0 * (vp2 - vs2))
    return young_pa * 1e-9, poisson


def rickman_index(
    young_gpa: float,
    poisson: float,
    young_min_gpa: float,
    young_max_gpa: float,
    poisson_min: float,
    poisson_max: float,
    *,
    clip: bool = True,
) -> float:
    """Calculate the average normalized Young/Poisson brittleness index."""
    for value, name in (
        (young_gpa, "young_gpa"),
        (poisson, "poisson"),
        (young_min_gpa, "young_min_gpa"),
        (young_max_gpa, "young_max_gpa"),
        (poisson_min, "poisson_min"),
        (poisson_max, "poisson_max"),
    ):
        require_finite(value, name)
    if young_max_gpa <= young_min_gpa:
        raise ValueError("young_max_gpa must be greater than young_min_gpa")
    if poisson_max <= poisson_min:
        raise ValueError("poisson_max must be greater than poisson_min")
    normalized_young = (young_gpa - young_min_gpa) / (young_max_gpa - young_min_gpa)
    normalized_poisson = (poisson_max - poisson) / (poisson_max - poisson_min)
    value = 0.5 * (normalized_young + normalized_poisson)
    return clamp(value) if clip else value
