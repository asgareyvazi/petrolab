"""Flow-unit characterization: Winland R35, RQI/FZI and the Lorenz coefficient.

Permeability in mD, porosity as a fraction unless a function states otherwise.
References: Kolodzie (1980) / Winland, Amaefule et al. (1993),
Schmalz & Rahme (1950) Lorenz coefficient.
"""

from __future__ import annotations

import math

from petrolab.core.validation import require_fraction, require_positive


def winland_r35(permeability_md: float, porosity_frac: float) -> float:
    """Winland r35 pore-throat radius in micrometres.

    log10(R35) = 0.732 + 0.588*log10(k_mD) - 0.864*log10(phi_percent)
    Porosity is supplied as a fraction and converted to percent internally.
    """
    require_positive(permeability_md, "permeability_md")
    require_fraction(porosity_frac, "porosity_frac", closed=False)
    porosity_percent = porosity_frac * 100.0
    log_r35 = (
        0.732
        + 0.588 * math.log10(permeability_md)
        - 0.864 * math.log10(porosity_percent)
    )
    return 10.0**log_r35


def reservoir_quality_index(permeability_md: float, porosity_frac: float) -> float:
    """Reservoir Quality Index (RQI) in micrometres.

    RQI = 0.0314 * sqrt(k_mD / phi_frac)
    The 0.0314 factor converts mD/fraction into micrometres.
    """
    require_positive(permeability_md, "permeability_md")
    require_fraction(porosity_frac, "porosity_frac", closed=False)
    return 0.0314 * math.sqrt(permeability_md / porosity_frac)


def normalized_porosity(porosity_frac: float) -> float:
    """Pore-volume-to-grain-volume ratio phi_z = phi / (1 - phi)."""
    require_fraction(porosity_frac, "porosity_frac", closed=False)
    return porosity_frac / (1.0 - porosity_frac)


def flow_zone_indicator(permeability_md: float, porosity_frac: float) -> float:
    """Flow Zone Indicator (FZI) in micrometres.

    FZI = RQI / phi_z
    """
    rqi = reservoir_quality_index(permeability_md, porosity_frac)
    phi_z = normalized_porosity(porosity_frac)
    return rqi / phi_z


def lorenz_coefficient(
    permeability_md: list[float],
    thickness_ft: list[float],
    porosity_frac: list[float] | None = None,
) -> float:
    """Stratigraphic/flow Lorenz coefficient in [0, 1].

    Samples are sorted by descending k/phi (flow capacity per unit storage),
    then the normalized cumulative flow capacity (sum k*h) is compared with
    the normalized cumulative storage capacity (sum phi*h, or h if porosity is
    omitted). The Lorenz coefficient is 2 * area between the curve and the
    45-degree line. 0 = perfectly homogeneous, 1 = fully heterogeneous.
    """
    n = len(permeability_md)
    if n == 0:
        raise ValueError("permeability_md must not be empty")
    if len(thickness_ft) != n:
        raise ValueError("permeability_md and thickness_ft must have equal length")
    if porosity_frac is None:
        porosity_frac = [1.0] * n
    elif len(porosity_frac) != n:
        raise ValueError("porosity_frac must match permeability_md length")

    for k in permeability_md:
        require_positive(k, "permeability_md value")
    for h in thickness_ft:
        require_positive(h, "thickness_ft value")
    for phi in porosity_frac:
        require_positive(phi, "porosity_frac value")

    samples = []
    for k, h, phi in zip(permeability_md, thickness_ft, porosity_frac):
        flow = k * h
        storage = phi * h
        ratio = k / phi
        samples.append((ratio, flow, storage))
    samples.sort(key=lambda item: item[0], reverse=True)

    total_flow = sum(item[1] for item in samples)
    total_storage = sum(item[2] for item in samples)
    if total_flow == 0 or total_storage == 0:
        raise ValueError("total flow and storage capacity must be positive")

    cum_flow = 0.0
    cum_storage = 0.0
    area = 0.0
    prev_storage = 0.0
    prev_flow = 0.0
    for _ratio, flow, storage in samples:
        cum_flow += flow / total_flow
        cum_storage += storage / total_storage
        area += 0.5 * (cum_flow + prev_flow) * (cum_storage - prev_storage)
        prev_flow = cum_flow
        prev_storage = cum_storage
    return max(0.0, min(1.0, 2.0 * (area - 0.5)))
