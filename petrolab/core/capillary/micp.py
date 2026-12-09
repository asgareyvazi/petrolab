"""MICP pressure conversion, saturation height, and pore-throat radius helpers."""

from __future__ import annotations

import math

from petrolab.core.validation import require_finite, require_positive

LAB_MERCURY_AIR_INTERFACIAL_TENSION_MN_M = 480.0
LAB_MERCURY_AIR_CONTACT_ANGLE_DEG = 140.0


def convert_lab_pc_to_reservoir_pc(
    pc_lab_psi: float,
    reservoir_ift_mn_m: float,
    reservoir_contact_angle_deg: float,
    lab_ift_mn_m: float = LAB_MERCURY_AIR_INTERFACIAL_TENSION_MN_M,
    lab_contact_angle_deg: float = LAB_MERCURY_AIR_CONTACT_ANGLE_DEG,
) -> float:
    """Convert laboratory mercury-air Pc to reservoir-fluid Pc in psi."""
    for value, name in (
        (pc_lab_psi, "pc_lab_psi"),
        (reservoir_ift_mn_m, "reservoir_ift_mn_m"),
        (reservoir_contact_angle_deg, "reservoir_contact_angle_deg"),
        (lab_ift_mn_m, "lab_ift_mn_m"),
        (lab_contact_angle_deg, "lab_contact_angle_deg"),
    ):
        require_finite(value, name)
    if pc_lab_psi < 0:
        raise ValueError("pc_lab_psi must be non-negative")
    require_positive(reservoir_ift_mn_m, "reservoir_ift_mn_m")
    require_positive(lab_ift_mn_m, "lab_ift_mn_m")
    lab_term = lab_ift_mn_m * abs(math.cos(math.radians(lab_contact_angle_deg)))
    reservoir_term = reservoir_ift_mn_m * abs(math.cos(math.radians(reservoir_contact_angle_deg)))
    if lab_term == 0:
        raise ValueError("lab capillary term is zero")
    return pc_lab_psi * reservoir_term / lab_term


def height_above_free_water_level(
    pc_reservoir_psi: float,
    water_density_ppg: float,
    hydrocarbon_density_ppg: float,
) -> float:
    """Calculate height above FWL in ft from reservoir capillary pressure."""
    if pc_reservoir_psi < 0:
        raise ValueError("pc_reservoir_psi must be non-negative")
    require_positive(water_density_ppg, "water_density_ppg")
    require_positive(hydrocarbon_density_ppg, "hydrocarbon_density_ppg")
    delta_density_ppg = water_density_ppg - hydrocarbon_density_ppg
    if delta_density_ppg <= 0:
        raise ValueError("water_density_ppg must exceed hydrocarbon_density_ppg")
    gradient_psi_ft = 0.052 * delta_density_ppg
    return pc_reservoir_psi / gradient_psi_ft


def pore_throat_radius_um(
    pc_lab_psi: float,
    lab_ift_mn_m: float = LAB_MERCURY_AIR_INTERFACIAL_TENSION_MN_M,
    lab_contact_angle_deg: float = LAB_MERCURY_AIR_CONTACT_ANGLE_DEG,
) -> float:
    """Calculate pore-throat radius in micrometres from lab Pc using Washburn."""
    require_positive(pc_lab_psi, "pc_lab_psi")
    require_positive(lab_ift_mn_m, "lab_ift_mn_m")
    pc_pa = pc_lab_psi * 6894.757293168
    sigma_n_m = lab_ift_mn_m * 1e-3
    cos_theta = abs(math.cos(math.radians(lab_contact_angle_deg)))
    return 2.0 * sigma_n_m * cos_theta / pc_pa * 1e6
