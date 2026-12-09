"""Phase 2 reference tests. Every expected value was computed by hand from the
published equation, not copied from another program's output."""

import numpy as np
import pytest

from petrolab.core.capillary.micp import (
    convert_lab_pc_to_reservoir_pc,
    height_above_free_water_level,
    pore_throat_radius_um,
)
from petrolab.core.petrophysics.brittleness import dynamic_moduli, rickman_index
from petrolab.core.petrophysics.flow_units import (
    flow_zone_indicator,
    lorenz_coefficient,
    normalized_porosity,
    reservoir_quality_index,
    winland_r35,
)
from petrolab.core.petrophysics.gr_facies import classify_motif
from petrolab.core.petrophysics.permeability import coates, timur, tixier
from petrolab.core.petrophysics.toc import delta_log_r, toc_passey


# ---------- permeability ----------
def test_timur_reference():
    assert timur(0.20, 0.25) == pytest.approx(114.49, rel=1e-3)


def test_tixier_reference():
    assert tixier(0.20, 0.25) == pytest.approx(64.0, rel=1e-9)


def test_coates_reference():
    assert coates(0.20, 0.25) == pytest.approx(144.0, rel=1e-9)


def test_tixier_gas_lower_than_oil():
    assert tixier(0.2, 0.25, fluid="gas") < tixier(0.2, 0.25, fluid="oil")


# ---------- TOC ----------
def test_delta_log_r_reference():
    assert delta_log_r(20, 5, 90, 70) == pytest.approx(1.00206, abs=1e-4)


def test_toc_passey_reference():
    dlr = delta_log_r(20, 5, 90, 70)
    assert toc_passey(dlr, lom=10) == pytest.approx(4.07, rel=0.01)


# ---------- brittleness ----------
def test_dynamic_moduli_reference():
    e_gpa, nu = dynamic_moduli(4000, 2300, 2500)
    assert e_gpa == pytest.approx(33.14, abs=0.05)
    assert nu == pytest.approx(0.2530, abs=1e-3)


def test_rickman_reference():
    value = rickman_index(33.14, 0.253, 10, 60, 0.15, 0.35)
    assert value == pytest.approx(0.474, abs=0.005)


def test_rickman_rejects_bad_range():
    with pytest.raises(ValueError):
        rickman_index(30, 0.25, 60, 10, 0.15, 0.35)


# ---------- MICP ----------
def test_pc_conversion_reference():
    assert convert_lab_pc_to_reservoir_pc(100, 30, 0) == pytest.approx(8.158, abs=0.01)


def test_height_above_fwl_reference():
    # 8.158 psi / (0.052 * (9.0 - 6.5)) = 62.8 ft
    assert height_above_free_water_level(8.158, 9.0, 6.5) == pytest.approx(62.76, abs=0.1)


def test_height_requires_positive_density_contrast():
    with pytest.raises(ValueError):
        height_above_free_water_level(10, 6.0, 9.0)


def test_pore_throat_radius_matches_rule_of_thumb():
    # r (um) ~ 107 / Pc (psi) for mercury-air
    assert pore_throat_radius_um(100) == pytest.approx(1.0666, abs=1e-3)


# ---------- flow units ----------
def test_winland_r35_reference():
    assert winland_r35(100, 0.20) == pytest.approx(6.08, rel=0.01)


def test_rqi_fzi_reference():
    assert reservoir_quality_index(100, 0.20) == pytest.approx(0.7021, abs=1e-3)
    assert normalized_porosity(0.20) == pytest.approx(0.25, abs=1e-12)
    assert flow_zone_indicator(100, 0.20) == pytest.approx(2.8085, abs=2e-3)


def test_lorenz_homogeneous_is_zero():
    assert lorenz_coefficient([50, 50, 50, 50], [1, 1, 1, 1], [0.2, 0.2, 0.2, 0.2]) == pytest.approx(0.0, abs=1e-9)


def test_lorenz_heterogeneous_two_layers():
    # k = 1000 and 1 mD, equal thickness/porosity -> hand value ~0.4988
    assert lorenz_coefficient([1000, 1], [1, 1]) == pytest.approx(0.4988, abs=1e-3)


def test_lorenz_input_validation():
    with pytest.raises(ValueError):
        lorenz_coefficient([], [])
    with pytest.raises(ValueError):
        lorenz_coefficient([10, 20], [1])


# ---------- GR motifs ----------
DEPTH = np.arange(0, 101, 1.0)


def test_motif_bell_is_fining_upward():
    gr = 40 + 0.8 * DEPTH  # GR higher at depth = shale at base
    assert classify_motif(DEPTH, gr).name == "bell"


def test_motif_funnel_is_coarsening_upward():
    gr = 120 - 0.8 * DEPTH
    assert classify_motif(DEPTH, gr).name == "funnel"


def test_motif_cylindrical():
    gr = np.full_like(DEPTH, 50.0)
    assert classify_motif(DEPTH, gr).name == "cylindrical"


def test_motif_serrated():
    gr = np.where(np.arange(len(DEPTH)) % 2 == 0, 30.0, 90.0)
    assert classify_motif(DEPTH, gr).name == "serrated"


def test_motif_symmetrical():
    gr = 40 + 80 * (1 - np.abs(DEPTH - 50) / 50)
    assert classify_motif(DEPTH, gr).name == "symmetrical"


def test_motif_rejects_unsorted_depth():
    with pytest.raises(ValueError):
        classify_motif([3, 2, 1], [50, 50, 50])
