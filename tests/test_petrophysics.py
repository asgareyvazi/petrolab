import pytest

from petrolab.core.petrophysics.archie import archie_sw, formation_factor, resistivity_index
from petrolab.core.petrophysics.brittleness import dynamic_moduli, rickman_index
from petrolab.core.petrophysics.permeability import coates, timur, tixier
from petrolab.core.petrophysics.porosity import density_porosity, fluid_density_from_salinity
from petrolab.core.petrophysics.rw import arps_temperature_correction, rw75_from_salinity, salinity_from_rw75
from petrolab.core.petrophysics.toc import delta_log_r, toc_passey
from petrolab.core.petrophysics.vsh import all_models, gr_index


def test_gr_index_and_vsh_reference_values() -> None:
    index = gr_index(80.0, 40.0, 140.0)
    assert index == pytest.approx(0.4)
    models = all_models(index)
    assert models["Linear"] == pytest.approx(0.400, abs=0.001)
    assert models["Larionov Tertiary"] == pytest.approx(0.149, abs=0.001)
    assert models["Larionov Older"] == pytest.approx(0.245, abs=0.001)
    assert models["Clavier"] == pytest.approx(0.227, abs=0.001)
    assert models["Stieber"] == pytest.approx(0.182, abs=0.001)


def test_gr_index_clipping_and_bad_endpoints() -> None:
    assert gr_index(20.0, 40.0, 140.0) == 0.0
    assert gr_index(160.0, 40.0, 140.0) == 1.0
    with pytest.raises(ValueError, match="greater"):
        gr_index(80.0, 100.0, 100.0)


def test_density_porosity_reference() -> None:
    assert density_porosity(2.40, 2.65, 1.0) == pytest.approx(0.151515, rel=1e-5)
    assert fluid_density_from_salinity(100_000.0) == pytest.approx(1.073)


def test_rw_salinity_roundtrip_and_temperature_correction() -> None:
    salinity = 30_000.0
    rw75 = rw75_from_salinity(salinity)
    assert rw75 == pytest.approx(0.206, abs=0.002)
    assert salinity_from_rw75(rw75) == pytest.approx(salinity)
    assert arps_temperature_correction(1.0, 75.0, 200.0) < 1.0


def test_archie_reference() -> None:
    sw = archie_sw(0.05, 20.0, 0.22)
    assert sw == pytest.approx(0.227, abs=0.001)
    assert formation_factor(0.22) == pytest.approx(20.661, abs=0.001)
    assert resistivity_index(0.5, 2.0) == pytest.approx(4.0)


def test_archie_clamps_and_rejects_invalid_porosity() -> None:
    assert archie_sw(10.0, 1.0, 0.1) == 1.0
    with pytest.raises(ValueError, match="fraction"):
        archie_sw(0.1, 10.0, 0.0)


def test_permeability_estimators_return_positive_results() -> None:
    for result in (timur(0.20, 0.25), tixier(0.20, 0.25), coates(0.20, 0.25)):
        assert result > 0
    with pytest.raises(ValueError, match="oil.*gas"):
        tixier(0.20, 0.25, fluid="water")


def test_delta_log_r_and_toc() -> None:
    value = delta_log_r(10.0, 1.0, 100.0, 80.0)
    assert value == pytest.approx(1.4)
    assert toc_passey(value, 10.0) > 0


def test_dynamic_moduli_and_rickman() -> None:
    young, poisson = dynamic_moduli(4000.0, 2300.0, 2400.0)
    assert young > 0
    assert 0 < poisson < 0.5
    assert 0 <= rickman_index(young, poisson, 10.0, 60.0, 0.1, 0.4) <= 1
