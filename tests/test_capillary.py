import pytest

from petrolab.core.capillary.micp import (
    convert_lab_pc_to_reservoir_pc,
    height_above_free_water_level,
    pore_throat_radius_um,
)


def test_lab_to_reservoir_pc_is_non_negative() -> None:
    converted = convert_lab_pc_to_reservoir_pc(1000.0, 30.0, 30.0)
    assert 0 < converted < 1000.0


def test_saturation_height_reference() -> None:
    height = height_above_free_water_level(100.0, 8.6, 6.6)
    assert height == pytest.approx(961.538, rel=1e-4)


def test_pore_throat_radius_decreases_with_pressure() -> None:
    assert pore_throat_radius_um(100.0) > pore_throat_radius_um(1000.0)


def test_height_rejects_inverted_density_contrast() -> None:
    with pytest.raises(ValueError, match="must exceed"):
        height_above_free_water_level(100.0, 6.0, 7.0)
