import pytest

from petrolab.core.units import c_to_f, convert, f_to_c, gradient_ppg, pressure_gradient_psi


def test_length_roundtrip() -> None:
    assert convert(convert(100.0, "ft", "m"), "m", "ft") == pytest.approx(100.0)


def test_gradient_conversion_roundtrip() -> None:
    assert convert(10.0, "ppg", "psi/ft") == pytest.approx(0.52)
    assert convert(0.52, "psi/ft", "ppg") == pytest.approx(10.0)


def test_temperature_roundtrip() -> None:
    assert c_to_f(f_to_c(212.0)) == pytest.approx(212.0)


def test_pressure_gradient_roundtrip() -> None:
    pressure = pressure_gradient_psi(10_000.0, 10.0)
    assert pressure == pytest.approx(5200.0)
    assert gradient_ppg(pressure, 10_000.0) == pytest.approx(10.0)


def test_unsupported_unit_pair_fails() -> None:
    with pytest.raises(ValueError, match="No conversion"):
        convert(1.0, "ft", "psi")
