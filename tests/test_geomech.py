import pytest

from petrolab.core.geomech.mincurv import SurveyStation, build_trajectory, min_curvature_step
from petrolab.core.geomech.ppfg import (
    bowers_effective_stress_psi,
    bowers_loading_pore_pressure_gradient,
    drilling_window,
    eaton_fracture_gradient,
    eaton_pore_pressure_gradient,
    eaton_resistivity_pore_pressure_gradient,
    overburden_gradient,
    overburden_pressure,
)


def test_vertical_minimum_curvature_interval() -> None:
    d_tvd, d_north, d_east, dogleg = min_curvature_step(0, 0, 0, 100, 0, 0)
    assert d_tvd == pytest.approx(100.0)
    assert d_north == pytest.approx(0.0, abs=1e-12)
    assert d_east == pytest.approx(0.0, abs=1e-12)
    assert dogleg == pytest.approx(0.0)


def test_horizontal_north_interval() -> None:
    d_tvd, d_north, d_east, _ = min_curvature_step(0, 90, 0, 100, 90, 0)
    assert d_tvd == pytest.approx(0.0, abs=1e-12)
    assert d_north == pytest.approx(100.0)
    assert d_east == pytest.approx(0.0, abs=1e-12)


def test_build_vertical_trajectory() -> None:
    stations = [SurveyStation(0, 0, 0), SurveyStation(100, 0, 0), SurveyStation(200, 0, 0)]
    result = build_trajectory(stations)
    assert result[-1].tvd == pytest.approx(200.0)


def test_overburden_integration_constant_density() -> None:
    depths = [0.0, 1000.0, 2000.0]
    densities = [17.0, 17.0, 17.0]
    assert overburden_pressure(depths, densities) == pytest.approx([0.0, 884.0, 1768.0])
    assert overburden_gradient(depths, densities) == pytest.approx([17.0, 17.0, 17.0])


def test_eaton_normal_trend_returns_hydrostatic() -> None:
    pp = eaton_pore_pressure_gradient(17.0, 8.6, 100.0, 100.0)
    assert pp == pytest.approx(8.6)


def test_eaton_overpressure_signal() -> None:
    pp = eaton_pore_pressure_gradient(17.0, 8.6, 120.0, 100.0)
    assert pp > 8.6


def test_eaton_resistivity_normal_trend_returns_hydrostatic() -> None:
    pp = eaton_resistivity_pore_pressure_gradient(17.0, 8.6, 2.0, 2.0)
    assert pp == pytest.approx(8.6)


def test_bowers_converts_effective_stress_to_gradient_using_depth() -> None:
    stress_psi = bowers_effective_stress_psi(6000.0, 5000.0, 10.0, 1.0)
    assert stress_psi == pytest.approx(100.0)
    pp_gradient = bowers_loading_pore_pressure_gradient(17.0, 10_000.0, 6000.0, 5000.0, 10.0, 1.0)
    assert pp_gradient == pytest.approx(17.0 - 100.0 / 520.0)


def test_fracture_gradient_and_drilling_window() -> None:
    pp = 10.0
    fg = eaton_fracture_gradient(17.0, pp, 0.25)
    assert fg > pp
    window = drilling_window(pp, fg)
    assert window["min_mw_ppg"] == pytest.approx(10.2)
    assert window["max_mw_ppg"] < fg
    assert window["is_open"] is True


def test_closed_drilling_window() -> None:
    window = drilling_window(10.0, 10.3, 0.2, 0.2)
    assert window["window_ppg"] == 0.0
    assert window["is_open"] is False
