import numpy as np
import pytest

from petrolab.core.capillary.gev import fit_gev, gev_cdf, gev_quantile
from petrolab.core.capillary.relperm import (
    burdine_relative_permeability,
    purcell_relative_permeability,
)
from petrolab.core.geophysics.avo import (
    acoustic_impedance,
    aki_richards,
    angle_sweep,
    reflection_coefficients_from_ai,
    ricker_wavelet,
    synthetic_trace,
    zoeppritz_pp,
)
from petrolab.core.petrophysics.nmr import invert_echo_train, synthesize_echo_train
from petrolab.core.solvers.multimineral import solve_multimineral


def test_zoeppritz_zero_angle_matches_acoustic_impedance() -> None:
    vp1, vs1, rho1 = 3000.0, 1700.0, 2.30
    vp2, vs2, rho2 = 3300.0, 1800.0, 2.40
    expected = (vp2 * rho2 - vp1 * rho1) / (vp2 * rho2 + vp1 * rho1)
    assert zoeppritz_pp(vp1, vs1, rho1, vp2, vs2, rho2, 0.0) == pytest.approx(expected)


def test_angle_sweep_returns_three_curves() -> None:
    response = angle_sweep(3000.0, 1700.0, 2.30, 3300.0, 1800.0, 2.40, 20.0, 5.0)
    assert response.angles_deg.tolist() == pytest.approx([0, 5, 10, 15, 20])
    assert response.zoeppritz_pp.shape == response.shuey_two_term.shape == response.aki_richards.shape
    assert aki_richards(3000.0, 1700.0, 2.30, 3300.0, 1800.0, 2.40, 0.0) == pytest.approx(
        response.shuey_two_term[0]
    )


def test_synthetic_trace_helpers() -> None:
    ai = acoustic_impedance(np.array([3000.0, 3200.0, 3100.0]), np.array([2.2, 2.25, 2.3]))
    refl = reflection_coefficients_from_ai(ai)
    wav = ricker_wavelet(25.0, np.linspace(-0.02, 0.02, 9))
    trace = synthetic_trace(refl, wav)
    assert refl.shape == (2,)
    assert trace.shape == refl.shape
    assert np.isfinite(trace).all()


def test_purcell_and_burdine_relperm_are_bounded_and_monotonic() -> None:
    sw = np.linspace(0.2, 0.8, 7)
    pc = np.array([200.0, 160.0, 120.0, 90.0, 70.0, 55.0, 45.0])
    purcell = purcell_relative_permeability(sw, pc, swc=0.2, sor=0.2)
    burdine = burdine_relative_permeability(sw, pc, swc=0.2, sor=0.2)
    assert np.all((0.0 <= purcell.krw) & (purcell.krw <= 1.0))
    assert np.all((0.0 <= purcell.kro) & (purcell.kro <= 1.0))
    assert np.all(np.diff(purcell.krw) >= -1e-12)
    assert np.all(np.diff(purcell.kro) <= 1e-12)
    assert burdine.krw[0] == pytest.approx(0.0)
    assert burdine.kro[-1] == pytest.approx(0.0)


def test_gev_fit_and_quantiles_are_consistent() -> None:
    data = np.array([4.2, 4.8, 5.1, 5.4, 5.9, 6.2, 6.8, 7.1, 7.4, 8.0, 8.8, 9.3])
    fit = fit_gev(data)
    assert fit.sample_count == data.size
    assert fit.scale > 0
    q50 = float(gev_quantile(0.5, fit))
    assert 0.0 < float(gev_cdf(q50, fit)) < 1.0
    assert float(gev_cdf(q50, fit)) == pytest.approx(0.5, abs=1e-6)


def test_nmr_inversion_recovers_two_discrete_components() -> None:
    t2 = np.array([10.0, 100.0])
    true_amp = np.array([0.08, 0.12])
    echo_times = np.array([10.0, 20.0, 40.0, 80.0, 160.0])
    echo = synthesize_echo_train(t2, true_amp, echo_times)
    result = invert_echo_train(t2, echo_times, echo)
    assert result.porosity == pytest.approx(true_amp.sum(), abs=1e-8)
    assert result.amplitudes == pytest.approx(true_amp, abs=1e-8)


def test_multimineral_solver_recovers_known_fractions() -> None:
    matrix = np.array(
        [
            [2.65, 2.71, 1.05],   # density response
            [55.0, 47.0, 189.0],  # neutron-like response
        ]
    )
    expected = np.array([0.40, 0.40, 0.20])
    observed = matrix @ expected
    result = solve_multimineral(matrix, observed, ["quartz", "calcite", "fluid"])
    assert result.success
    assert result.rmse < 1e-6
    assert result.fractions["quartz"] == pytest.approx(0.40, abs=1e-5)
    assert result.fractions["calcite"] == pytest.approx(0.40, abs=1e-5)
    assert result.fractions["fluid"] == pytest.approx(0.20, abs=1e-5)
