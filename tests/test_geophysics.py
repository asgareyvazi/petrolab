import numpy as np
import pytest

from petrolab.core.geophysics.avo import ricker_wavelet, shuey_two_term


def test_shuey_zero_angle_matches_intercept() -> None:
    vp1, vs1, rho1 = 3000.0, 1700.0, 2.30
    vp2, vs2, rho2 = 3300.0, 1800.0, 2.40
    expected = 0.5 * (
        (vp2 - vp1) / (0.5 * (vp1 + vp2)) + (rho2 - rho1) / (0.5 * (rho1 + rho2))
    )
    assert shuey_two_term(vp1, vs1, rho1, vp2, vs2, rho2, 0.0) == pytest.approx(expected)


def test_ricker_wavelet_peak_at_zero() -> None:
    time = np.array([-0.01, 0.0, 0.01])
    wavelet = ricker_wavelet(25.0, time)
    assert wavelet[1] == pytest.approx(1.0)
    assert wavelet[1] > wavelet[0]
    assert wavelet[1] > wavelet[2]
