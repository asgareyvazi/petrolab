import numpy as np
import pandas as pd
import pytest

from petrolab.core.geomech.ppfg_profile import (
    build_ppfg_profile,
    calibrate_eaton_exponent,
    calibrate_poisson_ratio_from_lot,
    normal_compaction_trend,
    overburden_gradient_from_surface,
    recommend_casing_seats,
)
from petrolab.io.dataset import export_dataframe, load_dataset


def test_overburden_constant_density_from_surface():
    obg = overburden_gradient_from_surface([1000.0, 2000.0, 3000.0], [19.0, 19.0, 19.0])
    assert np.allclose(obg, 19.0)


def test_overburden_offshore_water_column():
    # 1000 ft seawater 8.55 ppg + 1000 ft sediment 19 ppg -> (8550+19000)/2000
    obg = overburden_gradient_from_surface([2000.0, 2100.0], [19.0, 19.0], water_depth_ft=1000.0)
    assert obg[0] == pytest.approx(13.775, abs=1e-9)


def test_normal_profile_is_hydrostatic():
    depth = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    density = np.full(4, 19.0)
    nct = normal_compaction_trend(depth, 130.0, -0.005)
    profile = build_ppfg_profile(depth, density, nct, nct)
    assert np.allclose(profile.overburden_ppg, 19.0)
    assert np.allclose(profile.pore_pressure_ppg, 8.6)
    # K = 0.25/0.75 -> FG = (19-8.6)/3 + 8.6
    assert np.allclose(profile.fracture_gradient_ppg, 8.6 + 10.4 / 3)


def test_overpressure_and_calibration():
    depth = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    density = np.full(4, 19.0)
    nct = normal_compaction_trend(depth, 130.0, -0.005)
    observed = nct * np.array([1.0, 1.05, 1.1, 1.2])
    profile = build_ppfg_profile(depth, density, observed, nct, eaton_exponent=3.2)
    assert profile.pore_pressure_ppg[-1] == pytest.approx(19.0 - 10.4 / 1.2**3.2, abs=1e-9)
    fitted = calibrate_eaton_exponent(
        depth, profile.overburden_ppg, 8.6, observed, nct, [(4000, profile.pore_pressure_ppg[-1])]
    )
    assert fitted == pytest.approx(3.2, abs=0.01)


def test_lot_calibration_roundtrip():
    assert calibrate_poisson_ratio_from_lot(18.0, 12.0, 14.0) == pytest.approx(0.25)


def test_casing_seats_and_validation():
    depth = np.array([1000.0, 2000.0, 3000.0])
    nct = np.array([120.0, 110.0, 100.0])
    profile = build_ppfg_profile(depth, np.full(3, 19.0), nct * 1.5, nct, kick_margin_ppg=2.0, loss_margin_ppg=2.0)
    assert recommend_casing_seats(profile, min_spacing_ft=500.0) == [1000.0, 2000.0]
    with pytest.raises(ValueError):
        build_ppfg_profile([2, 1], [19, 19], [100, 100], [90, 90])


def test_dataset_csv_roundtrip(tmp_path):
    expected = pd.DataFrame({"DEPTH": [1.0, 2.0], "GR": [50.0, 60.0]})
    path = tmp_path / "data.csv"
    export_dataframe(expected, path)
    pd.testing.assert_frame_equal(load_dataset(path), expected)
