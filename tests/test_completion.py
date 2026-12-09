import numpy as np
import pandas as pd
import pytest
from petrolab.core.geomech.ppfg_profile import (
    build_ppfg_profile, calibrate_eaton_exponent,
    calibrate_poisson_ratio_from_lot, normal_compaction_trend,
    recommend_casing_seats,
)
from petrolab.io.dataset import export_dataframe, load_dataset


def test_normal_profile_is_hydrostatic():
    depth=np.array([1000.,2000.,3000.,4000.]); density=np.full(4,19.0)
    nct=normal_compaction_trend(depth,130.,-0.005)
    profile=build_ppfg_profile(depth,density,nct,nct)
    assert np.allclose(profile.pore_pressure_ppg,8.6)
    assert np.all(profile.fracture_gradient_ppg > profile.pore_pressure_ppg)


def test_overpressure_and_calibration():
    depth=np.array([1000.,2000.,3000.,4000.]); density=np.full(4,19.0)
    nct=normal_compaction_trend(depth,130.,-0.005); observed=nct*np.array([1,1.05,1.1,1.2])
    profile=build_ppfg_profile(depth,density,observed,nct,eaton_exponent=3.2)
    fitted=calibrate_eaton_exponent(depth,profile.overburden_ppg,8.6,observed,nct,[(4000,profile.pore_pressure_ppg[-1])])
    assert fitted == pytest.approx(3.2,abs=.01)


def test_lot_calibration_roundtrip():
    nu=calibrate_poisson_ratio_from_lot(18.,12.,14.)
    assert nu == pytest.approx(.25)


def test_casing_seats_and_validation():
    depth=np.array([1000.,2000.,3000.]); nct=np.array([120.,110.,100.])
    profile=build_ppfg_profile(depth,np.full(3,19.),nct*1.5,nct,kick_margin_ppg=2.,loss_margin_ppg=2.)
    assert recommend_casing_seats(profile,min_spacing_ft=500.)
    with pytest.raises(ValueError): build_ppfg_profile([2,1],[19,19],[100,100],[90,90])


def test_dataset_csv_roundtrip(tmp_path):
    expected=pd.DataFrame({"DEPTH":[1.,2.],"GR":[50.,60.]})
    path=tmp_path/"data.csv"; export_dataframe(expected,path); actual=load_dataset(path)
    pd.testing.assert_frame_equal(actual,expected)
