import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")


def test_final_window_has_all_tools():
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from petrolab.ui.main_window_final import MainWindow

    window = MainWindow()
    names = [window.tabs.tabText(i) for i in range(window.tabs.count())]
    for required in (
        "Log Viewer", "Trajectory", "PPFG Profile", "Shale Volume", "Density Porosity",
        "Rw / Salinity", "Archie Sw", "Permeability", "MICP S-H", "TOC Delta-log-R",
        "Brittleness", "Flow Units", "GR Motifs / Facies", "AVO", "Synthetic Seismogram",
        "MICP RelPerm", "MICP GEV", "NMR T2", "Multimineral",
    ):
        assert required in names, required
    assert "PPFG" not in names
    assert len(names) == len(set(names))


def test_ppfg_profile_page_calculates_without_error():
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from petrolab.ui.completion_pages import PPFGProfilePage

    page = PPFGProfilePage()
    assert page.profile is not None
    assert not page.result.text().startswith("Error"), page.result.text()
