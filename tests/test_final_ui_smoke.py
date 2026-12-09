import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest
QtWidgets=pytest.importorskip("PySide6.QtWidgets")

def test_final_window_has_completed_profile_pages():
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from petrolab.ui.main_window_final import MainWindow
    window=MainWindow(); names=[window.tabs.tabText(i) for i in range(window.tabs.count())]
    assert "PPFG Profile" in names and "Log Viewer" in names
    assert "PPFG" not in names and "Log Plots + Trajectory" not in names
