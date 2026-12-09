"""Headless smoke test: every phase-3 page must build and calculate without raising."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def app():
    instance = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield instance


@pytest.mark.parametrize(
    "page_name",
    [
        "AVOPage",
        "SyntheticSeismogramPage",
        "TrajectoryPage",
        "MicpRelPermPage",
        "GEVPage",
        "NMRT2Page",
        "MultimineralPage",
    ],
)
def test_phase3_page_builds_and_has_no_error(app, page_name):
    from petrolab.ui import phase3_pages

    page = getattr(phase3_pages, page_name)()
    text = page.result.toPlainText()
    assert text.strip()
    assert not text.startswith("Error:"), text


def test_main_window_v03_replaces_placeholders(app):
    from petrolab.ui.main_window_v03 import MainWindow

    window = MainWindow()
    names = [window.tabs.tabText(i) for i in range(window.tabs.count())]
    for name in ("AVO", "Synthetic Seismogram", "MICP RelPerm", "MICP GEV", "NMR T2", "Multimineral"):
        assert name in names
    assert len(names) == len(set(names))
