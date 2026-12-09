"""PetroLab v0.3 window extension.

This module keeps the large phase-0/1/2 MainWindow intact and replaces the
remaining placeholder tabs with phase-3 calculation pages.
"""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from petrolab.ui.main_window import MainWindow as BaseMainWindow
from petrolab.ui.main_window import wrapped
from petrolab.ui.phase3_pages import (
    AVOPage,
    GEVPage,
    MicpRelPermPage,
    MultimineralPage,
    NMRT2Page,
    SyntheticSeismogramPage,
    TrajectoryPage,
)


class MainWindow(BaseMainWindow):
    """Desktop window with phase-3 calculators replacing placeholders."""

    PLACEHOLDERS = {
        "Log Plots + Trajectory",
        "AVO",
        "MICP RelPerm",
        "MICP GEV",
        "NMR T2",
        "Multimineral",
    }

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PetroLab v0.3")
        self._replace_phase3_placeholders()

    def _add_wrapped_tab(self, name: str, page: QWidget) -> None:
        self.tabs.addTab(wrapped(page), name)

    def _replace_phase3_placeholders(self) -> None:
        for index in range(self.tabs.count() - 1, -1, -1):
            if self.tabs.tabText(index) in self.PLACEHOLDERS:
                self.tabs.removeTab(index)

        self._add_wrapped_tab("Log Plots + Trajectory", TrajectoryPage())
        self._add_wrapped_tab("AVO", AVOPage())
        self._add_wrapped_tab("Synthetic Seismogram", SyntheticSeismogramPage())
        self._add_wrapped_tab("MICP RelPerm", MicpRelPermPage())
        self._add_wrapped_tab("MICP GEV", GEVPage())
        self._add_wrapped_tab("NMR T2", NMRT2Page())
        self._add_wrapped_tab("Multimineral", MultimineralPage())
