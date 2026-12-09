"""PetroLab v1 completed desktop window."""
from __future__ import annotations
from petrolab.ui.completion_pages import LogViewerPage, PPFGProfilePage
from petrolab.ui.main_window_v03 import MainWindow as Phase3MainWindow
from petrolab.ui.main_window import wrapped

class MainWindow(Phase3MainWindow):
    def __init__(self) -> None:
        super().__init__(); self.setWindowTitle("PetroLab v1.0")
        self._replace("Log Plots + Trajectory", "Log Viewer", LogViewerPage())
        self._replace("PPFG", "PPFG Profile", PPFGProfilePage())

    def _replace(self, old: str, new: str, page) -> None:
        for index in range(self.tabs.count()):
            if self.tabs.tabText(index) == old:
                self.tabs.removeTab(index); self.tabs.insertTab(index, wrapped(page), new); return
