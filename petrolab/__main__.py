"""Entry point for `python -m petrolab`."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from petrolab.ui.main_window_v03 import MainWindow


def main() -> None:
    """Start the PetroLab desktop application."""
    app = QApplication(sys.argv)
    app.setApplicationName("PetroLab")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
