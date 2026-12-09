"""Main PetroLab desktop window."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from petrolab.core.geomech.ppfg import drilling_window, eaton_fracture_gradient, eaton_pore_pressure_gradient
from petrolab.core.petrophysics.archie import archie_sw, formation_factor
from petrolab.core.petrophysics.porosity import MATRIX_DENSITIES_G_CC, density_porosity
from petrolab.core.petrophysics.rw import rw75_from_salinity, rw_at_temperature, salinity_from_rw75
from petrolab.core.petrophysics.vsh import all_models, gr_index
from petrolab.io.tabular import read_table


class NumberInput(QDoubleSpinBox):
    """A double-spinbox with engineering-friendly defaults."""

    def __init__(
        self,
        value: float,
        minimum: float = -1_000_000.0,
        maximum: float = 1_000_000.0,
        decimals: int = 4,
        step: float = 0.1,
        suffix: str = "",
    ) -> None:
        super().__init__()
        self.setDecimals(decimals)
        self.setRange(minimum, maximum)
        self.setSingleStep(step)
        self.setValue(value)
        self.setKeyboardTracking(False)
        if suffix:
            self.setSuffix(f" {suffix}")


def wrapped(widget: QWidget) -> QScrollArea:
    """Put a widget in a scroll area."""
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(widget)
    return scroll


class CalculatorPage(QWidget):
    """Base class for small Phase 1 calculator pages."""

    def __init__(self, title: str, description: str) -> None:
        super().__init__()
        self.result = QTextEdit()
        self.result.setReadOnly(True)
        self.result.setMinimumHeight(160)
        self.form = QFormLayout()
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        title_label = QLabel(title)
        title_label.setObjectName("PageTitle")
        title_label.setWordWrap(True)
        description_label = QLabel(description)
        description_label.setWordWrap(True)
        description_label.setObjectName("Muted")

        button = QPushButton("Calculate")
        button.clicked.connect(self.calculate)

        layout = QVBoxLayout(self)
        layout.addWidget(title_label)
        layout.addWidget(description_label)
        layout.addSpacing(8)
        layout.addLayout(self.form)
        layout.addWidget(button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(QLabel("Results"))
        layout.addWidget(self.result)
        layout.addStretch(1)

    def set_result(self, lines: list[str]) -> None:
        self.result.setPlainText("\n".join(lines))

    def calculate(self) -> None:  # pragma: no cover - overridden in subclasses
        raise NotImplementedError


class ShaleVolumePage(CalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "Shale Volume from Gamma Ray",
            "Calculates GR index and common Vsh corrections. Inputs are API units.",
        )
        self.gr = NumberInput(80.0, suffix="API")
        self.gr_clean = NumberInput(40.0, suffix="API")
        self.gr_shale = NumberInput(140.0, suffix="API")
        self.form.addRow("GR", self.gr)
        self.form.addRow("Clean GR", self.gr_clean)
        self.form.addRow("Shale GR", self.gr_shale)
        self.calculate()

    def calculate(self) -> None:
        try:
            index = gr_index(self.gr.value(), self.gr_clean.value(), self.gr_shale.value())
            models = all_models(index)
            self.set_result([f"GR index: {index:.4f}"] + [f"{name}: {value:.4f}" for name, value in models.items()])
        except ValueError as exc:
            self.set_result([f"Error: {exc}"])


class DensityPorosityPage(CalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "Density Porosity",
            "Calculates density porosity from bulk, matrix, and fluid density.",
        )
        self.rho_bulk = NumberInput(2.40, minimum=0.1, maximum=4.0, decimals=3, step=0.01, suffix="g/cc")
        self.rho_fluid = NumberInput(1.00, minimum=0.1, maximum=2.0, decimals=3, step=0.01, suffix="g/cc")
        self.matrix = QComboBox()
        self.matrix.addItems(MATRIX_DENSITIES_G_CC)
        self.form.addRow("Bulk density", self.rho_bulk)
        self.form.addRow("Matrix", self.matrix)
        self.form.addRow("Fluid density", self.rho_fluid)
        self.calculate()

    def calculate(self) -> None:
        try:
            rho_matrix = MATRIX_DENSITIES_G_CC[self.matrix.currentText()]
            phi = density_porosity(self.rho_bulk.value(), rho_matrix, self.rho_fluid.value())
            self.set_result([f"Matrix density: {rho_matrix:.3f} g/cc", f"Porosity: {phi:.4f} frac", f"Porosity: {phi * 100:.2f} %"])
        except ValueError as exc:
            self.set_result([f"Error: {exc}"])


class RwPage(CalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "Rw, Salinity, and Temperature Correction",
            "Uses the Bateman-Konen style salinity relation and Arps temperature correction.",
        )
        self.salinity = NumberInput(30_000.0, minimum=1.0, maximum=400_000.0, decimals=0, step=1000, suffix="ppm")
        self.temperature = NumberInput(180.0, minimum=0.0, maximum=500.0, decimals=1, step=5, suffix="°F")
        self.rw75_inverse = NumberInput(0.206, minimum=0.0124, maximum=20.0, decimals=4, step=0.01, suffix="ohm-m")
        self.form.addRow("NaCl salinity", self.salinity)
        self.form.addRow("Reservoir temperature", self.temperature)
        self.form.addRow("Rw75 for inverse salinity", self.rw75_inverse)
        self.calculate()

    def calculate(self) -> None:
        try:
            rw75 = rw75_from_salinity(self.salinity.value())
            rw_temp = rw_at_temperature(rw75, self.temperature.value())
            salinity_back = salinity_from_rw75(self.rw75_inverse.value())
            self.set_result([
                f"Rw @ 75°F: {rw75:.4f} ohm-m",
                f"Rw @ {self.temperature.value():.1f}°F: {rw_temp:.4f} ohm-m",
                f"Salinity from inverse Rw75: {salinity_back:,.0f} ppm",
            ])
        except ValueError as exc:
            self.set_result([f"Error: {exc}"])


class ArchiePage(CalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "Archie Water Saturation",
            "Calculates formation factor and Archie Sw. Works for clean formations only.",
        )
        self.rw = NumberInput(0.05, minimum=0.0001, maximum=100.0, decimals=4, step=0.01, suffix="ohm-m")
        self.rt = NumberInput(20.0, minimum=0.0001, maximum=10_000.0, decimals=4, step=1, suffix="ohm-m")
        self.phi = NumberInput(0.22, minimum=0.0001, maximum=0.9999, decimals=4, step=0.01)
        self.a = NumberInput(1.0, minimum=0.0001, maximum=10, decimals=4, step=0.1)
        self.m = NumberInput(2.0, minimum=0.0001, maximum=10, decimals=4, step=0.1)
        self.n = NumberInput(2.0, minimum=0.0001, maximum=10, decimals=4, step=0.1)
        self.form.addRow("Rw", self.rw)
        self.form.addRow("Rt", self.rt)
        self.form.addRow("Porosity", self.phi)
        self.form.addRow("a", self.a)
        self.form.addRow("m", self.m)
        self.form.addRow("n", self.n)
        self.calculate()

    def calculate(self) -> None:
        try:
            factor = formation_factor(self.phi.value(), self.a.value(), self.m.value())
            sw = archie_sw(self.rw.value(), self.rt.value(), self.phi.value(), self.a.value(), self.m.value(), self.n.value())
            self.set_result([f"Formation factor: {factor:.3f}", f"Water saturation: {sw:.4f} frac", f"Water saturation: {sw * 100:.2f} %"])
        except ValueError as exc:
            self.set_result([f"Error: {exc}"])


class PPFGPage(CalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "PPFG Quick Check",
            "Single-depth Eaton sonic PP, Eaton fracture gradient, and drilling-window check.",
        )
        self.obg = NumberInput(17.0, minimum=0.1, maximum=30.0, decimals=3, step=0.1, suffix="ppg")
        self.hydro = NumberInput(8.6, minimum=0.1, maximum=20.0, decimals=3, step=0.1, suffix="ppg")
        self.dt_obs = NumberInput(120.0, minimum=1.0, maximum=300.0, decimals=2, step=1, suffix="us/ft")
        self.dt_normal = NumberInput(100.0, minimum=1.0, maximum=300.0, decimals=2, step=1, suffix="us/ft")
        self.exponent = NumberInput(3.0, minimum=0.1, maximum=10.0, decimals=3, step=0.1)
        self.poisson = NumberInput(0.25, minimum=0.001, maximum=0.499, decimals=3, step=0.01)
        self.form.addRow("Overburden gradient", self.obg)
        self.form.addRow("Hydrostatic gradient", self.hydro)
        self.form.addRow("Observed sonic", self.dt_obs)
        self.form.addRow("Normal sonic", self.dt_normal)
        self.form.addRow("Eaton exponent", self.exponent)
        self.form.addRow("Poisson ratio", self.poisson)
        self.calculate()

    def calculate(self) -> None:
        try:
            pp = eaton_pore_pressure_gradient(
                self.obg.value(), self.hydro.value(), self.dt_obs.value(), self.dt_normal.value(), self.exponent.value()
            )
            fg = eaton_fracture_gradient(self.obg.value(), pp, self.poisson.value())
            window = drilling_window(pp, fg)
            self.set_result([
                f"Pore pressure gradient: {pp:.3f} ppg",
                f"Fracture gradient: {fg:.3f} ppg",
                f"Minimum mud weight: {window['min_mw_ppg']:.3f} ppg",
                f"Maximum mud weight: {window['max_mw_ppg']:.3f} ppg",
                f"Usable window: {window['window_ppg']:.3f} ppg",
                f"Window open: {window['is_open']}",
            ])
        except ValueError as exc:
            self.set_result([f"Error: {exc}"])


class PlaceholderPage(QWidget):
    def __init__(self, title: str, note: str) -> None:
        super().__init__()
        title_label = QLabel(title)
        title_label.setObjectName("PageTitle")
        title_label.setWordWrap(True)
        note_label = QLabel(note)
        note_label.setWordWrap(True)
        note_label.setObjectName("Muted")
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        inner = QVBoxLayout(frame)
        inner.addWidget(QLabel("Status: calculation core is present or planned; full UI arrives in the next phase."))
        inner.addWidget(QLabel("Rule: formulas must stay in petrolab.core, not in UI widgets."))
        layout = QVBoxLayout(self)
        layout.addWidget(title_label)
        layout.addWidget(note_label)
        layout.addWidget(frame)
        layout.addStretch(1)


class DataImportPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.preview = QTextEdit()
        self.preview.setReadOnly(True)
        open_button = QPushButton("Open CSV/Excel")
        open_button.clicked.connect(self.open_file)
        layout = QVBoxLayout(self)
        title = QLabel("Data Import")
        title.setObjectName("PageTitle")
        layout.addWidget(title)
        layout.addWidget(QLabel("Preview CSV or Excel files. LAS support is available in petrolab.io.las_reader."))
        layout.addWidget(open_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.preview)

    def open_file(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self,
            "Open data file",
            "",
            "Data files (*.csv *.xlsx *.xlsm *.xls);;All files (*.*)",
        )
        if not path:
            return
        try:
            df = read_table(path)
            self.preview.setPlainText(df.head(20).to_string())
        except Exception as exc:  # pragma: no cover - defensive UI boundary
            QMessageBox.critical(self, "Could not open file", str(exc))


class MainWindow(QMainWindow):
    """Top-level desktop application window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PetroLab v0.1")
        self.resize(1280, 820)
        self._setup_menu()
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.setCentralWidget(self.tabs)
        self._add_pages()
        self.setStyleSheet(
            """
            QLabel#PageTitle { font-size: 22px; font-weight: 700; margin-bottom: 4px; }
            QLabel#Muted { color: #5f6368; }
            QTextEdit { font-family: Consolas, monospace; }
            QPushButton { padding: 6px 14px; }
            """
        )

    def _setup_menu(self) -> None:
        file_menu = self.menuBar().addMenu("File")
        quit_action = QAction("Exit", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        help_menu = self.menuBar().addMenu("Help")
        about_action = QAction("About", self)
        about_action.triggered.connect(self._about)
        help_menu.addAction(about_action)

    def _about(self) -> None:
        QMessageBox.information(
            self,
            "About PetroLab",
            "PetroLab is an independent engineering toolbox. All formulas live in petrolab.core.",
        )

    def _tab(self, name: str, factory: Callable[[], QWidget]) -> None:
        self.tabs.addTab(wrapped(factory()), name)

    def _add_pages(self) -> None:
        self._tab("Data Import", DataImportPage)
        self._tab("Shale Volume", ShaleVolumePage)
        self._tab("Density Porosity", DensityPorosityPage)
        self._tab("Rw / Salinity", RwPage)
        self._tab("Archie Sw", ArchiePage)
        self._tab("PPFG", PPFGPage)

        placeholders = [
            ("Permeability", "Timur, Tixier, and Coates estimators are implemented in core; full plotting UI follows."),
            ("MICP S-H", "Reservoir Pc conversion, FWL height, and pore-throat radius helpers are implemented."),
            ("TOC Delta-log-R", "Passey and density-screening helpers are implemented in core."),
            ("Brittleness", "Dynamic moduli and Rickman brittleness helpers are implemented in core."),
            ("Log Plots + Trajectory", "Minimum-curvature trajectory core is implemented; log plotting comes next."),
            ("AVO", "Shuey two-term and Ricker wavelet helpers are implemented."),
            ("GR Motifs / Facies", "Planned for the next interpretation phase."),
            ("Flow Units", "Winland/Lorenz workflow planned for the next petrophysics phase."),
            ("MICP RelPerm", "Purcell/Burdine workflow planned."),
            ("MICP GEV", "Batch GEV fitting planned."),
            ("NMR T2", "T2 spectrum simulator and inversion planned."),
            ("Multimineral", "Constrained weighted least-squares solver planned."),
        ]
        for title, note in placeholders:
            self._tab(title, lambda title=title, note=note: PlaceholderPage(title, note))
