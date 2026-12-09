"""Main PetroLab desktop window."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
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
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from petrolab.core.capillary.micp import (
    convert_lab_pc_to_reservoir_pc,
    height_above_free_water_level,
    pore_throat_radius_um,
)
from petrolab.core.geomech.ppfg import drilling_window, eaton_fracture_gradient, eaton_pore_pressure_gradient
from petrolab.core.petrophysics.archie import archie_sw, formation_factor
from petrolab.core.petrophysics.brittleness import dynamic_moduli, rickman_index
from petrolab.core.petrophysics.flow_units import (
    flow_zone_indicator,
    lorenz_coefficient,
    reservoir_quality_index,
    winland_r35,
)
from petrolab.core.petrophysics.gr_facies import classify_motif
from petrolab.core.petrophysics.permeability import coates, timur, tixier
from petrolab.core.petrophysics.porosity import MATRIX_DENSITIES_G_CC, density_porosity
from petrolab.core.petrophysics.rw import rw75_from_salinity, rw_at_temperature, salinity_from_rw75
from petrolab.core.petrophysics.toc import delta_log_r, toc_passey, toc_schmoker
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
    """Base class for small calculator pages."""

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


class PermeabilityPage(CalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "Permeability from Logs",
            "Timur, Tixier, and Coates empirical estimates from porosity and irreducible Sw.",
        )
        self.phi = NumberInput(0.20, minimum=0.001, maximum=0.5, decimals=4, step=0.01)
        self.swi = NumberInput(0.25, minimum=0.001, maximum=0.999, decimals=4, step=0.01)
        self.fluid = QComboBox()
        self.fluid.addItems(["oil", "gas"])
        self.form.addRow("Porosity", self.phi)
        self.form.addRow("Irreducible Sw", self.swi)
        self.form.addRow("Tixier fluid", self.fluid)
        self.calculate()

    def calculate(self) -> None:
        try:
            k_timur = timur(self.phi.value(), self.swi.value())
            k_tixier = tixier(self.phi.value(), self.swi.value(), fluid=self.fluid.currentText())
            k_coates = coates(self.phi.value(), self.swi.value())
            self.set_result([
                f"Timur k: {k_timur:,.2f} mD",
                f"Tixier k ({self.fluid.currentText()}): {k_tixier:,.2f} mD",
                f"Coates k: {k_coates:,.2f} mD",
                "Note: calibrate against core plugs before using these for reserves work.",
            ])
        except ValueError as exc:
            self.set_result([f"Error: {exc}"])


class MicpSaturationHeightPage(CalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "MICP Saturation-Height",
            "Converts lab mercury-air Pc to reservoir Pc, then to height above free water level.",
        )
        self.pc_lab = NumberInput(100.0, minimum=0.01, maximum=100_000.0, decimals=2, step=10, suffix="psi")
        self.ift_res = NumberInput(30.0, minimum=0.1, maximum=500.0, decimals=2, step=1, suffix="mN/m")
        self.theta_res = NumberInput(0.0, minimum=0.0, maximum=89.0, decimals=1, step=1, suffix="deg")
        self.rho_water = NumberInput(9.0, minimum=1.0, maximum=20.0, decimals=3, step=0.1, suffix="ppg")
        self.rho_hc = NumberInput(6.5, minimum=0.1, maximum=19.9, decimals=3, step=0.1, suffix="ppg")
        self.form.addRow("Lab Pc (mercury-air)", self.pc_lab)
        self.form.addRow("Reservoir IFT", self.ift_res)
        self.form.addRow("Reservoir contact angle", self.theta_res)
        self.form.addRow("Water density", self.rho_water)
        self.form.addRow("Hydrocarbon density", self.rho_hc)
        self.calculate()

    def calculate(self) -> None:
        try:
            pc_res = convert_lab_pc_to_reservoir_pc(self.pc_lab.value(), self.ift_res.value(), self.theta_res.value())
            height = height_above_free_water_level(pc_res, self.rho_water.value(), self.rho_hc.value())
            radius = pore_throat_radius_um(self.pc_lab.value())
            self.set_result([
                f"Reservoir Pc: {pc_res:.3f} psi",
                f"Height above FWL: {height:.2f} ft",
                f"Pore throat radius (lab Pc): {radius:.4f} um",
            ])
        except ValueError as exc:
            self.set_result([f"Error: {exc}"])


class TocPage(CalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "TOC from Delta-log-R",
            "Passey Delta-log-R and density-based TOC screening.",
        )
        self.rt = NumberInput(20.0, minimum=0.01, maximum=10_000.0, decimals=3, step=1, suffix="ohm-m")
        self.rt_base = NumberInput(5.0, minimum=0.01, maximum=10_000.0, decimals=3, step=1, suffix="ohm-m")
        self.dt = NumberInput(90.0, minimum=1.0, maximum=300.0, decimals=2, step=1, suffix="us/ft")
        self.dt_base = NumberInput(70.0, minimum=1.0, maximum=300.0, decimals=2, step=1, suffix="us/ft")
        self.lom = NumberInput(10.0, minimum=6.0, maximum=16.0, decimals=2, step=0.5)
        self.rho_bulk = NumberInput(2.45, minimum=1.5, maximum=3.2, decimals=3, step=0.01, suffix="g/cc")
        self.form.addRow("Rt", self.rt)
        self.form.addRow("Rt baseline (non-source)", self.rt_base)
        self.form.addRow("DT", self.dt)
        self.form.addRow("DT baseline (non-source)", self.dt_base)
        self.form.addRow("LOM", self.lom)
        self.form.addRow("Bulk density (Schmoker)", self.rho_bulk)
        self.calculate()

    def calculate(self) -> None:
        try:
            dlr = delta_log_r(self.rt.value(), self.rt_base.value(), self.dt.value(), self.dt_base.value())
            toc = toc_passey(dlr, self.lom.value())
            toc_density = toc_schmoker(self.rho_bulk.value())
            self.set_result([
                f"Delta-log-R: {dlr:.4f}",
                f"TOC (Passey): {toc:.2f} wt%",
                f"TOC (Schmoker screening): {toc_density:.2f} wt%",
            ])
        except ValueError as exc:
            self.set_result([f"Error: {exc}"])


class BrittlenessPage(CalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "Shale Brittleness",
            "Dynamic Young's modulus and Poisson's ratio from sonic logs, then Rickman brittleness.",
        )
        self.vp = NumberInput(4000.0, minimum=1000.0, maximum=7000.0, decimals=1, step=50, suffix="m/s")
        self.vs = NumberInput(2300.0, minimum=500.0, maximum=4500.0, decimals=1, step=50, suffix="m/s")
        self.rho = NumberInput(2500.0, minimum=1800.0, maximum=3200.0, decimals=1, step=50, suffix="kg/m3")
        self.e_min = NumberInput(10.0, minimum=0.1, maximum=200.0, decimals=2, step=1, suffix="GPa")
        self.e_max = NumberInput(60.0, minimum=0.1, maximum=200.0, decimals=2, step=1, suffix="GPa")
        self.nu_min = NumberInput(0.15, minimum=0.01, maximum=0.49, decimals=3, step=0.01)
        self.nu_max = NumberInput(0.35, minimum=0.01, maximum=0.49, decimals=3, step=0.01)
        self.form.addRow("Vp", self.vp)
        self.form.addRow("Vs", self.vs)
        self.form.addRow("Bulk density", self.rho)
        self.form.addRow("Young's min (field)", self.e_min)
        self.form.addRow("Young's max (field)", self.e_max)
        self.form.addRow("Poisson min (field)", self.nu_min)
        self.form.addRow("Poisson max (field)", self.nu_max)
        self.calculate()

    def calculate(self) -> None:
        try:
            e_gpa, nu = dynamic_moduli(self.vp.value(), self.vs.value(), self.rho.value())
            bi = rickman_index(e_gpa, nu, self.e_min.value(), self.e_max.value(), self.nu_min.value(), self.nu_max.value())
            self.set_result([
                f"Dynamic Young's modulus: {e_gpa:.2f} GPa",
                f"Dynamic Poisson's ratio: {nu:.4f}",
                f"Rickman brittleness index: {bi:.3f}",
            ])
        except ValueError as exc:
            self.set_result([f"Error: {exc}"])


class FlowUnitsPage(CalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "Flow Units",
            "Winland R35 pore-throat radius and RQI/FZI from a single porosity-permeability pair, "
            "plus the Lorenz heterogeneity coefficient from a pasted k,h[,phi] table.",
        )
        self.k = NumberInput(100.0, minimum=0.001, maximum=100_000.0, decimals=3, step=10, suffix="mD")
        self.phi = NumberInput(0.20, minimum=0.001, maximum=0.5, decimals=4, step=0.01)
        self.form.addRow("Permeability", self.k)
        self.form.addRow("Porosity", self.phi)
        self.table = QPlainTextEdit()
        self.table.setPlaceholderText("k_mD, h_ft, phi_frac (one sample per line; phi column optional)\n100, 5, 0.22\n5, 8, 0.12")
        self.table.setMaximumHeight(120)
        self.form.addRow("Layer table (Lorenz)", self.table)
        self.calculate()

    def _parse_table(self) -> tuple[list[float], list[float], list[float] | None]:
        ks: list[float] = []
        hs: list[float] = []
        phis: list[float] = []
        has_phi = True
        for line in self.table.toPlainText().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                raise ValueError(f"line needs at least k,h: {line!r}")
            ks.append(float(parts[0]))
            hs.append(float(parts[1]))
            if len(parts) >= 3:
                phis.append(float(parts[2]))
            else:
                has_phi = False
        return ks, hs, (phis if has_phi and phis else None)

    def calculate(self) -> None:
        lines: list[str] = []
        try:
            r35 = winland_r35(self.k.value(), self.phi.value())
            rqi = reservoir_quality_index(self.k.value(), self.phi.value())
            fzi = flow_zone_indicator(self.k.value(), self.phi.value())
            lines += [
                f"Winland R35: {r35:.3f} um",
                f"RQI: {rqi:.4f} um",
                f"FZI: {fzi:.4f} um",
            ]
        except ValueError as exc:
            lines.append(f"Single-sample error: {exc}")

        if self.table.toPlainText().strip():
            try:
                ks, hs, phis = self._parse_table()
                lc = lorenz_coefficient(ks, hs, phis)
                lines.append(f"Lorenz coefficient ({len(ks)} layers): {lc:.4f}")
            except ValueError as exc:
                lines.append(f"Lorenz error: {exc}")

        self.set_result(lines)


class GrMotifPage(CalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "GR Motifs / Facies",
            "Classifies a pasted GR segment into a cylindrical, bell, funnel, serrated, or "
            "symmetrical motif using a linear trend and roughness heuristic.",
        )
        self.table = QPlainTextEdit()
        self.table.setPlaceholderText("depth, GR (one sample per line, depth increasing)\n4000, 42\n4001, 48\n4002, 55")
        self.table.setMinimumHeight(180)
        self.form.addRow("Depth/GR pairs", self.table)
        self.calculate()

    def calculate(self) -> None:
        text = self.table.toPlainText().strip()
        if not text:
            self.set_result(["Paste at least 3 depth,GR rows to classify a motif."])
            return
        try:
            depths: list[float] = []
            gr: list[float] = []
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) != 2:
                    raise ValueError(f"expected 'depth, GR' per line, got {line!r}")
                depths.append(float(parts[0]))
                gr.append(float(parts[1]))
            result = classify_motif(np.array(depths), np.array(gr))
            self.set_result([
                f"Motif: {result.name}",
                f"Trend slope: {result.slope_api_per_ft:.4f} API/ft",
                f"Trend R2: {result.trend_r2:.3f}",
                f"Roughness (std): {result.roughness:.2f} API",
                f"Mean GR: {result.mean_api:.2f} API",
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
        self.setWindowTitle("PetroLab v0.2")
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
            QPlainTextEdit { font-family: Consolas, monospace; }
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
        self._tab("Permeability", PermeabilityPage)
        self._tab("MICP S-H", MicpSaturationHeightPage)
        self._tab("TOC Delta-log-R", TocPage)
        self._tab("Brittleness", BrittlenessPage)
        self._tab("Flow Units", FlowUnitsPage)
        self._tab("GR Motifs / Facies", GrMotifPage)
        self._tab("PPFG", PPFGPage)

        placeholders = [
            ("Log Plots + Trajectory", "Minimum-curvature trajectory core is implemented; log plotting comes next."),
            ("AVO", "Shuey two-term and Ricker wavelet helpers are implemented in core; plot UI comes next."),
            ("MICP RelPerm", "Purcell/Burdine workflow planned."),
            ("MICP GEV", "Batch GEV fitting planned."),
            ("NMR T2", "T2 spectrum simulator and inversion planned."),
            ("Multimineral", "Constrained weighted least-squares solver planned."),
        ]
        for title, note in placeholders:
            self._tab(title, lambda title=title, note=note: PlaceholderPage(title, note))
