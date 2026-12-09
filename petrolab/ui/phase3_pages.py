"""Phase-3 PetroLab desktop calculator pages."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QComboBox, QPlainTextEdit

from petrolab.core.capillary.gev import fit_gev, gev_pdf, gev_quantile
from petrolab.core.capillary.relperm import (
    brooks_corey_relative_permeability,
    burdine_relative_permeability,
    purcell_relative_permeability,
)
from petrolab.core.geomech.mincurv import SurveyStation, build_trajectory
from petrolab.core.geophysics.avo import (
    acoustic_impedance,
    angle_sweep,
    reflection_coefficients_from_ai,
    ricker_wavelet,
    synthetic_trace,
)
from petrolab.core.petrophysics.nmr import (
    invert_echo_train,
    multi_component_t2_distribution,
    synthesize_echo_train,
)
from petrolab.core.solvers.multimineral import solve_multimineral
from petrolab.ui.main_window import CalculatorPage, NumberInput


def _split_numbers(line: str) -> list[float]:
    return [float(part.strip()) for part in line.replace(";", ",").split(",") if part.strip()]


def _plot_finite(plot: pg.PlotWidget, x: np.ndarray, y: np.ndarray, *, pen: str, name: str) -> None:
    mask = np.isfinite(x) & np.isfinite(y)
    if np.any(mask):
        plot.plot(x[mask], y[mask], pen=pg.mkPen(pen, width=2), name=name)


class PlotCalculatorPage(CalculatorPage):
    """Calculator page with one pyqtgraph plot under the text result."""

    def __init__(self, title: str, description: str, plot_title: str) -> None:
        super().__init__(title, description)
        self.plot = pg.PlotWidget(title=plot_title)
        self.plot.setMinimumHeight(320)
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.addLegend()
        self.layout().insertWidget(7, self.plot)


class AVOPage(PlotCalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "AVO Response",
            "Plots exact Zoeppritz PP reflectivity against Shuey and Aki-Richards approximations.",
            "Reflection coefficient vs angle",
        )
        self.vp1 = NumberInput(3000.0, minimum=100.0, maximum=9000.0, decimals=1, step=50, suffix="m/s")
        self.vs1 = NumberInput(1700.0, minimum=50.0, maximum=6000.0, decimals=1, step=50, suffix="m/s")
        self.rho1 = NumberInput(2.30, minimum=0.5, maximum=4.0, decimals=3, step=0.01, suffix="g/cc")
        self.vp2 = NumberInput(3300.0, minimum=100.0, maximum=9000.0, decimals=1, step=50, suffix="m/s")
        self.vs2 = NumberInput(1800.0, minimum=50.0, maximum=6000.0, decimals=1, step=50, suffix="m/s")
        self.rho2 = NumberInput(2.40, minimum=0.5, maximum=4.0, decimals=3, step=0.01, suffix="g/cc")
        self.max_angle = NumberInput(40.0, minimum=1.0, maximum=80.0, decimals=1, step=5, suffix="deg")
        for label, widget in [
            ("Upper Vp", self.vp1),
            ("Upper Vs", self.vs1),
            ("Upper density", self.rho1),
            ("Lower Vp", self.vp2),
            ("Lower Vs", self.vs2),
            ("Lower density", self.rho2),
            ("Maximum angle", self.max_angle),
        ]:
            self.form.addRow(label, widget)
        self.calculate()

    def calculate(self) -> None:
        try:
            response = angle_sweep(
                self.vp1.value(),
                self.vs1.value(),
                self.rho1.value(),
                self.vp2.value(),
                self.vs2.value(),
                self.rho2.value(),
                self.max_angle.value(),
                2.0,
            )
            self.plot.clear()
            self.plot.setLabel("bottom", "Incidence angle", units="deg")
            self.plot.setLabel("left", "PP reflection coefficient")
            _plot_finite(self.plot, response.angles_deg, response.zoeppritz_pp, pen="#1f77b4", name="Zoeppritz")
            _plot_finite(self.plot, response.angles_deg, response.shuey_two_term, pen="#d62728", name="Shuey")
            _plot_finite(self.plot, response.angles_deg, response.aki_richards, pen="#2ca02c", name="Aki-Richards")
            self.set_result(
                [
                    f"Rpp(0°): {response.zoeppritz_pp[0]:.5f}",
                    f"Rpp({self.max_angle.value():.0f}°) exact: {response.zoeppritz_pp[-1]:.5f}",
                    f"Shuey gradient estimate: {response.shuey_two_term[-1] - response.shuey_two_term[0]:.5f}",
                    "NaN exact samples indicate post-critical angles; approximations are still plotted for screening.",
                ]
            )
        except ValueError as exc:
            self.set_result([f"Error: {exc}"])


class SyntheticSeismogramPage(PlotCalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "Synthetic Seismogram",
            "Builds a normal-incidence reflectivity series from Vp/rho pairs and convolves it with a Ricker wavelet.",
            "Reflectivity and synthetic trace",
        )
        self.frequency = NumberInput(25.0, minimum=1.0, maximum=100.0, decimals=1, step=1, suffix="Hz")
        self.samples = QPlainTextEdit()
        self.samples.setPlainText(
            "3000,2.25\n"
            "3200,2.30\n"
            "2900,2.18\n"
            "3500,2.42\n"
            "3600,2.45"
        )
        self.samples.setMinimumHeight(120)
        self.form.addRow("Ricker frequency", self.frequency)
        self.form.addRow("Vp,density rows", self.samples)
        self.calculate()

    def calculate(self) -> None:
        try:
            rows = [_split_numbers(line) for line in self.samples.toPlainText().splitlines() if line.strip()]
            if len(rows) < 3 or any(len(row) != 2 for row in rows):
                raise ValueError("provide at least three rows as 'Vp,density'")
            vp = np.array([row[0] for row in rows], dtype=float)
            rho = np.array([row[1] for row in rows], dtype=float)
            ai = acoustic_impedance(vp, rho)
            refl = reflection_coefficients_from_ai(ai)
            time = np.linspace(-0.064, 0.064, 65)
            wav = ricker_wavelet(self.frequency.value(), time)
            trace = synthetic_trace(refl, wav)
            x = np.arange(1, refl.size + 1)

            self.plot.clear()
            self.plot.setLabel("bottom", "Interface number")
            self.plot.setLabel("left", "Amplitude")
            self.plot.plot(x, refl, pen=pg.mkPen("#d62728", width=2), symbol="o", name="Reflectivity")
            self.plot.plot(x, trace, pen=pg.mkPen("#1f77b4", width=2), symbol="s", name="Synthetic")
            self.set_result(
                [
                    f"AI range: {ai.min():,.1f} to {ai.max():,.1f}",
                    f"Reflectivity min/max: {refl.min():.5f} / {refl.max():.5f}",
                    f"Trace min/max: {trace.min():.5f} / {trace.max():.5f}",
                ]
            )
        except ValueError as exc:
            self.set_result([f"Error: {exc}"])


class TrajectoryPage(CalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "Log Plots + Minimum-Curvature Trajectory",
            "Paste MD, inclination, azimuth stations. The page calculates TVD/N/E and plots plan/section views.",
        )
        self.stations = QPlainTextEdit()
        self.stations.setPlainText("0,0,0\n500,5,20\n1000,12,35\n1500,25,60\n2000,40,75")
        self.stations.setMinimumHeight(140)
        self.form.addRow("MD,inc,az rows", self.stations)
        self.plan_plot = pg.PlotWidget(title="Plan view: East vs North")
        self.section_plot = pg.PlotWidget(title="Vertical section: TVD vs MD")
        for plot in (self.plan_plot, self.section_plot):
            plot.setMinimumHeight(260)
            plot.showGrid(x=True, y=True, alpha=0.25)
        self.section_plot.invertY(True)
        self.layout().insertWidget(7, self.plan_plot)
        self.layout().insertWidget(8, self.section_plot)
        self.calculate()

    def calculate(self) -> None:
        try:
            rows = [_split_numbers(line) for line in self.stations.toPlainText().splitlines() if line.strip()]
            if len(rows) < 2 or any(len(row) != 3 for row in rows):
                raise ValueError("provide at least two rows as 'MD,inc,az'")
            stations = [SurveyStation(row[0], row[1], row[2]) for row in rows]
            trajectory = build_trajectory(stations)
            md = np.array([point.md for point in trajectory])
            tvd = np.array([point.tvd for point in trajectory])
            north = np.array([point.north for point in trajectory])
            east = np.array([point.east for point in trajectory])

            self.plan_plot.clear()
            self.plan_plot.setLabel("bottom", "East", units="ft")
            self.plan_plot.setLabel("left", "North", units="ft")
            self.plan_plot.plot(east, north, pen=pg.mkPen("#1f77b4", width=2), symbol="o")
            self.section_plot.clear()
            self.section_plot.setLabel("bottom", "Measured depth", units="ft")
            self.section_plot.setLabel("left", "TVD", units="ft")
            self.section_plot.plot(md, tvd, pen=pg.mkPen("#2ca02c", width=2), symbol="s")
            displacement = math.hypot(float(north[-1]), float(east[-1]))
            self.set_result(
                [
                    f"Stations: {len(stations)}",
                    f"Final TVD: {tvd[-1]:.2f} ft",
                    f"Final North/East: {north[-1]:.2f} / {east[-1]:.2f} ft",
                    f"Horizontal displacement: {displacement:.2f} ft",
                ]
            )
        except ValueError as exc:
            self.set_result([f"Error: {exc}"])


class MicpRelPermPage(PlotCalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "MICP Relative Permeability",
            "Calculates Purcell, Burdine, or Brooks-Corey screening rel-perm curves from Sw/Pc data.",
            "Relative permeability vs water saturation",
        )
        self.method = QComboBox()
        self.method.addItems(["Purcell", "Burdine", "Brooks-Corey"])
        self.swc = NumberInput(0.20, minimum=0.0, maximum=0.8, decimals=3, step=0.01)
        self.sor = NumberInput(0.20, minimum=0.0, maximum=0.8, decimals=3, step=0.01)
        self.lambda_index = NumberInput(2.0, minimum=0.1, maximum=10.0, decimals=3, step=0.1)
        self.table = QPlainTextEdit()
        self.table.setPlainText("0.20,200\n0.30,160\n0.40,120\n0.50,90\n0.60,70\n0.70,55\n0.80,45")
        self.table.setMinimumHeight(140)
        self.form.addRow("Method", self.method)
        self.form.addRow("Swc", self.swc)
        self.form.addRow("Sor", self.sor)
        self.form.addRow("Brooks-Corey lambda", self.lambda_index)
        self.form.addRow("Sw,Pc rows", self.table)
        self.calculate()

    def calculate(self) -> None:
        try:
            rows = [_split_numbers(line) for line in self.table.toPlainText().splitlines() if line.strip()]
            if len(rows) < 3 or any(len(row) != 2 for row in rows):
                raise ValueError("provide at least three rows as 'Sw,Pc'")
            sw = np.array([row[0] for row in rows], dtype=float)
            pc = np.array([row[1] for row in rows], dtype=float)
            method = self.method.currentText()
            if method == "Purcell":
                curve = purcell_relative_permeability(sw, pc, self.swc.value(), self.sor.value())
            elif method == "Burdine":
                curve = burdine_relative_permeability(sw, pc, self.swc.value(), self.sor.value())
            else:
                curve = brooks_corey_relative_permeability(sw, self.swc.value(), self.sor.value(), self.lambda_index.value())

            self.plot.clear()
            self.plot.setLabel("bottom", "Water saturation")
            self.plot.setLabel("left", "Relative permeability")
            self.plot.plot(curve.sw, curve.krw, pen=pg.mkPen("#1f77b4", width=2), symbol="o", name="krw")
            self.plot.plot(curve.sw, curve.kro, pen=pg.mkPen("#d62728", width=2), symbol="s", name="kro")
            self.set_result(
                [
                    f"Method: {curve.method}",
                    f"krw range: {curve.krw.min():.4f} to {curve.krw.max():.4f}",
                    f"kro range: {curve.kro.min():.4f} to {curve.kro.max():.4f}",
                    "Screening only: calibrate with SCAL before using in a reservoir model.",
                ]
            )
        except ValueError as exc:
            self.set_result([f"Error: {exc}"])


class GEVPage(PlotCalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "MICP GEV Fitting",
            "Fits a generalized extreme-value distribution to pore-throat radius or Pc-derived samples.",
            "Histogram and fitted GEV PDF",
        )
        self.values = QPlainTextEdit()
        self.values.setPlainText("4.2\n4.8\n5.1\n5.4\n5.9\n6.2\n6.8\n7.1\n7.4\n8.0\n8.8\n9.3")
        self.values.setMinimumHeight(140)
        self.form.addRow("Samples", self.values)
        self.calculate()

    def calculate(self) -> None:
        try:
            values = np.array([float(line.strip()) for line in self.values.toPlainText().splitlines() if line.strip()], dtype=float)
            fit = fit_gev(values)
            x = np.linspace(float(values.min()), float(values.max()), 200)
            pdf = gev_pdf(x, fit)
            q10, q50, q90 = [float(gev_quantile(prob, fit)) for prob in (0.1, 0.5, 0.9)]
            hist, edges = np.histogram(values, bins=min(8, max(3, values.size // 2)), density=True)
            centers = 0.5 * (edges[:-1] + edges[1:])

            self.plot.clear()
            self.plot.setLabel("bottom", "Sample value")
            self.plot.setLabel("left", "Density")
            width = 0.85 * (edges[1] - edges[0])
            self.plot.addItem(pg.BarGraphItem(x=centers, height=hist, width=width, brush="#90cdf4"))
            self.plot.plot(x, pdf, pen=pg.mkPen("#d62728", width=2), name="GEV PDF")
            self.set_result(
                [
                    f"Samples: {fit.sample_count}",
                    f"Shape: {fit.shape:.5f}",
                    f"Location: {fit.loc:.5f}",
                    f"Scale: {fit.scale:.5f}",
                    f"KS statistic: {fit.ks_statistic:.5f}",
                    f"P10 / P50 / P90: {q10:.3f} / {q50:.3f} / {q90:.3f}",
                ]
            )
        except ValueError as exc:
            self.set_result([f"Error: {exc}"])


class NMRT2Page(CalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "NMR T2 Simulator and Inversion",
            "Simulates a two-component T2 spectrum, creates an echo train, then inverts it with NNLS.",
        )
        self.phi1 = NumberInput(0.08, minimum=0.0, maximum=0.5, decimals=4, step=0.01)
        self.t2_1 = NumberInput(10.0, minimum=0.1, maximum=3000.0, decimals=2, step=5, suffix="ms")
        self.sigma1 = NumberInput(0.18, minimum=0.01, maximum=1.0, decimals=3, step=0.01)
        self.phi2 = NumberInput(0.12, minimum=0.0, maximum=0.5, decimals=4, step=0.01)
        self.t2_2 = NumberInput(120.0, minimum=0.1, maximum=3000.0, decimals=2, step=5, suffix="ms")
        self.sigma2 = NumberInput(0.22, minimum=0.01, maximum=1.0, decimals=3, step=0.01)
        self.damping = NumberInput(0.001, minimum=0.0, maximum=1.0, decimals=5, step=0.001)
        for label, widget in [
            ("Component 1 porosity", self.phi1),
            ("Component 1 T2 center", self.t2_1),
            ("Component 1 log10 sigma", self.sigma1),
            ("Component 2 porosity", self.phi2),
            ("Component 2 T2 center", self.t2_2),
            ("Component 2 log10 sigma", self.sigma2),
            ("Inversion damping", self.damping),
        ]:
            self.form.addRow(label, widget)
        self.spectrum_plot = pg.PlotWidget(title="T2 spectrum")
        self.echo_plot = pg.PlotWidget(title="Echo train")
        for plot in (self.spectrum_plot, self.echo_plot):
            plot.setMinimumHeight(260)
            plot.showGrid(x=True, y=True, alpha=0.25)
            plot.addLegend()
        self.spectrum_plot.setLogMode(x=True, y=False)
        self.layout().insertWidget(7, self.spectrum_plot)
        self.layout().insertWidget(8, self.echo_plot)
        self.calculate()

    def calculate(self) -> None:
        try:
            t2 = np.logspace(0, 3, 80)
            components = [
                (self.phi1.value(), math.log10(self.t2_1.value()), self.sigma1.value()),
                (self.phi2.value(), math.log10(self.t2_2.value()), self.sigma2.value()),
            ]
            spectrum = multi_component_t2_distribution(t2, components)
            echo_times = np.linspace(4.0, 512.0, 90)
            echo = synthesize_echo_train(t2, spectrum, echo_times)
            inversion = invert_echo_train(t2, echo_times, echo, damping=self.damping.value())

            self.spectrum_plot.clear()
            self.spectrum_plot.setLabel("bottom", "T2", units="ms")
            self.spectrum_plot.setLabel("left", "Porosity amplitude")
            self.spectrum_plot.plot(t2, spectrum, pen=pg.mkPen("#1f77b4", width=2), name="True")
            self.spectrum_plot.plot(t2, inversion.amplitudes, pen=pg.mkPen("#d62728", width=2), name="Inverted")
            self.echo_plot.clear()
            self.echo_plot.setLabel("bottom", "Echo time", units="ms")
            self.echo_plot.setLabel("left", "Amplitude")
            self.echo_plot.plot(echo_times, echo, pen=pg.mkPen("#2ca02c", width=2), name="Observed")
            self.echo_plot.plot(echo_times, inversion.predicted_echo, pen=pg.mkPen("#9467bd", width=2), name="Predicted")
            self.set_result(
                [
                    f"True porosity: {spectrum.sum():.4f}",
                    f"Inverted porosity: {inversion.porosity:.4f}",
                    f"Residual norm: {inversion.residual_norm:.6f}",
                ]
            )
        except ValueError as exc:
            self.set_result([f"Error: {exc}"])


class MultimineralPage(PlotCalculatorPage):
    def __init__(self) -> None:
        super().__init__(
            "Multimineral Solver",
            "Solves bounded mineral/fluid fractions with sum-to-one constraint using weighted least squares.",
            "Solved fractions",
        )
        self.names = QPlainTextEdit()
        self.names.setPlainText("quartz,calcite,dolomite,fluid")
        self.names.setMaximumHeight(50)
        self.matrix = QPlainTextEdit()
        self.matrix.setPlainText("2.65,2.71,2.87,1.05\n0.00,-0.02,0.02,1.00\n55,47,43,189")
        self.matrix.setMinimumHeight(90)
        self.observed = QPlainTextEdit()
        self.observed.setPlainText("2.42,0.20,82")
        self.observed.setMaximumHeight(50)
        self.form.addRow("Mineral names", self.names)
        self.form.addRow("Response matrix rows", self.matrix)
        self.form.addRow("Observed log values", self.observed)
        self.calculate()

    def calculate(self) -> None:
        try:
            names = [part.strip() for part in self.names.toPlainText().replace("\n", ",").split(",") if part.strip()]
            matrix_rows = [_split_numbers(line) for line in self.matrix.toPlainText().splitlines() if line.strip()]
            observed = _split_numbers(self.observed.toPlainText().replace("\n", ","))
            if not matrix_rows:
                raise ValueError("response matrix must not be empty")
            result = solve_multimineral(np.array(matrix_rows, dtype=float), np.array(observed, dtype=float), names)
            fractions = np.array(list(result.fractions.values()))
            x = np.arange(len(fractions))
            self.plot.clear()
            self.plot.setLabel("bottom", "Component")
            self.plot.setLabel("left", "Fraction")
            self.plot.addItem(pg.BarGraphItem(x=x, height=fractions, width=0.6, brush="#63b3ed"))
            self.plot.getAxis("bottom").setTicks([[(idx, name) for idx, name in enumerate(result.fractions)]])
            lines = [f"Success: {result.success}", f"RMSE: {result.rmse:.6f}"]
            lines += [f"{name}: {fraction:.4f}" for name, fraction in result.fractions.items()]
            lines += [f"Solver message: {result.message}"]
            self.set_result(lines)
        except ValueError as exc:
            self.set_result([f"Error: {exc}"])
