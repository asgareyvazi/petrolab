"""Completed v1 profile pages for LAS plotting and PPFG."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget

from petrolab.core.geomech.ppfg_profile import build_ppfg_profile, normal_compaction_trend, recommend_casing_seats
from petrolab.io.dataset import export_dataframe, load_dataset
from petrolab.ui.main_window import NumberInput


class LogViewerPage(QWidget):
    """Open LAS/CSV/Excel and plot every numeric curve against the first depth column."""
    def __init__(self) -> None:
        super().__init__()
        self.frame: pd.DataFrame | None = None
        self.status = QLabel("Open a LAS, CSV, or Excel file. Numeric curves are displayed in linked tracks.")
        self.plot_area = QHBoxLayout()
        open_button = QPushButton("Open dataset")
        open_button.clicked.connect(self.open_file)
        export_button = QPushButton("Export current data")
        export_button.clicked.connect(self.export_file)
        buttons = QHBoxLayout(); buttons.addWidget(open_button); buttons.addWidget(export_button); buttons.addStretch()
        layout = QVBoxLayout(self); layout.addWidget(QLabel("Multi-track Log Viewer")); layout.addWidget(self.status); layout.addLayout(buttons); layout.addLayout(self.plot_area)

    def _clear(self) -> None:
        while self.plot_area.count():
            item = self.plot_area.takeAt(0)
            if item.widget(): item.widget().deleteLater()

    def open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open well data", "", "Well data (*.las *.csv *.xlsx *.xlsm *.xls)")
        if not path: return
        try:
            self.frame = load_dataset(path)
            numeric = self.frame.select_dtypes(include=[np.number])
            if numeric.shape[1] < 2: raise ValueError("dataset needs a numeric depth column and at least one numeric curve")
            self._clear(); depth = numeric.iloc[:, 0].to_numpy(); first_plot = None
            for column in numeric.columns[1:7]:
                plot = pg.PlotWidget(title=str(column)); plot.plot(numeric[column].to_numpy(), depth, pen=pg.mkPen("#6B3FE7", width=1.5)); plot.invertY(True); plot.showGrid(x=True, y=True, alpha=.2)
                if first_plot is None: first_plot = plot
                else: plot.setYLink(first_plot)
                self.plot_area.addWidget(plot)
            self.status.setText(f"{len(self.frame):,} rows, {numeric.shape[1]-1} numeric curves. Showing up to 6 tracks.")
        except Exception as exc:
            QMessageBox.critical(self, "Import failed", str(exc))

    def export_file(self) -> None:
        if self.frame is None: return
        path, _ = QFileDialog.getSaveFileName(self, "Export data", "petrolab-data.csv", "CSV (*.csv);;Excel (*.xlsx)")
        if path: export_dataframe(self.frame, path)


class PPFGProfilePage(QWidget):
    """Editable profile input with PP/FG plot and export."""
    def __init__(self) -> None:
        super().__init__(); self.profile = None
        self.start = NumberInput(1000, 1, 50000, 0, 100, "ft")
        self.end = NumberInput(12000, 2, 50000, 0, 100, "ft")
        self.step = NumberInput(100, 1, 1000, 0, 10, "ft")
        self.density = NumberInput(19.0, 5, 30, 2, .1, "ppg")
        self.dt0 = NumberInput(130, 1, 300, 2, 1, "us/ft")
        self.nct_slope = NumberInput(-0.003, -.1, .1, 5, .001, "us/ft²")
        self.overpressure = NumberInput(18, 0, 100, 2, 1, "us/ft")
        self.result = QLabel(); self.plot = pg.PlotWidget(title="PPFG drilling window"); self.plot.invertY(True); self.plot.addLegend(); self.plot.showGrid(x=True, y=True, alpha=.2)
        controls = QHBoxLayout()
        for label, widget in [("Start",self.start),("End",self.end),("Step",self.step),("Density",self.density),("NCT intercept",self.dt0),("NCT slope",self.nct_slope),("Sonic departure",self.overpressure)]:
            box=QVBoxLayout(); box.addWidget(QLabel(label)); box.addWidget(widget); controls.addLayout(box)
        calculate=QPushButton("Calculate profile"); calculate.clicked.connect(self.calculate); export=QPushButton("Export CSV"); export.clicked.connect(self.export)
        actions=QHBoxLayout(); actions.addWidget(calculate); actions.addWidget(export); actions.addStretch()
        layout=QVBoxLayout(self); layout.addWidget(QLabel("PPFG Profile, Drilling Window and Casing-seat Screening")); layout.addLayout(controls); layout.addLayout(actions); layout.addWidget(self.result); layout.addWidget(self.plot)
        self.calculate()

    def calculate(self) -> None:
        try:
            depth=np.arange(self.start.value(), self.end.value()+self.step.value()/2, self.step.value())
            nct=normal_compaction_trend(depth, self.dt0.value(), self.nct_slope.value())
            observed=nct + self.overpressure.value()*(depth-depth.min())/max(1.0, depth.max()-depth.min())
            density=np.full(depth.size, self.density.value())
            self.profile=build_ppfg_profile(depth,density,observed,nct)
            seats=recommend_casing_seats(self.profile)
            self.plot.clear(); self.plot.plot(self.profile.pore_pressure_ppg,depth,pen=pg.mkPen("#d62728",width=2),name="PP"); self.plot.plot(self.profile.fracture_gradient_ppg,depth,pen=pg.mkPen("#1f77b4",width=2),name="FG"); self.plot.plot(self.profile.min_mw_ppg,depth,pen=pg.mkPen("#ff7f0e"),name="Min MW"); self.plot.plot(self.profile.max_mw_ppg,depth,pen=pg.mkPen("#2ca02c"),name="Max MW")
            self.result.setText(f"Samples: {depth.size} | Open window: {self.profile.window_open.mean()*100:.1f}% | Screening casing seats: {', '.join(f'{x:.0f} ft' for x in seats) or 'none'}")
        except ValueError as exc: self.result.setText(f"Error: {exc}")

    def export(self) -> None:
        if self.profile is None: return
        path,_=QFileDialog.getSaveFileName(self,"Export PPFG","ppfg-profile.csv","CSV (*.csv);;Excel (*.xlsx)")
        if not path: return
        p=self.profile; export_dataframe(pd.DataFrame({"Depth_ft":p.depth_ft,"OBG_ppg":p.overburden_ppg,"PP_ppg":p.pore_pressure_ppg,"FG_ppg":p.fracture_gradient_ppg,"Min_MW_ppg":p.min_mw_ppg,"Max_MW_ppg":p.max_mw_ppg,"Window_Open":p.window_open}),path)
