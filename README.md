# PetroLab

Independent Windows desktop engineering toolbox for petrophysics, capillary pressure, PPFG, well logs, trajectory, AVO, NMR and multimineral screening.

## Run

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e .[dev]
pytest
python -m petrolab
```

## v1 scope

PetroLab v1 contains working calculators for all original tool categories: shale volume, density porosity, Rw/salinity, Archie sensitivity, permeability, MICP saturation height, TOC, brittleness, LAS/CSV/Excel multi-track logs, minimum-curvature trajectory, depth-profile PPFG, AVO, synthetic seismogram, GR motifs, flow units, MICP relative permeability, GEV fitting, NMR T2 simulation/inversion and constrained multimineral solving.

The PPFG workflow includes overburden integration, sonic NCT, Eaton PP, Eaton FG, editable safety margins, calibration helpers, casing-seat screening and CSV/Excel export. The local data workflow reads LAS/CSV/Excel and exports calculated tables. No data leaves the computer.

## Architecture

All engineering equations are in `petrolab.core`; UI code only gathers inputs and displays deterministic outputs. `petrolab.io` owns file interchange, `petrolab.db` owns local SQLite storage, and `petrolab.ui` owns PySide6 widgets.

## Engineering limitations

This is v1 engineering software, not a substitute for qualified review. Empirical workflows must be calibrated against basin and well data. PPFG casing-seat output is screening guidance, not an approved well design. MICP relative permeability requires SCAL calibration. NMR inversion depends on acquisition parameters and regularisation. Multimineral results depend on the response matrix and environmental corrections.
