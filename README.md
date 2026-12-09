# PetroLab

Independent Windows desktop app (Python + PySide6) for petrophysics, capillary pressure, PPFG, trajectory, AVO, NMR and multimineral screening calculations.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e .[dev]
pytest
python -m petrolab
```

## Current phase

The active branch implements phases 0-3:

- Phase 0: package scaffold, CI, SQLite schema, CSV/Excel/LAS helpers
- Phase 1: Vsh, density porosity, Rw/salinity, Archie, PPFG quick checks
- Phase 2: permeability, MICP saturation-height, TOC, brittleness, flow units, GR motifs
- Phase 3: AVO/Zoeppritz, synthetic seismogram, MICP rel-perm, GEV fitting, NMR T2 simulation/inversion, multimineral solver, trajectory plots

## Structure

```text
petrolab/
  core/            # pure Python, no Qt
    units.py
    validation.py
    petrophysics/  # vsh, porosity, rw, archie, permeability, toc, brittleness, flow_units, gr_facies, nmr
    capillary/     # micp, relperm, gev
    geomech/       # ppfg, mincurv
    geophysics/    # avo, synthetic trace helpers
    solvers/       # multimineral
  io/              # LAS, CSV/Excel
  db/              # SQLite
  ui/              # PySide6 desktop widgets

tests/
```

## Engineering rule

All formulas stay in `petrolab.core`. UI widgets only collect inputs, call core functions and display results.

## Important limitations

PetroLab is an independent implementation based on published equations and engineering screening methods. Empirical workflows such as permeability from logs, MICP-derived relative permeability, NMR inversion and multimineral solving must be calibrated against local core/SCAL/log data before operational use.
