# PetroLab

PetroLab is an independent Windows desktop toolbox for petrophysics, pore-pressure/fracture-gradient work, capillary pressure, log interpretation, and geophysics.

This repository is not a copy of any third-party codebase. The implementation uses public engineering equations and an original Python/PySide6 structure.

## Current scope

Phase 0 + Phase 1 scaffold:

- Pure calculation core with no Qt dependency.
- Unit conversion helpers.
- Petrophysics modules:
  - shale volume from GR index
  - density porosity
  - formation-water resistivity and salinity
  - Archie water saturation
  - permeability estimators
  - TOC from Delta-log-R
  - brittleness helpers
- Capillary-pressure helpers:
  - MICP pressure conversion
  - saturation height
  - pore-throat radius
- Geomechanics helpers:
  - minimum curvature trajectory
  - PPFG calculations: overburden, Eaton pore pressure, Bowers loading curve, Eaton fracture gradient, drilling window
- Geophysics helpers:
  - Shuey AVO approximation
  - Ricker wavelet
- SQLite schema.
- LAS loader.
- PySide6 desktop shell with 17 tool tabs and working simple calculators for Phase 1 tools.
- Pytest suite and GitHub Actions CI.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e .[dev]
pytest
python -m petrolab
```

Or use the console script after installation:

```bash
petrolab
```

## Project structure

```text
petrolab/
  core/            # pure Python, no Qt imports
    units.py
    petrophysics/  # vsh, porosity, rw, archie, permeability, toc, brittleness
    capillary/     # MICP and saturation-height helpers
    geomech/       # minimum curvature and PPFG
    geophysics/    # AVO and wavelet helpers
  db/              # SQLite schema
  io/              # LAS/CSV/Excel loading helpers
  ui/              # PySide6 desktop UI
tests/             # pytest reference tests
```

## Engineering rule

All engineering values must come from `petrolab.core`. The UI must not contain hidden formulas. UI widgets call core functions only.

## Legal note

Do not copy third-party source code, page text, logos, sample data, or UI design from any external website unless a compatible license is confirmed. PetroLab should stay an independent implementation of public equations and user-owned data.
