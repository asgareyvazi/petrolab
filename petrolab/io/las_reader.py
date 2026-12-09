"""LAS-file reading helpers."""

from __future__ import annotations

from pathlib import Path

import lasio
import pandas as pd


def load_las(path: str | Path) -> lasio.LASFile:
    """Load a LAS file from disk."""
    return lasio.read(str(path))


def las_to_dataframe(path: str | Path) -> pd.DataFrame:
    """Load a LAS file and return a depth-indexed pandas DataFrame."""
    las = load_las(path)
    return las.df()


def curve_names(path: str | Path) -> list[str]:
    """Return curve mnemonics from a LAS file."""
    las = load_las(path)
    return [curve.mnemonic for curve in las.curves]
