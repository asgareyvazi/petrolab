"""Unified local dataset loading and deterministic CSV export."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

from petrolab.io.las_reader import las_to_dataframe
from petrolab.io.tabular import read_table


def load_dataset(path: str | Path) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(file_path)
    if file_path.suffix.lower() == ".las":
        frame = las_to_dataframe(file_path).reset_index()
    else:
        frame = read_table(file_path)
    if frame.empty:
        raise ValueError("dataset contains no rows")
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


def export_dataframe(frame: pd.DataFrame, path: str | Path) -> None:
    """Export results without silently changing column order or numeric values."""
    target = Path(path)
    if target.suffix.lower() == ".csv":
        frame.to_csv(target, index=False)
    elif target.suffix.lower() == ".xlsx":
        frame.to_excel(target, index=False)
    else:
        raise ValueError("export path must end in .csv or .xlsx")
