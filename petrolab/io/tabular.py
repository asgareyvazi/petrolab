"""CSV and Excel loading helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Excel file based on its extension."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_path)
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(file_path)
    raise ValueError(f"Unsupported tabular file type: {suffix}")
