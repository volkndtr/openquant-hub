"""Data loading and validation utilities for OpenQuant Hub."""

from pathlib import Path
from typing import Iterable, Union
import pandas as pd

REQUIRED_PRICE_COLUMNS = ("close",)


def validate_ohlcv(
    df: pd.DataFrame,
    required_columns: Iterable[str] = REQUIRED_PRICE_COLUMNS,
) -> pd.DataFrame:
    """Validate and standardize a market data DataFrame.

    Args:
        df: Input DataFrame containing market price data.
        required_columns: Column names that must exist (case-insensitive).

    Returns:
        A cleaned copy of the DataFrame with lowercase column names,
        sorted index, and numeric price columns.

    Raises:
        ValueError: If the DataFrame is empty or missing required columns.
    """
    if df.empty:
        raise ValueError("Input market data DataFrame is empty.")

    cleaned = df.copy()
    cleaned.columns = [str(col).strip().lower() for col in cleaned.columns]

    missing = [col for col in required_columns if col.lower() not in cleaned.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    if not cleaned.index.is_monotonic_increasing:
        cleaned = cleaned.sort_index()

    for col in required_columns:
        col_name = col.lower()
        cleaned[col_name] = pd.to_numeric(cleaned[col_name], errors="coerce")

    return cleaned


def load_csv(
    file_path: Union[str, Path],
    date_column: str = "date",
    required_columns: Iterable[str] = REQUIRED_PRICE_COLUMNS,
) -> pd.DataFrame:
    """Load market data from a CSV file and validate its structure.

    Args:
        file_path: Path to the CSV file.
        date_column: Name of the date/timestamp column to use as the index.
        required_columns: Column names that must be present after loading.

    Returns:
        Validated DataFrame indexed by datetime.
    """
    df = pd.read_csv(file_path)
    df.columns = [str(col).strip().lower() for col in df.columns]

    target_date_col = date_column.strip().lower()
    if target_date_col in df.columns:
        df[target_date_col] = pd.to_datetime(df[target_date_col])
        df = df.set_index(target_date_col)

    return validate_ohlcv(df, required_columns=required_columns)
