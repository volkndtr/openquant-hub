"""Unit tests for openquant.data."""

import pandas as pd
import pytest

from openquant.data import load_csv, validate_ohlcv


def test_validate_ohlcv_standardizes_columns_and_sorts_index():
    raw = pd.DataFrame(
        {" Close ": [102.0, 100.0, 101.0]},
        index=pd.to_datetime(["2026-01-03", "2026-01-01", "2026-01-02"]),
    )
    cleaned = validate_ohlcv(raw)
    assert "close" in cleaned.columns
    assert cleaned.index.is_monotonic_increasing
    assert cleaned["close"].iloc[0] == 100.0


def test_validate_ohlcv_missing_required_column():
    raw = pd.DataFrame({"open": [100.0, 101.0]})
    with pytest.raises(ValueError, match="Missing required column"):
        validate_ohlcv(raw, required_columns=("close",))


def test_validate_ohlcv_empty_dataframe():
    with pytest.raises(ValueError, match="empty"):
        validate_ohlcv(pd.DataFrame())


def test_load_csv(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("Date,Open,Close\n2026-01-02,101,103\n2026-01-01,99,100\n")

    df = load_csv(csv_file, required_columns=("open", "close"))
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.is_monotonic_increasing
    assert df["close"].iloc[0] == 100
