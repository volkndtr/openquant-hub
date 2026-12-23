"""Simple Moving Average (SMA) Crossover strategy."""

import numpy as np
import pandas as pd


class SMACrossoverStrategy:
    """Generates long/flat signals based on fast and slow SMA crossovers.

    Signal convention:
        1.0  -> Long (fast SMA > slow SMA)
        0.0  -> Flat / Cash (fast SMA <= slow SMA)
    """

    def __init__(self, short_window: int = 20, long_window: int = 50) -> None:
        if short_window <= 0 or long_window <= 0:
            raise ValueError("Moving average windows must be positive integers.")
        if short_window >= long_window:
            raise ValueError("short_window must be strictly less than long_window.")

        self.short_window = short_window
        self.long_window = long_window

    def generate_signals(self, prices: pd.Series) -> pd.Series:
        """Compute position signals from a series of closing prices.

        Args:
            prices: Time-indexed Series of asset closing prices.

        Returns:
            Series of target position signals (1.0 for long, 0.0 for flat).
        """
        if prices.empty:
            return pd.Series(dtype=float, index=prices.index)

        short_sma = prices.rolling(window=self.short_window, min_periods=self.short_window).mean()
        long_sma = prices.rolling(window=self.long_window, min_periods=self.long_window).mean()

        signals = np.where(short_sma > long_sma, 1.0, 0.0)
        return pd.Series(signals, index=prices.index, name="signal")
