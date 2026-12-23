"""Unit tests for openquant.strategies."""

import pandas as pd
import pytest

from openquant.strategies import SMACrossoverStrategy


def test_sma_crossover_invalid_windows():
    with pytest.raises(ValueError):
        SMACrossoverStrategy(short_window=50, long_window=20)
    with pytest.raises(ValueError):
        SMACrossoverStrategy(short_window=0, long_window=20)


def test_sma_crossover_uptrend_signal():
    prices = pd.Series([float(i) for i in range(1, 31)])
    strategy = SMACrossoverStrategy(short_window=3, long_window=5)
    signals = strategy.generate_signals(prices)

    assert len(signals) == len(prices)
    # In a strict uptrend, short SMA stays above long SMA once both are formed
    assert signals.iloc[-1] == 1.0


def test_sma_crossover_downtrend_signal():
    prices = pd.Series([float(i) for i in range(30, 0, -1)])
    strategy = SMACrossoverStrategy(short_window=3, long_window=5)
    signals = strategy.generate_signals(prices)

    assert signals.iloc[-1] == 0.0


def test_sma_crossover_empty_prices():
    strategy = SMACrossoverStrategy(short_window=3, long_window=5)
    signals = strategy.generate_signals(pd.Series(dtype=float))
    assert signals.empty
