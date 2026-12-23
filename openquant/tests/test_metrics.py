"""Unit tests for openquant.metrics."""

import pandas as pd
import pytest

from openquant.metrics import (
    cumulative_return,
    evaluate_performance,
    max_drawdown,
    sharpe_ratio,
    win_rate,
)


def test_cumulative_return():
    returns = pd.Series([0.10, -0.05, 0.02])
    expected = (1.10 * 0.95 * 1.02) - 1.0
    assert cumulative_return(returns) == pytest.approx(expected, rel=1e-6)


def test_cumulative_return_empty():
    assert cumulative_return(pd.Series(dtype=float)) == 0.0


def test_max_drawdown():
    equity = pd.Series([100.0, 120.0, 90.0, 110.0])
    # Peak is 120, trough is 90 -> (90 / 120) - 1 = -0.25
    assert max_drawdown(equity) == pytest.approx(-0.25, rel=1e-6)


def test_win_rate():
    returns = pd.Series([0.02, -0.01, 0.03, 0.0])
    assert win_rate(returns) == pytest.approx(0.5, rel=1e-6)


def test_sharpe_ratio_zero_volatility():
    returns = pd.Series([0.01, 0.01, 0.01, 0.01])
    assert sharpe_ratio(returns) == 0.0


def test_evaluate_performance_keys():
    equity = pd.Series([100.0, 102.0, 101.0, 105.0, 108.0])
    summary = evaluate_performance(equity)
    expected_keys = {
        "cumulative_return",
        "annualized_volatility",
        "sharpe_ratio",
        "max_drawdown",
        "win_rate",
    }
    assert set(summary.keys()) == expected_keys
