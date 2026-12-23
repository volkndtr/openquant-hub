"""Performance and risk metrics for backtest evaluation."""

from typing import Dict
import numpy as np
import pandas as pd


def cumulative_return(returns: pd.Series) -> float:
    """Calculate the total cumulative return from a series of periodic returns.

    Args:
        returns: Series of periodic simple returns (e.g., daily returns).

    Returns:
        Cumulative return as a decimal (e.g., 0.15 for 15%).
    """
    clean_returns = returns.dropna()
    if clean_returns.empty:
        return 0.0
    return float((1.0 + clean_returns).prod() - 1.0)


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Calculate annualized volatility from periodic returns.

    Args:
        returns: Series of periodic simple returns.
        periods_per_year: Number of trading periods in a year (default: 252).

    Returns:
        Annualized volatility as a decimal.
    """
    clean_returns = returns.dropna()
    if len(clean_returns) < 2:
        return 0.0
    return float(clean_returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Calculate the annualized Sharpe ratio.

    Args:
        returns: Series of periodic simple returns.
        risk_free_rate: Annualized risk-free rate as a decimal (default: 0.0).
        periods_per_year: Number of trading periods in a year (default: 252).

    Returns:
        Annualized Sharpe ratio. Returns 0.0 if volatility is zero.
    """
    clean_returns = returns.dropna()
    if len(clean_returns) < 2:
        return 0.0

    period_rf = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess_returns = clean_returns - period_rf
    vol = excess_returns.std(ddof=1)

    if vol == 0.0 or np.isnan(vol):
        return 0.0

    return float((excess_returns.mean() / vol) * np.sqrt(periods_per_year))


def max_drawdown(equity_curve: pd.Series) -> float:
    """Calculate the maximum drawdown from an equity curve.

    Args:
        equity_curve: Series of portfolio values over time.

    Returns:
        Maximum drawdown as a negative decimal (e.g., -0.20 for a 20% drop).
    """
    clean_curve = equity_curve.dropna()
    if clean_curve.empty:
        return 0.0

    running_max = clean_curve.cummax()
    drawdowns = (clean_curve / running_max) - 1.0
    return float(drawdowns.min())


def win_rate(returns: pd.Series) -> float:
    """Calculate the fraction of periods with strictly positive returns.

    Args:
        returns: Series of periodic simple returns.

    Returns:
        Win rate between 0.0 and 1.0.
    """
    clean_returns = returns.dropna()
    if clean_returns.empty:
        return 0.0
    return float((clean_returns > 0).mean())


def evaluate_performance(
    equity_curve: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> Dict[str, float]:
    """Compute a summary dictionary of core performance and risk metrics.

    Args:
        equity_curve: Series of portfolio values over time.
        risk_free_rate: Annualized risk-free rate as a decimal.
        periods_per_year: Number of trading periods in a year.

    Returns:
        Dictionary containing key backtest metrics.
    """
    returns = equity_curve.pct_change().dropna()
    return {
        "cumulative_return": cumulative_return(returns),
        "annualized_volatility": annualized_volatility(returns, periods_per_year),
        "sharpe_ratio": sharpe_ratio(returns, risk_free_rate, periods_per_year),
        "max_drawdown": max_drawdown(equity_curve),
        "win_rate": win_rate(returns),
    }
