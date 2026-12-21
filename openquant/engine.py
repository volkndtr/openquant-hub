from dataclasses import dataclass
from typing import List, Optional
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MacroEvent:
    """Represents a scheduled macroeconomic catalyst."""
    date: str
    name: str
    impact: str = "HIGH"  # LOW, MEDIUM, HIGH


@dataclass
class BacktestResult:
    """Structured summary of a strategy simulation."""
    initial_capital: float
    final_capital: float
    total_return_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    num_trades: int

    def summary(self) -> str:
        return (
            f"--- OpenQuant Hub Backtest Summary ---\n"
            f"Initial Capital : ${self.initial_capital:,.2f}\n"
            f"Final Capital   : ${self.final_capital:,.2f}\n"
            f"Total Return    : {self.total_return_pct:+.2f}%\n"
            f"Max Drawdown    : {self.max_drawdown_pct:.2f}%\n"
            f"Sharpe Ratio    : {self.sharpe_ratio:.2f}\n"
            f"Trades Executed : {self.num_trades}\n"
            f"--------------------------------------"
        )


class Backtester:
    """Vectorized macro-aware backtesting engine."""

    def __init__(self, initial_capital: float = 10_000.0, fee_bps: float = 10.0):
        self.initial_capital = initial_capital
        self.fee_rate = fee_bps / 10_000.0

    def apply_macro_filter(
        self,
        df: pd.DataFrame,
        macro_events: List[MacroEvent],
        blackout_days: int = 1,
    ) -> pd.Series:
        """Generates a boolean mask disabling entries around high-impact macro events."""
        mask = pd.Series(True, index=df.index)
        for event in macro_events:
            if event.impact.upper() != "HIGH":
                continue
            event_dt = pd.to_datetime(event.date)
            start = event_dt - pd.Timedelta(days=blackout_days)
            end = event_dt + pd.Timedelta(days=blackout_days)
            mask &= ~((df.index >= start) & (df.index <= end))
        return mask

    def run(
        self,
        df: pd.DataFrame,
        fast_window: int = 10,
        slow_window: int = 30,
        macro_events: Optional[List[MacroEvent]] = None,
        blackout_days: int = 1,
    ) -> BacktestResult:
        """Runs a moving-average crossover strategy with optional macro event filtering."""
        data = df.copy()
        data.index = pd.to_datetime(data.index)
        data = data.sort_index()

        data["returns"] = data["close"].pct_change().fillna(0.0)
        data["sma_fast"] = data["close"].rolling(fast_window).mean()
        data["sma_slow"] = data["close"].rolling(slow_window).mean()

        raw_signal = (data["sma_fast"] > data["sma_slow"]).astype(int)
        if macro_events:
            macro_mask = self.apply_macro_filter(data, macro_events, blackout_days)
            raw_signal = raw_signal.where(macro_mask, 0)

        # Shift signal by 1 bar to prevent look-ahead bias
        data["position"] = raw_signal.shift(1).fillna(0)
        data["turnover"] = data["position"].diff().abs().fillna(0)

        data["strategy_ret"] = (
            data["position"] * data["returns"] - data["turnover"] * self.fee_rate
        )
        data["equity"] = self.initial_capital * (1.0 + data["strategy_ret"]).cumprod()

        peak = data["equity"].cummax()
        drawdown = (data["equity"] / peak) - 1.0
        max_dd_pct = float(drawdown.min() * 100.0)

        std = data["strategy_ret"].std()
        sharpe = (
            float((data["strategy_ret"].mean() / std) * np.sqrt(252))
            if std and std > 0
            else 0.0
        )

        final_capital = float(data["equity"].iloc[-1])
        total_ret_pct = ((final_capital / self.initial_capital) - 1.0) * 100.0
        num_trades = int(data["turnover"].sum())

        return BacktestResult(
            initial_capital=self.initial_capital,
            final_capital=final_capital,
            total_return_pct=total_ret_pct,
            max_drawdown_pct=max_dd_pct,
            sharpe_ratio=sharpe,
            num_trades=num_trades,
        )
