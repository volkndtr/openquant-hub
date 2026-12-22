import numpy as np
import pandas as pd
from openquant.engine import Backtester, MacroEvent


def _make_sample_df(days: int = 120) -> pd.DataFrame:
    dates = pd.date_range(start="2026-01-01", periods=days, freq="D")
    close = np.linspace(100.0, 150.0, days) + np.sin(np.arange(days)) * 2.0
    return pd.DataFrame({"close": close}, index=dates)


def test_backtester_runs_and_returns_metrics():
    df = _make_sample_df()
    engine = Backtester(initial_capital=10_000.0, fee_bps=10.0)
    result = engine.run(df, fast_window=5, slow_window=20)

    assert result.initial_capital == 10_000.0
    assert result.final_capital > 0.0
    assert result.num_trades >= 1
    assert "OpenQuant Hub Backtest Summary" in result.summary()


def test_macro_filter_blocks_high_impact_window():
    df = _make_sample_df(days=60)
    events = [MacroEvent(date="2026-02-10", name="US CPI Release", impact="HIGH")]
    engine = Backtester()

    mask = engine.apply_macro_filter(df, events, blackout_days=1)

    assert bool(mask.loc["2026-02-09"]) is False
    assert bool(mask.loc["2026-02-10"]) is False
    assert bool(mask.loc["2026-02-11"]) is False
    assert bool(mask.loc["2026-02-15"]) is True
