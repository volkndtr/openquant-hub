# OpenQuant Hub

An open-source, modular Python library for quantitative trading and backtesting.

## Features
- **Backtesting Engine (`openquant.engine`)**: Core backtesting loop, `Backtester`, `BacktestResult`, and `MacroEvent`.
- **Performance & Risk Metrics (`openquant.metrics`)**: Cumulative return, annualized volatility, Sharpe ratio, maximum drawdown, and win rate.
- **Strategies (`openquant.strategies`)**: Built-in strategy implementations starting with `SMACrossoverStrategy`.
- **Data Utilities (`openquant.data`)**: CSV loading and OHLCV DataFrame validation/standardization.

## Installation
```bash
git clone [https://github.com/volkndtr/openquant-hub.git](https://github.com/volkndtr/openquant-hub.git)
cd openquant-hub
pip install -r requirements.txt
```

## Quick Example
```python
from openquant import evaluate_performance, load_csv
from openquant.strategies import SMACrossoverStrategy

df = load_csv("sample.csv", required_columns=("close",))
strategy = SMACrossoverStrategy(short_window=20, long_window=50)
signals = strategy.generate_signals(df["close"])

returns = df["close"].pct_change().fillna(0.0) * signals.shift(1).fillna(0.0)
equity_curve = (1.0 + returns).cumprod()
print(evaluate_performance(equity_curve))
```

## Running Tests
```bash
pytest
```
