"""Backtesting modules for evaluating portfolio optimization strategies.

Provides:
- Sequential walk-forward backtesting using historical outcomes.
- Monte Carlo simulation across multiple bankroll paths.
- Comprehensive risk and performance metrics.
"""

from src.backtesting.backtest_engine import SequentialBacktest, MonteCarloBacktest
from src.backtesting.metrics import compute_metrics, compute_daily_returns

__all__ = [
    "SequentialBacktest",
    "MonteCarloBacktest",
    "compute_metrics",
    "compute_daily_returns",
]
