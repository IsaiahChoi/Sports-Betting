"""Bet modeling modules for sports betting portfolio optimization.

Provides dataclasses for representing bets and slates, correlation estimation
between bets, and synthetic bet stream generation for backtesting.
"""

from src.bet_modeling.bet import Bet, BetSlate
from src.bet_modeling.correlation import BetCorrelationEstimator

__all__ = ["Bet", "BetSlate", "BetCorrelationEstimator"]
