"""Performance and risk metrics for sports betting backtests.

Computes standard quantitative finance risk metrics adapted for sports betting:
- Return metrics: ROI, profit factor, win rate.
- Risk metrics: max drawdown, drawdown duration, Sharpe, Sortino, Calmar.
- Sequence metrics: longest losing streak, streak statistics.

These metrics mirror what quantitative trading desks use to evaluate
strategy performance, applied directly to sports betting portfolios.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def compute_daily_returns(ledger: pd.DataFrame) -> pd.Series:
    """Compute daily returns as a fraction of starting bankroll.

    Groups PnL by date and divides by the starting bankroll for each day
    (i.e., cumulative bankroll at the start of the day).

    Args:
        ledger: Backtest ledger DataFrame with columns: date, pnl,
            cumulative_bankroll.

    Returns:
        Series indexed by date with daily returns as fractions. E.g., 0.02
        means a 2% return on that day's starting bankroll.

    Examples:
        >>> daily = compute_daily_returns(ledger)
        >>> daily.index.dtype
        dtype('<M8[ns]')
        >>> daily.mean()  # Average daily return
        0.003...
    """
    if ledger.empty:
        return pd.Series(dtype=float)

    ledger = ledger.copy()
    ledger["date"] = pd.to_datetime(ledger["date"])

    daily_pnl = ledger.groupby("date")["pnl"].sum()

    # Starting bankroll for each day = cumulative bankroll at end of previous day
    # Use minimum cumulative_bankroll for the day as a proxy for starting bankroll
    daily_start_bankroll = ledger.groupby("date")["cumulative_bankroll"].first()
    # Adjust: the start of day d = end of day d-1
    daily_start_bankroll = daily_start_bankroll.shift(1)
    # For first day, use initial bankroll (first cumulative - first day PnL)
    first_date = daily_start_bankroll.index[0]
    first_day_pnl = daily_pnl.iloc[0]
    first_day_end_bankroll = ledger.groupby("date")["cumulative_bankroll"].last().iloc[0]
    first_day_start_bankroll = first_day_end_bankroll - first_day_pnl
    daily_start_bankroll.iloc[0] = first_day_start_bankroll

    # Avoid division by zero
    daily_start_bankroll = daily_start_bankroll.replace(0, 1e-10)

    daily_returns = daily_pnl / daily_start_bankroll
    return daily_returns


def compute_metrics(ledger: pd.DataFrame) -> dict[str, float | int | str]:
    """Compute comprehensive performance and risk metrics from a backtest ledger.

    Calculates all standard quantitative trading metrics adapted for sports
    betting, including return statistics, risk metrics, drawdown analysis,
    and streak statistics.

    Args:
        ledger: Backtest ledger DataFrame with columns:
            - date: Date of each bet.
            - bet_id: Unique bet identifier.
            - outcome: 1 (win) or 0 (loss).
            - stake_dollars: Dollar amount staked.
            - pnl: Profit/loss for this bet.
            - cumulative_bankroll: Running bankroll balance.
            - edge: Model's estimated edge.
            - decimal_odds: Decimal odds of the bet.

    Returns:
        Dictionary with the following metrics:
        - total_bets (int): Total number of bets placed.
        - total_won (int): Number of winning bets.
        - total_lost (int): Number of losing bets.
        - win_rate (float): Fraction of bets won.
        - total_staked (float): Sum of all stakes in dollars.
        - total_pnl (float): Net profit/loss in dollars.
        - roi (float): Return on investment = total_pnl / total_staked.
        - avg_edge (float): Average model edge across all bets.
        - avg_odds (float): Average decimal odds.
        - bankroll_final (float): Final bankroll.
        - bankroll_peak (float): Maximum bankroll achieved.
        - bankroll_trough (float): Minimum bankroll during backtest.
        - max_drawdown (float): Maximum peak-to-trough percentage decline.
        - max_drawdown_duration (int): Longest time below previous peak (days).
        - sharpe_ratio (float): Annualized Sharpe ratio.
        - sortino_ratio (float): Annualized Sortino ratio (downside deviation).
        - calmar_ratio (float): Annualized return / max drawdown.
        - longest_losing_streak (int): Maximum consecutive losses.
        - profit_factor (float): Gross winnings / gross losses.

    Examples:
        >>> metrics = compute_metrics(ledger)
        >>> 0 <= metrics["win_rate"] <= 1
        True
        >>> metrics["sharpe_ratio"]
        1.23...
    """
    if ledger.empty:
        return {}

    ledger = ledger.copy()
    ledger["date"] = pd.to_datetime(ledger["date"])

    # --- Basic counts ---
    total_bets = int(len(ledger))
    total_won = int((ledger["outcome"] == 1).sum())
    total_lost = int((ledger["outcome"] == 0).sum())
    win_rate = total_won / total_bets if total_bets > 0 else 0.0

    # --- Return metrics ---
    total_staked = float(ledger["stake_dollars"].sum())
    total_pnl = float(ledger["pnl"].sum())
    roi = total_pnl / total_staked if total_staked > 1e-10 else 0.0

    # --- Edge and odds ---
    avg_edge = float(ledger["edge"].mean()) if "edge" in ledger.columns else 0.0
    avg_odds = float(ledger["decimal_odds"].mean()) if "decimal_odds" in ledger.columns else 0.0

    # --- Bankroll statistics ---
    bankroll_series = ledger.sort_values("date")["cumulative_bankroll"]
    bankroll_final = float(bankroll_series.iloc[-1])
    bankroll_peak = float(bankroll_series.max())
    bankroll_trough = float(bankroll_series.min())

    # --- Max Drawdown ---
    max_drawdown, max_drawdown_duration = _compute_drawdown_stats(
        ledger, bankroll_series
    )

    # --- Sharpe and Sortino ratios ---
    daily_returns = compute_daily_returns(ledger)
    sharpe_ratio, sortino_ratio = _compute_sharpe_sortino(daily_returns)

    # --- Calmar ratio ---
    n_days = (ledger["date"].max() - ledger["date"].min()).days + 1
    annualized_return = (bankroll_final / bankroll_series.iloc[0] - 1) * (365 / max(n_days, 1))
    calmar_ratio = annualized_return / max_drawdown if max_drawdown > 1e-10 else float("inf")

    # --- Losing streak ---
    longest_losing_streak = _compute_longest_losing_streak(ledger)

    # --- Profit factor ---
    gross_winnings = float(ledger.loc[ledger["pnl"] > 0, "pnl"].sum())
    gross_losses = float(abs(ledger.loc[ledger["pnl"] < 0, "pnl"].sum()))
    profit_factor = gross_winnings / gross_losses if gross_losses > 1e-10 else float("inf")

    return {
        "total_bets": total_bets,
        "total_won": total_won,
        "total_lost": total_lost,
        "win_rate": win_rate,
        "total_staked": total_staked,
        "total_pnl": total_pnl,
        "roi": roi,
        "avg_edge": avg_edge,
        "avg_odds": avg_odds,
        "bankroll_final": bankroll_final,
        "bankroll_peak": bankroll_peak,
        "bankroll_trough": bankroll_trough,
        "max_drawdown": max_drawdown,
        "max_drawdown_duration": max_drawdown_duration,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "calmar_ratio": calmar_ratio,
        "longest_losing_streak": longest_losing_streak,
        "profit_factor": profit_factor,
    }


def _compute_drawdown_stats(
    ledger: pd.DataFrame,
    bankroll_series: pd.Series,
) -> tuple[float, int]:
    """Compute maximum drawdown and its duration.

    Args:
        ledger: Full ledger with date column.
        bankroll_series: Series of bankroll values in chronological order.

    Returns:
        Tuple of (max_drawdown_fraction, max_drawdown_duration_days).
    """
    if len(bankroll_series) < 2:
        return 0.0, 0

    values = bankroll_series.values
    peak = values[0]
    max_dd = 0.0
    max_dd_duration = 0
    current_dd_start = 0

    for i, val in enumerate(values):
        if val > peak:
            peak = val
            current_dd_start = i

        if peak > 1e-10:
            dd = (peak - val) / peak
            max_dd = max(max_dd, dd)

    # Duration: compute via date differences
    ledger_sorted = ledger.sort_values("date").copy()
    dates = ledger_sorted["date"].dt.date.unique()
    bankroll_by_date = ledger_sorted.groupby("date")["cumulative_bankroll"].last()

    if len(dates) < 2:
        return float(max_dd), 0

    bankroll_vals = bankroll_by_date.values
    peak = bankroll_vals[0]
    current_dd_start_idx = 0
    max_duration = 0

    for i, val in enumerate(bankroll_vals):
        if val >= peak:
            peak = val
            current_dd_start_idx = i
        else:
            duration = i - current_dd_start_idx
            max_duration = max(max_duration, duration)

    return float(max_dd), int(max_duration)


def _compute_sharpe_sortino(
    daily_returns: pd.Series,
    trading_days: int = 365,
) -> tuple[float, float]:
    """Compute annualized Sharpe and Sortino ratios.

    Args:
        daily_returns: Series of daily returns.
        trading_days: Annualization factor. Default: 365 (sports betting is year-round).

    Returns:
        Tuple of (sharpe_ratio, sortino_ratio).
    """
    if daily_returns.empty or len(daily_returns) < 2:
        return 0.0, 0.0

    mean_return = float(daily_returns.mean())
    std_return = float(daily_returns.std())

    sharpe = (mean_return / std_return) * np.sqrt(trading_days) if std_return > 1e-10 else 0.0

    # Sortino: only downside deviation
    downside = daily_returns[daily_returns < 0]
    if len(downside) < 2:
        sortino = float("inf") if mean_return > 0 else 0.0
    else:
        downside_std = float(downside.std())
        sortino = (mean_return / downside_std) * np.sqrt(trading_days) if downside_std > 1e-10 else 0.0

    return float(sharpe), float(sortino)


def _compute_longest_losing_streak(ledger: pd.DataFrame) -> int:
    """Compute the longest consecutive losing streak.

    Args:
        ledger: Backtest ledger with 'outcome' column (sorted chronologically).

    Returns:
        Length of the longest losing streak (consecutive bets with outcome=0).
    """
    outcomes = ledger.sort_values("date")["outcome"].values
    max_streak = 0
    current_streak = 0

    for outcome in outcomes:
        if outcome == 0:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 0

    return int(max_streak)
