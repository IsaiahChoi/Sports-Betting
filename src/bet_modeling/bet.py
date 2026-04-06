"""Bet dataclasses and return distribution modeling.

This module provides the core data structures for representing individual
sports bets and collections of bets (slates). Each bet captures both the
market information (odds, implied probability) and the model's assessment
(model probability), enabling edge computation and return distribution
simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class Bet:
    """Represents a single sports bet with model-implied edge information.

    A Bet encapsulates all information needed for portfolio optimization:
    the market odds (from the bookmaker), the model's probability estimate,
    and metadata for grouping and correlation estimation.

    Attributes:
        bet_id: Unique identifier for this bet (e.g., "game123_spread_home").
        game_id: Identifier for the game this bet belongs to. Bets sharing
            a game_id may be correlated.
        market_type: Type of bet market. One of: "spread", "total",
            "moneyline", "player_prop".
        description: Human-readable description (e.g., "Lakers -4.5 vs Celtics").
        decimal_odds: Decimal odds offered by the bookmaker. E.g., 1.909 for -110.
        model_prob: Model's estimated win probability for this bet.
        book_implied_prob: Implied probability from the bookmaker's odds (1/decimal_odds).
            Includes vig, so this overstates the true probability.
        timestamp: When this bet was identified/placed.
        sport: Sport (e.g., "NBA", "NFL", "MLB").
        team: Team associated with this bet (optional, used for correlation grouping).
        player: Player name for player prop bets (optional).
        correlation_group: Grouping key for correlation estimation. Defaults to
            game_id for within-game correlation detection.

    Examples:
        >>> from datetime import datetime
        >>> bet = Bet(
        ...     bet_id="game1_spread_home",
        ...     game_id="game1",
        ...     market_type="spread",
        ...     description="Lakers -4.5",
        ...     decimal_odds=1.909,
        ...     model_prob=0.55,
        ...     book_implied_prob=0.524,
        ...     timestamp=datetime(2024, 1, 15, 12, 0),
        ...     sport="NBA",
        ...     team="LAL",
        ... )
        >>> bet.edge
        0.026000000000000023
        >>> bet.expected_return
        0.024...
        >>> bet.is_positive_ev
        True
    """

    bet_id: str
    game_id: str
    market_type: str  # "spread", "total", "moneyline", "player_prop"
    description: str
    decimal_odds: float
    model_prob: float
    book_implied_prob: float
    timestamp: datetime
    sport: str
    team: Optional[str] = None
    player: Optional[str] = None
    correlation_group: str = field(default="")

    def __post_init__(self) -> None:
        """Set correlation_group default to game_id if not provided."""
        if not self.correlation_group:
            self.correlation_group = self.game_id

        # Validate inputs
        if not (0.0 < self.model_prob < 1.0):
            raise ValueError(
                f"model_prob must be in (0, 1), got {self.model_prob}"
            )
        if self.decimal_odds <= 1.0:
            raise ValueError(
                f"decimal_odds must be > 1.0, got {self.decimal_odds}"
            )
        if self.market_type not in ("spread", "total", "moneyline", "player_prop"):
            raise ValueError(
                f"market_type must be one of spread/total/moneyline/player_prop, "
                f"got {self.market_type}"
            )

    @property
    def edge(self) -> float:
        """Model's estimated edge over the bookmaker's implied probability.

        Edge = model_prob - book_implied_prob. Positive edge means the model
        thinks the bet is underpriced (favorable). Negative edge means the
        bookmaker has the better estimate (unfavorable).

        Returns:
            Float representing edge in probability space. A value of 0.05
            means the model thinks the true probability is 5 percentage
            points higher than the book implies.

        Examples:
            >>> bet.edge  # model_prob=0.55, book_implied_prob=0.524
            0.026
        """
        return self.model_prob - self.book_implied_prob

    @property
    def expected_return(self) -> float:
        """Expected return per unit staked under the model's probability.

        Computes E[R] = p * (odds - 1) - (1 - p), where p is model_prob.
        This represents the expected profit on a 1-unit stake.

        Returns:
            Expected return per unit. Positive implies positive EV bet.
            E.g., 0.05 means 5 cents profit expected per dollar wagered.

        Examples:
            >>> bet.expected_return  # p=0.55, odds=1.909
            0.55 * 0.909 - 0.45 = 0.04995 - 0.45 = ...
        """
        return self.model_prob * (self.decimal_odds - 1.0) - (1.0 - self.model_prob)

    @property
    def is_positive_ev(self) -> bool:
        """Whether this bet has positive expected value under the model.

        Returns:
            True if expected_return > 0, False otherwise.

        Examples:
            >>> bet.is_positive_ev
            True
        """
        return self.expected_return > 0.0

    def payoff_distribution(self, n_samples: int = 100_000) -> np.ndarray:
        """Simulate the return distribution for this bet via Monte Carlo.

        Samples Bernoulli(model_prob) outcomes to build an empirical
        return distribution. Each trial returns either (decimal_odds - 1)
        on a win or -1 on a loss.

        Args:
            n_samples: Number of Monte Carlo samples to draw. Higher values
                give smoother distributions but take longer. Default: 100,000.

        Returns:
            NumPy array of shape (n_samples,) containing per-unit returns.
            Win returns: decimal_odds - 1. Loss returns: -1.0.

        Examples:
            >>> dist = bet.payoff_distribution(n_samples=10000)
            >>> dist.mean()  # Should approximate expected_return
            0.050...
            >>> set(dist)  # Only two possible outcomes
            {-1.0, 0.909}
        """
        rng = np.random.default_rng()
        outcomes = rng.binomial(1, self.model_prob, size=n_samples).astype(float)
        returns = np.where(outcomes == 1, self.decimal_odds - 1.0, -1.0)
        return returns


@dataclass
class BetSlate:
    """A collection of bets available on a single date.

    A BetSlate represents the set of betting opportunities identified by
    the model for a given day. The portfolio optimizer decides how much
    to stake on each bet in the slate.

    Attributes:
        bets: List of Bet objects available on this date.
        date: The date for which these bets are valid.

    Examples:
        >>> slate = BetSlate(bets=[bet1, bet2, bet3], date=date(2024, 1, 15))
        >>> slate.n_bets
        3
        >>> slate.positive_ev_only().n_bets  # May be < 3
        2
    """

    bets: list[Bet]
    date: date

    @property
    def n_bets(self) -> int:
        """Number of bets in this slate.

        Returns:
            Integer count of bets.

        Examples:
            >>> slate.n_bets
            5
        """
        return len(self.bets)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert the slate to a pandas DataFrame.

        Each row corresponds to one bet, with all Bet fields as columns.
        Additional computed columns (edge, expected_return, is_positive_ev)
        are included for convenience.

        Returns:
            DataFrame with columns: bet_id, game_id, market_type, description,
            decimal_odds, model_prob, book_implied_prob, timestamp, sport,
            team, player, correlation_group, edge, expected_return, is_positive_ev.

        Examples:
            >>> df = slate.to_dataframe()
            >>> df.columns.tolist()
            ['bet_id', 'game_id', ...]
            >>> len(df) == slate.n_bets
            True
        """
        if not self.bets:
            return pd.DataFrame()

        records = []
        for bet in self.bets:
            records.append({
                "bet_id": bet.bet_id,
                "game_id": bet.game_id,
                "market_type": bet.market_type,
                "description": bet.description,
                "decimal_odds": bet.decimal_odds,
                "model_prob": bet.model_prob,
                "book_implied_prob": bet.book_implied_prob,
                "timestamp": bet.timestamp,
                "sport": bet.sport,
                "team": bet.team,
                "player": bet.player,
                "correlation_group": bet.correlation_group,
                "edge": bet.edge,
                "expected_return": bet.expected_return,
                "is_positive_ev": bet.is_positive_ev,
                "date": self.date,
            })
        return pd.DataFrame(records)

    def positive_ev_only(self) -> "BetSlate":
        """Filter to only positive expected value bets.

        Returns a new BetSlate containing only bets where expected_return > 0.
        This is typically the first step in portfolio construction, as there
        is no reason to bet on negative EV opportunities.

        Returns:
            New BetSlate with only positive EV bets. May have zero bets if
            none are positive EV.

        Examples:
            >>> filtered = slate.positive_ev_only()
            >>> all(b.is_positive_ev for b in filtered.bets)
            True
        """
        pos_ev_bets = [b for b in self.bets if b.is_positive_ev]
        return BetSlate(bets=pos_ev_bets, date=self.date)
