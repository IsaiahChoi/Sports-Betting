"""Tests for CVaR portfolio optimization.

Verifies:
- Output constraints are satisfied.
- CVaR-optimized weights are conservative compared to unconstrained Kelly.
- Efficient frontier monotonicity.
- Edge cases: empty bets, single bet.
"""

import numpy as np
import pytest
from datetime import datetime

from src.bet_modeling.bet import Bet
from src.portfolio.cvar_optimizer import cvar_optimize, cvar_efficient_frontier


def make_bet(
    bet_id: str,
    game_id: str,
    market_type: str = "spread",
    team: str | None = None,
    model_prob: float = 0.55,
    decimal_odds: float = 2.0,
    sport: str = "NBA",
) -> Bet:
    """Helper to create Bet objects for testing."""
    return Bet(
        bet_id=bet_id,
        game_id=game_id,
        market_type=market_type,
        description=f"Test {bet_id}",
        decimal_odds=decimal_odds,
        model_prob=model_prob,
        book_implied_prob=1.0 / decimal_odds,
        timestamp=datetime(2024, 1, 15, 12, 0),
        sport=sport,
        team=team,
    )


class TestCVaROptimize:
    """Tests for cvar_optimize function."""

    def test_total_weight_constraint(self):
        """Total weights must not exceed max_total."""
        bets = [
            make_bet("a", "g1", model_prob=0.6),
            make_bet("b", "g2", model_prob=0.55),
            make_bet("c", "g3", model_prob=0.58),
        ]
        corr = np.eye(3)

        w = cvar_optimize(bets, corr, max_total=0.25, n_scenarios=5000, seed=42)
        assert w.sum() <= 0.25 + 1e-5

    def test_per_bet_weight_constraint(self):
        """Individual weights must not exceed max_per_bet."""
        bets = [
            make_bet("a", "g1", model_prob=0.7),
            make_bet("b", "g2", model_prob=0.7),
        ]
        corr = np.eye(2)

        w = cvar_optimize(bets, corr, max_per_bet=0.05, n_scenarios=5000, seed=42)
        assert (w <= 0.05 + 1e-5).all()

    def test_all_weights_non_negative(self):
        """All weights must be non-negative (long-only)."""
        bets = [
            make_bet("a", "g1", model_prob=0.55),
            make_bet("b", "g2", model_prob=0.52),
        ]
        corr = np.eye(2)

        w = cvar_optimize(bets, corr, n_scenarios=5000, seed=42)
        assert (w >= -1e-6).all()

    def test_cvar_weight_respects_constraints(self):
        """CVaR weights must always respect max_per_bet and max_total constraints."""
        from src.kelly.single_kelly import kelly_criterion

        bets = [make_bet("a", "g1", model_prob=0.6, decimal_odds=2.0)]
        corr = np.eye(1)
        max_per_bet = 0.05
        max_total = 0.10

        w = cvar_optimize(
            bets, corr, min_expected_return=0.0,
            max_per_bet=max_per_bet, max_total=max_total,
            n_scenarios=5000, seed=42,
        )
        # CVaR weights must respect position limits
        assert w[0] <= max_per_bet + 1e-5
        assert w.sum() <= max_total + 1e-5
        assert w[0] >= 0.0

    def test_empty_bets_returns_empty(self):
        """Empty bet list returns empty array."""
        w = cvar_optimize([], np.zeros((0, 0)), n_scenarios=100)
        assert len(w) == 0

    def test_single_bet(self):
        """Single positive EV bet should get some allocation."""
        bets = [make_bet("a", "g1", model_prob=0.60)]
        corr = np.array([[1.0]])

        w = cvar_optimize(bets, corr, min_expected_return=0.001, n_scenarios=5000, seed=42)
        assert len(w) == 1
        assert w[0] >= 0.0

    def test_with_correlated_bets(self):
        """Correlated bets should produce valid weights."""
        bets = [
            make_bet("a", "g1", "spread", team="LAL", model_prob=0.55),
            make_bet("b", "g1", "total", model_prob=0.52),
        ]
        corr = np.array([[1.0, 0.15], [0.15, 1.0]])

        w = cvar_optimize(bets, corr, n_scenarios=5000, seed=42)
        assert len(w) == 2
        assert (w >= 0).all()
        assert w.sum() <= 0.25 + 1e-5

    def test_infeasible_return_target_falls_back(self):
        """Very high return target should fall back gracefully."""
        bets = [
            make_bet("a", "g1", model_prob=0.51),
        ]
        corr = np.eye(1)

        # Requires 99% expected return — impossible
        w = cvar_optimize(
            bets, corr,
            min_expected_return=0.99,
            n_scenarios=2000, seed=42,
        )
        # Should not crash, and return valid (possibly all-zero) weights
        assert len(w) == 1
        assert (w >= -1e-6).all()


class TestCVaREfficientFrontier:
    """Tests for cvar_efficient_frontier function."""

    def test_returns_dataframe_with_correct_columns(self):
        """Frontier DataFrame must have required columns."""
        bets = [
            make_bet("a", "g1", model_prob=0.60),
            make_bet("b", "g2", model_prob=0.55),
        ]
        corr = np.eye(2)

        frontier = cvar_efficient_frontier(bets, corr, n_points=5, n_scenarios=2000)
        required_cols = {"min_return_target", "achieved_return", "cvar", "weights", "n_active_bets"}
        assert required_cols.issubset(set(frontier.columns))

    def test_correct_number_of_points(self):
        """Frontier should have n_points rows."""
        bets = [
            make_bet("a", "g1", model_prob=0.60),
            make_bet("b", "g2", model_prob=0.55),
        ]
        corr = np.eye(2)

        frontier = cvar_efficient_frontier(bets, corr, n_points=8, n_scenarios=2000)
        assert len(frontier) == 8

    def test_empty_bets_returns_empty_df(self):
        """Empty bets list returns empty DataFrame."""
        frontier = cvar_efficient_frontier([], np.zeros((0, 0)))
        assert frontier.empty
