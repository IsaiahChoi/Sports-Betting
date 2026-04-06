"""Tests for BetCorrelationEstimator.

Verifies:
- Correlation matrix is symmetric and PSD.
- Same-game bets have non-zero correlation.
- Cross-game bets have zero correlation.
- Market-type-specific correlation values.
- Covariance matrix construction.
"""

import numpy as np
import pytest
from datetime import datetime

from src.bet_modeling.bet import Bet
from src.bet_modeling.correlation import BetCorrelationEstimator


def make_bet(
    bet_id: str,
    game_id: str,
    market_type: str,
    team: str | None = None,
    player: str | None = None,
    model_prob: float = 0.55,
    decimal_odds: float = 1.909,
    sport: str = "NBA",
) -> Bet:
    """Helper to create a Bet object for testing."""
    return Bet(
        bet_id=bet_id,
        game_id=game_id,
        market_type=market_type,
        description=f"Test bet {bet_id}",
        decimal_odds=decimal_odds,
        model_prob=model_prob,
        book_implied_prob=1.0 / decimal_odds,
        timestamp=datetime(2024, 1, 15, 12, 0),
        sport=sport,
        team=team,
        player=player,
    )


class TestPairwiseCorrelation:
    """Tests for estimate_pairwise method."""

    def setup_method(self):
        """Set up estimator and sample bets."""
        self.estimator = BetCorrelationEstimator()

    def test_cross_game_bets_are_independent(self):
        """Bets from different games should have zero correlation."""
        bet_a = make_bet("a", "game1", "spread", team="LAL")
        bet_b = make_bet("b", "game2", "spread", team="BOS")
        assert self.estimator.estimate_pairwise(bet_a, bet_b) == 0.0

    def test_same_bet_is_perfectly_correlated(self):
        """Same bet with itself should have correlation 1.0."""
        bet = make_bet("a", "game1", "spread", team="LAL")
        assert self.estimator.estimate_pairwise(bet, bet) == 1.0

    def test_spread_vs_total_same_game(self):
        """Spread vs total in same game: 0.15."""
        spread = make_bet("a", "game1", "spread", team="LAL")
        total = make_bet("b", "game1", "total")
        assert self.estimator.estimate_pairwise(spread, total) == 0.15

    def test_moneyline_vs_spread_same_game(self):
        """Moneyline vs spread same game: 0.95."""
        ml = make_bet("a", "game1", "moneyline", team="LAL")
        sp = make_bet("b", "game1", "spread", team="LAL")
        assert self.estimator.estimate_pairwise(ml, sp) == 0.95

    def test_spread_vs_player_prop_same_team(self):
        """Spread vs player prop (same team): 0.30."""
        spread = make_bet("a", "game1", "spread", team="LAL")
        prop = make_bet("b", "game1", "player_prop", team="LAL")
        assert self.estimator.estimate_pairwise(spread, prop) == 0.30

    def test_spread_vs_player_prop_opp_team(self):
        """Spread vs player prop (opposing team): -0.25."""
        spread = make_bet("a", "game1", "spread", team="LAL")
        prop = make_bet("b", "game1", "player_prop", team="BOS")
        assert self.estimator.estimate_pairwise(spread, prop) == -0.25

    def test_total_vs_player_prop(self):
        """Total vs player prop (same game): 0.35."""
        total = make_bet("a", "game1", "total")
        prop = make_bet("b", "game1", "player_prop", team="LAL")
        assert self.estimator.estimate_pairwise(total, prop) == 0.35

    def test_player_prop_vs_player_prop_same_team(self):
        """Player prop vs player prop (same team): 0.20."""
        prop1 = make_bet("a", "game1", "player_prop", team="LAL")
        prop2 = make_bet("b", "game1", "player_prop", team="LAL")
        assert self.estimator.estimate_pairwise(prop1, prop2) == 0.20

    def test_player_prop_vs_player_prop_diff_teams(self):
        """Player prop vs player prop (different teams): 0.05."""
        prop1 = make_bet("a", "game1", "player_prop", team="LAL")
        prop2 = make_bet("b", "game1", "player_prop", team="BOS")
        assert self.estimator.estimate_pairwise(prop1, prop2) == 0.05

    def test_symmetry(self):
        """Correlation should be symmetric: corr(i,j) == corr(j,i)."""
        spread = make_bet("a", "game1", "spread", team="LAL")
        total = make_bet("b", "game1", "total")
        assert (self.estimator.estimate_pairwise(spread, total) ==
                self.estimator.estimate_pairwise(total, spread))


class TestCorrelationMatrix:
    """Tests for build_correlation_matrix method."""

    def setup_method(self):
        self.estimator = BetCorrelationEstimator()

    def test_matrix_is_symmetric(self):
        """Correlation matrix must be symmetric."""
        bets = [
            make_bet("a", "g1", "spread", team="LAL"),
            make_bet("b", "g1", "total"),
            make_bet("c", "g2", "moneyline", team="BOS"),
        ]
        corr = self.estimator.build_correlation_matrix(bets)
        assert np.allclose(corr, corr.T), "Correlation matrix is not symmetric"

    def test_matrix_is_psd(self):
        """Correlation matrix must be positive semi-definite."""
        bets = [
            make_bet("a", "g1", "spread", team="LAL"),
            make_bet("b", "g1", "total"),
            make_bet("c", "g1", "player_prop", team="LAL"),
            make_bet("d", "g2", "moneyline", team="BOS"),
        ]
        corr = self.estimator.build_correlation_matrix(bets)
        eigenvalues = np.linalg.eigvalsh(corr)
        assert np.all(eigenvalues >= -1e-8), f"Matrix has negative eigenvalues: {eigenvalues}"

    def test_diagonal_is_ones(self):
        """Diagonal entries must be 1.0."""
        bets = [
            make_bet("a", "g1", "spread"),
            make_bet("b", "g1", "total"),
        ]
        corr = self.estimator.build_correlation_matrix(bets)
        assert np.allclose(np.diag(corr), 1.0)

    def test_same_game_nonzero_offdiagonal(self):
        """Same-game bets must have non-zero off-diagonal entries."""
        bets = [
            make_bet("a", "g1", "spread", team="LAL"),
            make_bet("b", "g1", "total"),
        ]
        corr = self.estimator.build_correlation_matrix(bets)
        assert abs(corr[0, 1]) > 0.0

    def test_cross_game_zero_offdiagonal(self):
        """Cross-game bets must have zero correlation."""
        bets = [
            make_bet("a", "g1", "spread"),
            make_bet("b", "g2", "spread"),  # Different game
        ]
        corr = self.estimator.build_correlation_matrix(bets)
        assert corr[0, 1] == 0.0
        assert corr[1, 0] == 0.0

    def test_single_bet_is_identity(self):
        """Single bet → 1x1 identity matrix."""
        bets = [make_bet("a", "g1", "spread")]
        corr = self.estimator.build_correlation_matrix(bets)
        assert corr.shape == (1, 1)
        assert corr[0, 0] == 1.0

    def test_empty_input(self):
        """Empty bet list → empty matrix."""
        corr = self.estimator.build_correlation_matrix([])
        assert corr.shape == (0, 0)


class TestCovarianceMatrix:
    """Tests for build_covariance_matrix method."""

    def setup_method(self):
        self.estimator = BetCorrelationEstimator()

    def test_diagonal_is_variance(self):
        """Diagonal should be the variance of each bet's return."""
        bet = make_bet("a", "g1", "spread", model_prob=0.55, decimal_odds=1.909)
        bets = [bet]
        cov = self.estimator.build_covariance_matrix(bets)

        # Compute expected variance manually
        p = bet.model_prob
        d = bet.decimal_odds
        e_r = p * (d - 1) - (1 - p)
        e_r2 = p * (d - 1) ** 2 + (1 - p)
        expected_var = e_r2 - e_r ** 2

        assert abs(cov[0, 0] - expected_var) < 1e-10

    def test_covariance_matrix_is_psd(self):
        """Covariance matrix must be PSD."""
        bets = [
            make_bet("a", "g1", "spread", team="LAL"),
            make_bet("b", "g1", "total"),
            make_bet("c", "g2", "moneyline"),
        ]
        cov = self.estimator.build_covariance_matrix(bets)
        eigenvalues = np.linalg.eigvalsh(cov)
        assert np.all(eigenvalues >= -1e-8)

    def test_covariance_formula(self):
        """Cov_ij = corr_ij * sqrt(var_i * var_j)."""
        bets = [
            make_bet("a", "g1", "spread", team="LAL", model_prob=0.55, decimal_odds=1.909),
            make_bet("b", "g1", "total", model_prob=0.52, decimal_odds=1.95),
        ]
        corr = self.estimator.build_correlation_matrix(bets)
        cov = self.estimator.build_covariance_matrix(bets)

        # Check off-diagonal element
        expected_cov_01 = corr[0, 1] * np.sqrt(cov[0, 0] * cov[1, 1])
        assert abs(cov[0, 1] - expected_cov_01) < 1e-10
