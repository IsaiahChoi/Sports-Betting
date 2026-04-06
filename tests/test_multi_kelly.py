"""Tests for multi-bet Kelly optimization.

Verifies:
- Constraints are respected (sum, per-bet cap).
- Correlations reduce allocation for positively correlated bets.
- Uncorrelated fast approximation works correctly.
- Edge cases: empty, single bet, high correlation.
"""

import numpy as np
import pytest

from src.kelly.multi_kelly import multi_kelly_optimize, multi_kelly_uncorrelated


class TestMultiKellyOptimize:
    """Tests for the full correlated multi-Kelly optimizer."""

    def test_total_exposure_constraint(self):
        """Total allocation must not exceed max_total."""
        probs = np.array([0.6, 0.55, 0.58])
        odds = np.array([2.0, 2.0, 2.0])
        corr = np.eye(3)
        max_total = 0.25

        f = multi_kelly_optimize(probs, odds, corr, max_total=max_total, n_scenarios=5000, seed=42)
        assert f.sum() <= max_total + 1e-6

    def test_per_bet_cap(self):
        """No individual bet should exceed max_per_bet."""
        probs = np.array([0.7, 0.7])
        odds = np.array([2.0, 2.0])
        corr = np.eye(2)
        max_per_bet = 0.05

        f = multi_kelly_optimize(probs, odds, corr, max_per_bet=max_per_bet, n_scenarios=5000, seed=42)
        assert (f <= max_per_bet + 1e-6).all()

    def test_all_non_negative(self):
        """All allocations must be non-negative."""
        probs = np.array([0.6, 0.55, 0.40])  # Last bet is negative EV
        odds = np.array([2.0, 1.909, 2.0])
        corr = np.eye(3)

        f = multi_kelly_optimize(probs, odds, corr, n_scenarios=5000, seed=42)
        assert (f >= -1e-6).all()

    def test_high_correlation_reduces_total(self):
        """Highly correlated bets should produce less total allocation than independent ones."""
        probs = np.array([0.6, 0.6])
        odds = np.array([2.0, 2.0])

        # Uncorrelated
        corr_indep = np.eye(2)
        f_indep = multi_kelly_optimize(probs, odds, corr_indep, n_scenarios=5000, seed=42)

        # Nearly perfectly correlated (essentially the same bet)
        corr_high = np.array([[1.0, 0.99], [0.99, 1.0]])
        f_corr = multi_kelly_optimize(probs, odds, corr_high, n_scenarios=5000, seed=42)

        # Highly correlated bets should not oversize relative to independence
        # The correlated total should be less than or approximately equal to independent total
        assert f_corr.sum() <= f_indep.sum() + 0.05  # Allow small tolerance

    def test_empty_input(self):
        """Empty input should return empty array."""
        f = multi_kelly_optimize(np.array([]), np.array([]), np.zeros((0, 0)), n_scenarios=100)
        assert len(f) == 0

    def test_single_bet_reduces_to_single_kelly(self):
        """Single bet should give approximately single Kelly result."""
        from src.kelly.single_kelly import kelly_criterion
        p = 0.6
        odds = 2.0
        f_single = kelly_criterion(p, odds)
        max_per_bet = min(f_single + 0.01, 0.20)

        f = multi_kelly_optimize(
            np.array([p]),
            np.array([odds]),
            np.array([[1.0]]),
            max_per_bet=max_per_bet,
            max_total=max_per_bet,
            n_scenarios=5000,
            seed=42,
        )
        assert len(f) == 1
        assert abs(f[0] - min(f_single, max_per_bet)) < 0.01

    def test_negative_ev_bets_get_low_allocation(self):
        """Negative EV bets should receive minimal allocation."""
        probs = np.array([0.4, 0.6])  # First bet is neg EV
        odds = np.array([2.0, 2.0])
        corr = np.eye(2)

        f = multi_kelly_optimize(probs, odds, corr, n_scenarios=5000, seed=42)
        # Negative EV bet should not get much allocation
        assert f[0] < f[1] or f[0] < 0.01


class TestMultiKellyUncorrelated:
    """Tests for the fast uncorrelated approximation."""

    def test_sum_constraint(self):
        """Sum should not exceed max_total."""
        probs = np.array([0.6, 0.55, 0.58, 0.62])
        odds = np.array([2.0, 2.0, 2.0, 2.0])

        f = multi_kelly_uncorrelated(probs, odds, max_total=0.25)
        assert f.sum() <= 0.25 + 1e-9

    def test_per_bet_cap(self):
        """No bet exceeds max_per_bet."""
        probs = np.array([0.8, 0.9])
        odds = np.array([2.0, 2.0])

        f = multi_kelly_uncorrelated(probs, odds, max_per_bet=0.05)
        assert (f <= 0.05 + 1e-9).all()

    def test_scales_down_proportionally(self):
        """When sum > max_total, scales all down maintaining proportions."""
        probs = np.array([0.7, 0.7, 0.7])
        odds = np.array([2.0, 2.0, 2.0])
        max_total = 0.1

        f = multi_kelly_uncorrelated(probs, odds, max_per_bet=0.5, max_total=max_total)
        assert f.sum() <= max_total + 1e-9
        # Should be equal weights since all bets are identical
        if f.sum() > 1e-6:
            assert abs(f[0] - f[1]) < 1e-9

    def test_negative_ev_gets_zero(self):
        """Negative EV bets get zero allocation."""
        probs = np.array([0.4, 0.6])
        odds = np.array([2.0, 2.0])

        f = multi_kelly_uncorrelated(probs, odds)
        assert f[0] == 0.0
        assert f[1] > 0.0

    def test_empty_input(self):
        """Empty input should return empty array."""
        f = multi_kelly_uncorrelated(np.array([]), np.array([]))
        assert len(f) == 0

    def test_consistent_with_single_kelly(self):
        """Single bet should match single Kelly (within max_per_bet cap)."""
        from src.kelly.single_kelly import kelly_criterion
        p, odds = 0.6, 2.0
        f_single = kelly_criterion(p, odds)

        f = multi_kelly_uncorrelated(np.array([p]), np.array([odds]),
                                     max_per_bet=1.0, max_total=1.0)
        assert abs(f[0] - f_single) < 1e-12
