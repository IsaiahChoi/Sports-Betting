"""Tests for single-bet Kelly criterion implementations.

Verifies:
- kelly_criterion exact values.
- Negative EV → zero stake.
- fractional_kelly scaling.
- kelly_expected_log_growth properties.
- Edge cases.
"""

import math
import numpy as np
import pytest

from src.kelly.single_kelly import (
    kelly_criterion,
    fractional_kelly,
    kelly_expected_log_growth,
)


class TestKellyCriterion:
    """Tests for the full Kelly criterion formula."""

    def test_60pct_even_money(self):
        """Classic example: p=0.6, odds=2.0 → f*=0.2."""
        result = kelly_criterion(0.6, 2.0)
        assert abs(result - 0.2) < 1e-12, f"Expected 0.2, got {result}"

    def test_40pct_even_money_negative_ev(self):
        """Negative EV bet: p=0.4, odds=2.0.
        f* = (0.4*2 - 1)/(2-1) = -0.2 → clipped to 0.
        """
        result = kelly_criterion(0.4, 2.0)
        assert result == 0.0, f"Expected 0.0, got {result}"

    def test_50pct_even_money_zero_ev(self):
        """Fair bet: p=0.5, odds=2.0 → f*=0.0."""
        result = kelly_criterion(0.5, 2.0)
        assert result == 0.0

    def test_formula_derivation(self):
        """Verify formula: f* = (p*odds - 1) / (odds - 1)."""
        p = 0.55
        odds = 1.909
        expected = (p * odds - 1) / (odds - 1)
        result = kelly_criterion(p, odds)
        assert abs(result - max(0, expected)) < 1e-12

    def test_standard_spread_bet(self):
        """Standard -110 spread bet with 3% edge: p=0.554 ≈ 0.524 + 0.03."""
        p = 0.554
        odds = 1.9090909090909092  # -110
        result = kelly_criterion(p, odds)
        # Formula: (0.554 * 1.909 - 1) / 0.909
        expected = (p * odds - 1) / (odds - 1)
        assert abs(result - max(0, expected)) < 1e-10
        assert result > 0  # Should be positive EV

    def test_invalid_prob_zero(self):
        """Probability of 0 is invalid."""
        with pytest.raises(ValueError):
            kelly_criterion(0.0, 2.0)

    def test_invalid_prob_one(self):
        """Probability of 1 is invalid."""
        with pytest.raises(ValueError):
            kelly_criterion(1.0, 2.0)

    def test_invalid_odds_leq_one(self):
        """Odds <= 1 is invalid."""
        with pytest.raises(ValueError):
            kelly_criterion(0.6, 1.0)
        with pytest.raises(ValueError):
            kelly_criterion(0.6, 0.5)

    def test_large_edge_capped_to_one(self):
        """Very large edge should not exceed 1 (theoretical max)."""
        result = kelly_criterion(0.99, 2.0)
        assert 0 <= result <= 1.0

    def test_monotone_in_prob(self):
        """Kelly fraction increases with win probability."""
        odds = 2.0
        results = [kelly_criterion(p, odds) for p in [0.51, 0.55, 0.60, 0.70]]
        assert results == sorted(results)

    def test_non_negative(self):
        """Kelly fraction is always non-negative."""
        for p in [0.3, 0.5, 0.6, 0.8]:
            for odds in [1.5, 2.0, 3.0]:
                assert kelly_criterion(p, odds) >= 0.0


class TestFractionalKelly:
    """Tests for fractional Kelly sizing."""

    def test_quarter_kelly(self):
        """Quarter Kelly: 0.25 * 0.2 = 0.05."""
        result = fractional_kelly(0.6, 2.0, fraction=0.25)
        assert abs(result - 0.05) < 1e-12

    def test_half_kelly(self):
        """Half Kelly: 0.5 * 0.2 = 0.1."""
        result = fractional_kelly(0.6, 2.0, fraction=0.5)
        assert abs(result - 0.1) < 1e-12

    def test_full_kelly(self):
        """Fraction=1.0 equals full Kelly."""
        result = fractional_kelly(0.6, 2.0, fraction=1.0)
        assert abs(result - kelly_criterion(0.6, 2.0)) < 1e-12

    def test_negative_ev_stays_zero(self):
        """Negative EV bet → 0 regardless of fraction."""
        result = fractional_kelly(0.4, 2.0, fraction=0.25)
        assert result == 0.0

    def test_invalid_fraction_zero(self):
        """Fraction of 0 is invalid."""
        with pytest.raises(ValueError):
            fractional_kelly(0.6, 2.0, fraction=0.0)

    def test_invalid_fraction_negative(self):
        """Negative fraction is invalid."""
        with pytest.raises(ValueError):
            fractional_kelly(0.6, 2.0, fraction=-0.1)

    def test_always_non_negative(self):
        """Fractional Kelly never returns negative value."""
        for p in [0.3, 0.5, 0.6, 0.9]:
            result = fractional_kelly(p, 2.0, 0.25)
            assert result >= 0.0


class TestKellyExpectedLogGrowth:
    """Tests for kelly_expected_log_growth function."""

    def test_at_kelly_optimum_is_maximum(self):
        """G(f*) is greater than G(0) and G(2*f*)."""
        p, odds = 0.6, 2.0
        f_star = kelly_criterion(p, odds)

        g_at_zero = 0.0  # by definition
        g_at_optimum = kelly_expected_log_growth(p, odds, f_star)
        g_at_2x = kelly_expected_log_growth(p, odds, min(2 * f_star, 0.98))

        assert g_at_optimum > g_at_zero
        assert g_at_optimum > g_at_2x

    def test_zero_stake_gives_zero_growth(self):
        """No stake → no growth."""
        # f=0 gives log(1 + 0) and log(1 - 0) = 0 for both terms... wait
        # Actually G(0) = p*log(1) + (1-p)*log(1) = 0. True!
        g = kelly_expected_log_growth(0.6, 2.0, 0.0)
        assert g == 0.0

    def test_overbetting_gives_negative_growth(self):
        """Betting 2x Kelly results in negative expected growth."""
        p, odds = 0.6, 2.0
        f_star = kelly_criterion(p, odds)
        g = kelly_expected_log_growth(p, odds, min(2 * f_star + 0.01, 0.98))
        assert g < 0.0  # Overbetting destroys long-run capital

    def test_growth_is_concave(self):
        """G(f) is concave: G(0.5*(f1+f2)) >= 0.5*(G(f1) + G(f2))."""
        p, odds = 0.6, 2.0
        f1, f2 = 0.05, 0.35
        g_mid = kelly_expected_log_growth(p, odds, (f1 + f2) / 2)
        g_avg = 0.5 * (kelly_expected_log_growth(p, odds, f1) +
                       kelly_expected_log_growth(p, odds, f2))
        assert g_mid >= g_avg - 1e-10  # Allow tiny numerical error

    def test_invalid_f_geq_one(self):
        """Stake fraction >= 1 is invalid (would guarantee ruin)."""
        with pytest.raises(ValueError):
            kelly_expected_log_growth(0.6, 2.0, 1.0)

    def test_known_value_at_kelly(self):
        """Verify G(f*) for p=0.6, odds=2.0: f*=0.2."""
        p, odds, f = 0.6, 2.0, 0.2
        expected = p * math.log(1 + f * (odds - 1)) + (1 - p) * math.log(1 - f)
        result = kelly_expected_log_growth(p, odds, f)
        assert abs(result - expected) < 1e-12
