"""Tests for odds conversion utility functions.

Verifies:
- american_to_decimal for favorites and underdogs.
- decimal_to_american and round-trip accuracy.
- remove_vig normalization.
- Edge cases and error handling.
"""

import math
import pytest

from src.utils.odds_utils import (
    american_to_decimal,
    decimal_to_american,
    decimal_to_implied_prob,
    implied_prob_to_decimal,
    remove_vig,
)


class TestAmericanToDecimal:
    """Tests for american_to_decimal conversion."""

    def test_minus_110_standard_line(self):
        """Standard -110 odds (typical spread/total line)."""
        result = american_to_decimal(-110)
        assert abs(result - 1.9090909090909092) < 1e-9

    def test_plus_150_underdog(self):
        """Positive American odds (underdog)."""
        assert american_to_decimal(150) == 2.5

    def test_plus_100_even_money(self):
        """Even money: +100 → decimal 2.0."""
        assert american_to_decimal(100) == 2.0

    def test_minus_200_heavy_favorite(self):
        """Heavy favorite: -200 → decimal 1.5."""
        assert american_to_decimal(-200) == 1.5

    def test_minus_110_formula(self):
        """Formula verification: 1 + 100/110 = 1.909..."""
        result = american_to_decimal(-110)
        expected = 1 + 100 / 110
        assert abs(result - expected) < 1e-12

    def test_plus_300(self):
        """Big underdog: +300 → decimal 4.0."""
        assert american_to_decimal(300) == 4.0

    def test_zero_raises_value_error(self):
        """American odds of 0 should raise ValueError."""
        with pytest.raises(ValueError):
            american_to_decimal(0)

    def test_large_underdog(self):
        """Very large underdog: +1000 → 11.0."""
        assert american_to_decimal(1000) == 11.0


class TestDecimalToAmerican:
    """Tests for decimal_to_american conversion."""

    def test_2_5_gives_plus_150(self):
        """Decimal 2.5 → American +150."""
        assert decimal_to_american(2.5) == 150.0

    def test_1_909_gives_approx_minus_110(self):
        """Decimal 1.909 → approximately -110."""
        result = decimal_to_american(1.9090909090909092)
        assert abs(result - (-110.0)) < 1e-6

    def test_1_5_gives_minus_200(self):
        """Decimal 1.5 → American -200."""
        assert decimal_to_american(1.5) == -200.0

    def test_2_0_gives_100(self):
        """Decimal 2.0 → American +100 (even money)."""
        assert decimal_to_american(2.0) == 100.0

    def test_decimal_leq_1_raises(self):
        """Decimal <= 1.0 should raise ValueError."""
        with pytest.raises(ValueError):
            decimal_to_american(1.0)
        with pytest.raises(ValueError):
            decimal_to_american(0.5)

    def test_roundtrip_negative_american(self):
        """Round-trip: american → decimal → american for favorites."""
        for american in [-110, -150, -200, -300, -120]:
            decimal = american_to_decimal(american)
            recovered = decimal_to_american(decimal)
            assert abs(recovered - american) < 1e-8, f"Round-trip failed for {american}"

    def test_roundtrip_positive_american(self):
        """Round-trip: american → decimal → american for underdogs."""
        for american in [100, 110, 150, 200, 300, 500]:
            decimal = american_to_decimal(american)
            recovered = decimal_to_american(decimal)
            assert abs(recovered - american) < 1e-8, f"Round-trip failed for {american}"


class TestDecimalToImpliedProb:
    """Tests for decimal_to_implied_prob."""

    def test_2_0_gives_0_5(self):
        """Decimal 2.0 → implied prob 0.5."""
        assert decimal_to_implied_prob(2.0) == 0.5

    def test_4_0_gives_0_25(self):
        """Decimal 4.0 → implied prob 0.25."""
        assert decimal_to_implied_prob(4.0) == 0.25

    def test_1_909_gives_approx_0_524(self):
        """Standard line: 1.909 → ≈ 52.4%."""
        result = decimal_to_implied_prob(1.9090909090909092)
        assert abs(result - (110 / 210)) < 1e-9

    def test_inverse_of_implied_prob_to_decimal(self):
        """Verify inverse relationship."""
        prob = 0.65
        decimal = implied_prob_to_decimal(prob)
        recovered = decimal_to_implied_prob(decimal)
        assert abs(recovered - prob) < 1e-12


class TestImpliedProbToDecimal:
    """Tests for implied_prob_to_decimal."""

    def test_0_5_gives_2_0(self):
        """Prob 0.5 → decimal 2.0."""
        assert implied_prob_to_decimal(0.5) == 2.0

    def test_0_25_gives_4_0(self):
        """Prob 0.25 → decimal 4.0."""
        assert implied_prob_to_decimal(0.25) == 4.0

    def test_invalid_prob_zero(self):
        """Probability of 0 should raise ValueError."""
        with pytest.raises(ValueError):
            implied_prob_to_decimal(0.0)

    def test_invalid_prob_one(self):
        """Probability of 1 should raise ValueError."""
        with pytest.raises(ValueError):
            implied_prob_to_decimal(1.0)

    def test_invalid_prob_greater_than_one(self):
        """Probability > 1 should raise ValueError."""
        with pytest.raises(ValueError):
            implied_prob_to_decimal(1.5)


class TestRemoveVig:
    """Tests for remove_vig normalization."""

    def test_symmetric_juice_normalizes_to_50_50(self):
        """[0.55, 0.55] → [0.5, 0.5]."""
        result = remove_vig([0.55, 0.55])
        assert len(result) == 2
        assert abs(result[0] - 0.5) < 1e-12
        assert abs(result[1] - 0.5) < 1e-12

    def test_symmetric_110_lines(self):
        """Both sides at -110 (overround = 110/210 * 2 = 1.048)."""
        prob_110 = 1 / american_to_decimal(-110)
        result = remove_vig([prob_110, prob_110])
        assert abs(result[0] - 0.5) < 1e-9
        assert abs(sum(result) - 1.0) < 1e-12

    def test_sum_is_one(self):
        """Vig-removed probabilities must sum to 1."""
        probs = [0.40, 0.35, 0.30]
        result = remove_vig(probs)
        assert abs(sum(result) - 1.0) < 1e-12

    def test_proportions_preserved(self):
        """Relative proportions are preserved after vig removal."""
        probs = [0.60, 0.40]
        result = remove_vig(probs)
        assert abs(result[0] / result[1] - 60 / 40) < 1e-9

    def test_empty_list_raises(self):
        """Empty list should raise ValueError."""
        with pytest.raises(ValueError):
            remove_vig([])

    def test_negative_prob_raises(self):
        """Non-positive probabilities should raise ValueError."""
        with pytest.raises(ValueError):
            remove_vig([0.5, -0.1])

    def test_single_market(self):
        """Single market (certainty) → [1.0]."""
        result = remove_vig([0.8])
        assert abs(result[0] - 1.0) < 1e-12

    def test_three_way_market(self):
        """Three-way market sums to 1."""
        probs = [0.40, 0.35, 0.30]  # Sum = 1.05 (5% overround)
        result = remove_vig(probs)
        assert abs(sum(result) - 1.0) < 1e-12
        assert len(result) == 3
