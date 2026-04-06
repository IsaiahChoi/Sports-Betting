"""Odds format conversion utilities for sports betting.

This module provides functions to convert between American, decimal, and
implied probability formats, as well as vig removal from market prices.

All functions follow standard sports betting conventions:
- American odds: e.g., -110, +150
- Decimal odds: e.g., 1.909, 2.5
- Implied probability: e.g., 0.524, 0.400
"""

from __future__ import annotations


def american_to_decimal(american: float) -> float:
    """Convert American odds to decimal odds.

    American odds represent the profit on a 100-unit wager (positive) or
    the amount needed to wager to win 100 units (negative).

    Args:
        american: American odds value. Must not be zero. Positive values
            indicate an underdog (profit > stake); negative values indicate
            a favorite (stake > potential profit).

    Returns:
        Decimal odds representing total payout per unit staked (including
        stake return). Always >= 1.0 for valid odds.

    Raises:
        ValueError: If american == 0, which is not a valid odds value.

    Examples:
        >>> american_to_decimal(-110)
        1.9090909090909092
        >>> american_to_decimal(150)
        2.5
        >>> american_to_decimal(-200)
        1.5
        >>> american_to_decimal(100)
        2.0
    """
    if american == 0:
        raise ValueError(
            "American odds of 0 are invalid. Use positive values for underdogs "
            "and negative values for favorites."
        )
    if american < 0:
        return 1.0 + 100.0 / abs(american)
    else:
        return 1.0 + american / 100.0


def decimal_to_american(decimal: float) -> float:
    """Convert decimal odds to American odds.

    Args:
        decimal: Decimal odds value. Must be > 1.0 for valid odds (a decimal
            of exactly 1.0 means no profit possible).

    Returns:
        American odds. Positive if decimal >= 2.0, negative if decimal < 2.0.

    Raises:
        ValueError: If decimal <= 1.0 (impossible odds).

    Examples:
        >>> decimal_to_american(2.5)
        150.0
        >>> decimal_to_american(1.9090909090909092)
        -110.0
        >>> decimal_to_american(1.5)
        -200.0
        >>> decimal_to_american(2.0)
        100.0
    """
    if decimal <= 1.0:
        raise ValueError(
            f"Decimal odds must be > 1.0 (got {decimal}). "
            "A decimal of 1.0 implies no potential profit."
        )
    if decimal >= 2.0:
        return (decimal - 1.0) * 100.0
    else:
        return -100.0 / (decimal - 1.0)


def decimal_to_implied_prob(decimal: float) -> float:
    """Convert decimal odds to implied probability (including vig).

    The implied probability is what the bookmaker's odds imply about the
    true probability of the outcome. Note: implied probabilities from
    a two-sided market will sum to > 1.0 due to the bookmaker's vig.

    Args:
        decimal: Decimal odds value. Must be > 1.0.

    Returns:
        Implied probability in [0, 1]. Note this includes the bookmaker's
        margin, so it overstates the true probability.

    Raises:
        ValueError: If decimal <= 0.

    Examples:
        >>> decimal_to_implied_prob(2.0)
        0.5
        >>> decimal_to_implied_prob(1.909)
        0.5236...
        >>> decimal_to_implied_prob(4.0)
        0.25
    """
    if decimal <= 0:
        raise ValueError(f"Decimal odds must be positive (got {decimal}).")
    return 1.0 / decimal


def implied_prob_to_decimal(prob: float) -> float:
    """Convert implied probability to decimal odds.

    Args:
        prob: Implied probability in (0, 1). Must be strictly positive and
            strictly less than 1.

    Returns:
        Decimal odds corresponding to this probability.

    Raises:
        ValueError: If prob is not in (0, 1).

    Examples:
        >>> implied_prob_to_decimal(0.5)
        2.0
        >>> implied_prob_to_decimal(0.25)
        4.0
        >>> implied_prob_to_decimal(0.6667)
        1.50007...
    """
    if prob <= 0 or prob >= 1:
        raise ValueError(
            f"Probability must be in (0, 1) exclusive (got {prob})."
        )
    return 1.0 / prob


def remove_vig(probs: list[float]) -> list[float]:
    """Remove bookmaker vig from a set of implied probabilities.

    Bookmakers offer odds such that the sum of implied probabilities
    exceeds 1.0 (the overround or vig). This function normalizes the
    probabilities to sum to exactly 1.0, yielding fair-value probabilities.

    Args:
        probs: List of implied probabilities extracted from bookmaker odds.
            These should sum to > 1.0 when vig is present. All values must
            be positive.

    Returns:
        List of vig-removed (fair) probabilities that sum to exactly 1.0.

    Raises:
        ValueError: If any probability is <= 0 or the list is empty.

    Examples:
        >>> remove_vig([0.55, 0.55])
        [0.5, 0.5]
        >>> remove_vig([0.524, 0.524])
        [0.5, 0.5]
        >>> remove_vig([0.40, 0.35, 0.30])  # 3-way market
        [0.380..., 0.333..., 0.285...]
    """
    if not probs:
        raise ValueError("Probability list cannot be empty.")
    if any(p <= 0 for p in probs):
        raise ValueError(f"All probabilities must be positive (got {probs}).")

    total = sum(probs)
    return [p / total for p in probs]
