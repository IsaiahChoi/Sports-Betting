"""Portfolio constraint enforcement for sports betting capital allocation.

Implements a cascading constraint system modeled after trading desk risk limits:
1. Per-bet position cap (analogous to single-name concentration limits).
2. Per-game exposure cap (same-game correlation risk control).
3. Per-sport exposure cap (sector concentration limit).
4. Total gross exposure cap (overall leverage control).
5. Minimum bet size filter (execution cost filter).

This mirrors how hedge funds manage position limits, factor concentrations,
and gross/net exposures — applied to the sports betting domain.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.bet_modeling.bet import Bet


class PortfolioConstraints:
    """Applies a cascading set of portfolio constraints to raw optimization weights.

    The constraints are applied in order, each potentially scaling down
    the previous result. This ensures all constraints are respected
    simultaneously.

    Attributes:
        max_per_bet: Maximum fraction of bankroll on any single bet.
        max_per_game: Maximum total fraction across all bets in the same game.
        max_per_sport: Maximum total fraction across all bets in the same sport.
        max_total_exposure: Maximum total bankroll fraction staked.
        max_correlated_exposure: Maximum exposure in any correlation group.
        min_bet_size: Minimum bet size (below this, don't bet — not worth it).

    Examples:
        >>> constraints = PortfolioConstraints(
        ...     max_per_bet=0.05,
        ...     max_per_game=0.10,
        ...     max_per_sport=0.20,
        ...     max_total_exposure=0.25,
        ... )
        >>> adjusted_weights = constraints.apply(bets, raw_weights)
    """

    def __init__(
        self,
        max_per_bet: float = 0.05,
        max_per_game: float = 0.10,
        max_per_sport: float = 0.20,
        max_total_exposure: float = 0.25,
        max_correlated_exposure: float = 0.15,
        min_bet_size: float = 0.005,
    ) -> None:
        """Initialize portfolio constraint parameters.

        Args:
            max_per_bet: Maximum fraction of bankroll on any single bet.
                Default: 0.05 (5%). Prevents over-concentration on a single edge.
            max_per_game: Maximum total exposure across all bets in the same
                game. Default: 0.10 (10%). Controls within-game correlation risk.
            max_per_sport: Maximum total exposure in any single sport.
                Default: 0.20 (20%). Prevents sector concentration.
            max_total_exposure: Maximum total bankroll staked at once.
                Default: 0.25 (25%). Hard overall leverage cap.
            max_correlated_exposure: Maximum exposure in any correlation group.
                Default: 0.15 (15%). Additional correlated-bet risk control.
            min_bet_size: Bets below this fraction are zeroed out.
                Default: 0.005 (0.5%). Removes noise-level positions.
        """
        self.max_per_bet = max_per_bet
        self.max_per_game = max_per_game
        self.max_per_sport = max_per_sport
        self.max_total_exposure = max_total_exposure
        self.max_correlated_exposure = max_correlated_exposure
        self.min_bet_size = min_bet_size

    def apply(
        self,
        bets: list[Bet],
        raw_weights: np.ndarray,
    ) -> np.ndarray:
        """Apply all portfolio constraints to raw optimization weights.

        Applies constraints in cascade:
        1. Clip each weight to [0, max_per_bet].
        2. For each game: scale down if total game exposure > max_per_game.
        3. For each sport: scale down if total sport exposure > max_per_sport.
        4. Scale all weights if total > max_total_exposure.
        5. Zero out weights below min_bet_size.

        Args:
            bets: List of Bet objects (same order as raw_weights).
            raw_weights: Raw weights from an optimizer, shape (n_bets,).

        Returns:
            Adjusted weight vector with all constraints satisfied.

        Examples:
            >>> adjusted = constraints.apply(bets, np.array([0.08, 0.04, 0.05]))
            >>> adjusted.max() <= 0.05
            True
            >>> adjusted.sum() <= 0.25
            True
        """
        if len(bets) == 0:
            return np.array([])

        raw_weights = np.asarray(raw_weights, dtype=float)
        weights = raw_weights.copy()

        # Step 1: Clip to [0, max_per_bet]
        weights = np.clip(weights, 0.0, self.max_per_bet)

        # Step 2: Per-game exposure cap
        weights = self._apply_group_cap(
            bets=bets,
            weights=weights,
            group_key="game_id",
            cap=self.max_per_game,
        )

        # Step 3: Per-sport exposure cap
        weights = self._apply_group_cap(
            bets=bets,
            weights=weights,
            group_key="sport",
            cap=self.max_per_sport,
        )

        # Step 4: Total exposure cap
        total = weights.sum()
        if total > self.max_total_exposure:
            weights = weights * (self.max_total_exposure / total)

        # Step 5: Zero out tiny positions
        weights[weights < self.min_bet_size] = 0.0

        # Re-check total after zeroing (edge case: total could now be fine)
        return weights

    def report(
        self,
        bets: list[Bet],
        weights: np.ndarray,
    ) -> pd.DataFrame:
        """Generate a constraint utilization report for the current portfolio.

        Shows exposure by game, sport, and overall portfolio to help identify
        concentration risks.

        Args:
            bets: List of Bet objects.
            weights: Current weight vector.

        Returns:
            DataFrame showing exposure breakdown with columns:
            - group_type: "game", "sport", or "total".
            - group_name: The game_id, sport name, or "TOTAL".
            - exposure: Total weight in this group.
            - cap: The constraint cap for this group.
            - utilization_pct: exposure / cap * 100.
            - n_bets: Number of active bets in this group.

        Examples:
            >>> report = constraints.report(bets, weights)
            >>> "TOTAL" in report["group_name"].values
            True
        """
        if len(bets) == 0 or len(weights) == 0:
            return pd.DataFrame()

        weights = np.asarray(weights, dtype=float)
        records = []

        # Per-game exposures
        game_ids = [b.game_id for b in bets]
        unique_games = list(dict.fromkeys(game_ids))
        for game_id in unique_games:
            mask = np.array([b.game_id == game_id for b in bets])
            game_exposure = float(weights[mask].sum())
            n_active = int(np.sum(weights[mask] > self.min_bet_size))
            if game_exposure > 0.001:
                records.append({
                    "group_type": "game",
                    "group_name": game_id,
                    "exposure": game_exposure,
                    "cap": self.max_per_game,
                    "utilization_pct": game_exposure / self.max_per_game * 100,
                    "n_bets": n_active,
                })

        # Per-sport exposures
        sports = [b.sport for b in bets]
        unique_sports = list(dict.fromkeys(sports))
        for sport in unique_sports:
            mask = np.array([b.sport == sport for b in bets])
            sport_exposure = float(weights[mask].sum())
            n_active = int(np.sum(weights[mask] > self.min_bet_size))
            if sport_exposure > 0.001:
                records.append({
                    "group_type": "sport",
                    "group_name": sport,
                    "exposure": sport_exposure,
                    "cap": self.max_per_sport,
                    "utilization_pct": sport_exposure / self.max_per_sport * 100,
                    "n_bets": n_active,
                })

        # Total
        total_exposure = float(weights.sum())
        n_active_total = int(np.sum(weights > self.min_bet_size))
        records.append({
            "group_type": "total",
            "group_name": "TOTAL",
            "exposure": total_exposure,
            "cap": self.max_total_exposure,
            "utilization_pct": total_exposure / self.max_total_exposure * 100,
            "n_bets": n_active_total,
        })

        # Summary stats
        records.append({
            "group_type": "summary",
            "group_name": "MAX_SINGLE_BET",
            "exposure": float(weights.max()) if len(weights) > 0 else 0.0,
            "cap": self.max_per_bet,
            "utilization_pct": float(weights.max()) / self.max_per_bet * 100 if len(weights) > 0 else 0.0,
            "n_bets": n_active_total,
        })

        return pd.DataFrame(records)

    def _apply_group_cap(
        self,
        bets: list[Bet],
        weights: np.ndarray,
        group_key: str,
        cap: float,
    ) -> np.ndarray:
        """Apply a group exposure cap by proportionally scaling down overweight groups.

        Args:
            bets: List of Bet objects.
            weights: Current weights.
            group_key: Attribute name on Bet to group by ("game_id" or "sport").
            cap: Maximum allowed exposure per group.

        Returns:
            Updated weights with group caps enforced.
        """
        weights = weights.copy()
        groups = [getattr(b, group_key) for b in bets]
        unique_groups = list(dict.fromkeys(groups))

        for group in unique_groups:
            mask = np.array([g == group for g in groups])
            group_total = weights[mask].sum()

            if group_total > cap:
                scale = cap / group_total
                weights[mask] *= scale

        return weights
