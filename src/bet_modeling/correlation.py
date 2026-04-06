"""Bet-to-bet correlation estimation for portfolio construction.

Within-game bets are correlated because they share the same underlying
game outcome. This module provides heuristic correlation estimates based
on bet market types and team relationships, along with tools to build
a full correlation/covariance matrix for multi-bet portfolio optimization.

The correlation structure is based on empirical observation:
- Moneyline and spread on the same team are nearly perfectly correlated (0.95).
- Spread and total within a game are weakly positively correlated (0.15),
  as favorites winning big tends to push totals upward slightly.
- Player props on the same team are positively correlated (0.20) due to
  shared game script effects.
- Cross-game bets are assumed independent (0.0).
"""

from __future__ import annotations

from typing import Optional
import warnings

import numpy as np
import yaml

from src.bet_modeling.bet import Bet


class BetCorrelationEstimator:
    """Estimates pairwise correlations between bets for portfolio optimization.

    Uses a heuristic rule-based approach based on market type, game ID,
    and team information. Correlation values can be overridden via config.

    The class also provides methods to build full correlation and covariance
    matrices with guaranteed positive semi-definiteness (via eigenvalue clipping).

    Attributes:
        config: Dictionary of correlation parameters loaded from config file.

    Examples:
        >>> estimator = BetCorrelationEstimator()
        >>> corr = estimator.estimate_pairwise(spread_bet, total_bet)
        >>> corr
        0.15  # same game, spread vs total
        >>> corr_matrix = estimator.build_correlation_matrix([bet1, bet2, bet3])
        >>> corr_matrix.shape
        (3, 3)
    """

    # Default correlation parameters (overridden by config if available)
    DEFAULTS = {
        "same_game_spread_total": 0.15,
        "same_game_spread_player_prop_same_team": 0.30,
        "same_game_spread_player_prop_opp_team": -0.25,
        "same_game_total_player_prop": 0.35,
        "same_game_player_prop_same_team": 0.20,
        "same_game_player_prop_diff_team": 0.05,
        "same_game_moneyline_spread": 0.95,
        "cross_game_default": 0.0,
        "same_game_default": 0.10,
    }

    def __init__(self, config_path: Optional[str] = None) -> None:
        """Initialize the correlation estimator.

        Args:
            config_path: Optional path to YAML config file. If provided,
                correlation parameters will be loaded from the file's
                'correlation' section. Defaults to built-in values.

        Examples:
            >>> estimator = BetCorrelationEstimator()
            >>> estimator = BetCorrelationEstimator("config/default.yaml")
        """
        self.config = dict(self.DEFAULTS)
        if config_path is not None:
            try:
                with open(config_path, "r") as f:
                    full_config = yaml.safe_load(f)
                if "correlation" in full_config:
                    self.config.update(full_config["correlation"])
            except (FileNotFoundError, KeyError) as e:
                warnings.warn(
                    f"Could not load correlation config from {config_path}: {e}. "
                    "Using defaults.",
                    UserWarning,
                )

    def estimate_pairwise(self, bet_i: Bet, bet_j: Bet) -> float:
        """Estimate the correlation between two bets' outcomes.

        Applies a rule-based heuristic:
        - Cross-game bets: assumed independent (0.0).
        - Same-game bets: correlation depends on market type pair.

        The correlations are empirical approximations. Key intuitions:
        - ML/spread same team: ~0.95 (essentially the same outcome).
        - Spread vs total same game: ~0.15 (favorites covering pushes totals).
        - Player props within team: ~0.20 (shared game script).
        - Player props across teams: ~0.05 (near-independent).

        Args:
            bet_i: First bet.
            bet_j: Second bet.

        Returns:
            Estimated correlation coefficient in [-1, 1]. Returns 0.0 for
            same bet (handled by diagonal), but caller should ensure i != j.

        Examples:
            >>> estimator.estimate_pairwise(spread_bet, total_bet)
            0.15
            >>> estimator.estimate_pairwise(lakers_spread, celtics_game_bet)
            0.0  # different game
        """
        # Same bet → perfect correlation (handled in matrix diagonal)
        if bet_i.bet_id == bet_j.bet_id:
            return 1.0

        # Cross-game: assume independence
        if bet_i.game_id != bet_j.game_id:
            return self.config.get("cross_game_default", 0.0)

        # Same game: use market-type-based rules
        mi = bet_i.market_type
        mj = bet_j.market_type

        # Normalize order for lookup (so we check (spread, total) and (total, spread) the same)
        types = tuple(sorted([mi, mj]))

        if types == ("spread", "total"):
            return self.config["same_game_spread_total"]

        if "spread" in types and "player_prop" in types:
            # Determine if same team
            same_team = (
                bet_i.team is not None
                and bet_j.team is not None
                and bet_i.team == bet_j.team
            )
            if same_team:
                return self.config["same_game_spread_player_prop_same_team"]
            else:
                return self.config["same_game_spread_player_prop_opp_team"]

        if "total" in types and "player_prop" in types:
            return self.config["same_game_total_player_prop"]

        if types == ("player_prop", "player_prop"):
            same_team = (
                bet_i.team is not None
                and bet_j.team is not None
                and bet_i.team == bet_j.team
            )
            if same_team:
                return self.config["same_game_player_prop_same_team"]
            else:
                return self.config["same_game_player_prop_diff_team"]

        if ("moneyline" in types and "spread" in types):
            return self.config["same_game_moneyline_spread"]

        if ("moneyline" in types and "total" in types):
            # Moneyline vs total: similar to spread vs total
            return self.config["same_game_spread_total"]

        if ("moneyline" in types and "player_prop" in types):
            # Similar to spread vs player_prop
            same_team = (
                bet_i.team is not None
                and bet_j.team is not None
                and bet_i.team == bet_j.team
            )
            if same_team:
                return self.config["same_game_spread_player_prop_same_team"]
            else:
                return self.config["same_game_spread_player_prop_opp_team"]

        # Default for same game
        return self.config.get("same_game_default", 0.10)

    def build_correlation_matrix(self, bets: list[Bet]) -> np.ndarray:
        """Build a positive semi-definite correlation matrix for a set of bets.

        Constructs the full n x n correlation matrix using estimate_pairwise
        for all off-diagonal entries, then ensures positive semi-definiteness
        via eigenvalue clipping (setting negative eigenvalues to a small
        positive value and reconstructing).

        Args:
            bets: List of Bet objects. The matrix entry [i, j] corresponds
                to the correlation between bets[i] and bets[j].

        Returns:
            NumPy array of shape (n, n). Symmetric, PSD, with ones on diagonal.
            Returns a (1, 1) identity matrix if only one bet is provided.

        Examples:
            >>> matrix = estimator.build_correlation_matrix([bet1, bet2])
            >>> matrix.shape
            (2, 2)
            >>> np.allclose(matrix, matrix.T)  # Symmetric
            True
            >>> np.all(np.linalg.eigvalsh(matrix) >= 0)  # PSD
            True
        """
        n = len(bets)
        if n == 0:
            return np.zeros((0, 0))
        if n == 1:
            return np.ones((1, 1))

        corr = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                c = self.estimate_pairwise(bets[i], bets[j])
                corr[i, j] = c
                corr[j, i] = c

        # Ensure positive semi-definiteness via eigenvalue clipping
        corr = self._ensure_psd(corr)
        return corr

    def build_covariance_matrix(self, bets: list[Bet]) -> np.ndarray:
        """Build the covariance matrix of bet returns for portfolio optimization.

        Computes the variance of each bet's return distribution, then
        constructs the covariance matrix: Cov_ij = corr_ij * sqrt(var_i * var_j).

        Variance derivation for a binary bet:
            E[R] = p*(d-1) + (1-p)*(-1) = p*d - 1
            E[R²] = p*(d-1)² + (1-p)*1
            Var[R] = E[R²] - E[R]²

        Args:
            bets: List of Bet objects.

        Returns:
            NumPy array of shape (n, n) covariance matrix.

        Examples:
            >>> cov = estimator.build_covariance_matrix([bet1, bet2])
            >>> cov.shape
            (2, 2)
            >>> cov[0, 0]  # Variance of bet1's return
            0.247...
        """
        n = len(bets)
        if n == 0:
            return np.zeros((0, 0))

        corr_matrix = self.build_correlation_matrix(bets)

        # Compute variance for each bet
        variances = np.zeros(n)
        for i, bet in enumerate(bets):
            p = bet.model_prob
            d = bet.decimal_odds
            e_r = p * (d - 1.0) - (1.0 - p)        # E[R]
            e_r2 = p * (d - 1.0) ** 2 + (1.0 - p)  # E[R²]
            variances[i] = e_r2 - e_r ** 2

        # Cov_ij = corr_ij * sqrt(var_i * var_j)
        std_devs = np.sqrt(np.maximum(variances, 0.0))
        cov_matrix = corr_matrix * np.outer(std_devs, std_devs)
        return cov_matrix

    @staticmethod
    def _ensure_psd(matrix: np.ndarray, min_eigenvalue: float = 1e-6) -> np.ndarray:
        """Clip negative eigenvalues to ensure positive semi-definiteness.

        Uses eigenvalue decomposition: A = Q * diag(λ) * Q^T.
        Clips negative eigenvalues to min_eigenvalue and reconstructs.
        The matrix is also symmetrized to remove floating-point asymmetry.

        Args:
            matrix: Square symmetric matrix (n x n).
            min_eigenvalue: Minimum allowed eigenvalue. Default: 1e-6.

        Returns:
            PSD version of the input matrix with same shape.
        """
        # Symmetrize first
        matrix = (matrix + matrix.T) / 2.0

        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        eigenvalues = np.maximum(eigenvalues, min_eigenvalue)
        psd_matrix = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T

        # Renormalize diagonal to 1 (correlation matrix property)
        diag = np.sqrt(np.diag(psd_matrix))
        diag = np.where(diag == 0, 1.0, diag)
        psd_matrix = psd_matrix / np.outer(diag, diag)

        return psd_matrix
