"""Sequential walk-forward backtest engine for portfolio optimization strategies.

Implements two backtesting approaches:
1. SequentialBacktest: Uses historical outcomes from a dataset (realistic).
2. MonteCarloBacktest: Simulates outcomes from model probabilities (for
   path-distribution analysis).

Both engines support all sizing methods:
- fractional_kelly: Single-bet fractional Kelly per bet.
- multi_kelly: Simultaneous multi-bet Kelly with correlations.
- bayesian_kelly: Kelly under model uncertainty.
- mean_variance: Markowitz-style optimization.
- cvar: Tail-risk constrained optimization.
- flat: Equal-stake baseline.

The walk-forward structure ensures no look-ahead bias: each slate's sizing
decision is made using only information available at that point in time
(model probabilities, not outcomes).
"""

from __future__ import annotations

from typing import Optional
import warnings

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.bet_modeling.bet import Bet, BetSlate
from src.bet_modeling.correlation import BetCorrelationEstimator
from src.portfolio.constraints import PortfolioConstraints


class SequentialBacktest:
    """Sequential walk-forward backtest using historical outcomes.

    Processes bet slates chronologically, applying the specified sizing method
    to determine stakes, then settling against actual historical outcomes.
    This is the primary tool for evaluating a sizing strategy on historical data.

    Attributes:
        initial_bankroll: Starting bankroll in dollars.
        sizing_method: One of "fractional_kelly", "multi_kelly", "bayesian_kelly",
            "mean_variance", "cvar", "flat".
        kelly_fraction: Fraction for fractional Kelly (default 0.25 = quarter Kelly).
        constraints: PortfolioConstraints object. Uses defaults if None.
        correlation_estimator: BetCorrelationEstimator for building corr matrices.

    Examples:
        >>> backtest = SequentialBacktest(
        ...     initial_bankroll=10000.0,
        ...     sizing_method="fractional_kelly",
        ...     kelly_fraction=0.25,
        ... )
        >>> ledger = backtest.run(slates, outcomes_df)
        >>> ledger["cumulative_bankroll"].iloc[-1]
        12345.67
    """

    def __init__(
        self,
        initial_bankroll: float = 10_000.0,
        sizing_method: str = "fractional_kelly",
        kelly_fraction: float = 0.25,
        constraints: Optional[PortfolioConstraints] = None,
        model_uncertainty: float = 0.05,
        verbose: bool = True,
    ) -> None:
        """Initialize the sequential backtest engine.

        Args:
            initial_bankroll: Starting bankroll in dollars. Default: 10,000.
            sizing_method: Strategy for computing bet sizes. Options:
                - "fractional_kelly": Single-bet Kelly * kelly_fraction.
                - "multi_kelly": Simultaneous multi-bet Kelly with correlations.
                - "bayesian_kelly": Kelly under model uncertainty.
                - "mean_variance": Markowitz mean-variance optimization.
                - "cvar": CVaR-minimizing portfolio.
                - "flat": Equal stake across all positive EV bets.
            kelly_fraction: Fraction for fractional/bayesian Kelly. Default: 0.25.
            constraints: Portfolio constraints. If None, uses sensible defaults.
            model_uncertainty: Model uncertainty for Bayesian Kelly. Default: 0.05.
            verbose: Show progress bar. Default: True.
        """
        valid_methods = {"fractional_kelly", "multi_kelly", "bayesian_kelly",
                         "mean_variance", "cvar", "flat"}
        if sizing_method not in valid_methods:
            raise ValueError(f"sizing_method must be one of {valid_methods}")

        self.initial_bankroll = initial_bankroll
        self.sizing_method = sizing_method
        self.kelly_fraction = kelly_fraction
        self.constraints = constraints or PortfolioConstraints()
        self.model_uncertainty = model_uncertainty
        self.verbose = verbose
        self.correlation_estimator = BetCorrelationEstimator()

    def run(
        self,
        bet_slates: list[BetSlate],
        outcomes: pd.DataFrame,
    ) -> pd.DataFrame:
        """Run the sequential backtest.

        Processes each slate chronologically:
        1. Filters to positive EV bets.
        2. Computes stakes using the sizing method.
        3. Settles against historical outcomes.
        4. Updates bankroll.

        Args:
            bet_slates: List of BetSlate objects, one per day.
            outcomes: DataFrame with columns: bet_id, outcome (1=win, 0=loss).
                Must cover all bet IDs in bet_slates.

        Returns:
            Ledger DataFrame with columns:
            - date, bet_id, game_id, market_type, description, decimal_odds,
              model_prob, book_implied_prob, edge, stake_fraction,
              stake_dollars, outcome, pnl, cumulative_bankroll, sport.

        Examples:
            >>> ledger = backtest.run(slates, outcomes_df)
            >>> len(ledger) == sum(len(s.bets) for s in slates)
            False  # Only bets that passed filters and had outcomes
        """
        # Build outcome lookup
        outcome_lookup = dict(zip(outcomes["bet_id"], outcomes["outcome"]))

        bankroll = float(self.initial_bankroll)
        all_records: list[dict] = []

        iterator = tqdm(bet_slates, desc=f"Backtest [{self.sizing_method}]") if self.verbose else bet_slates

        for slate in iterator:
            # Filter to positive EV bets only
            pos_ev_slate = slate.positive_ev_only()
            if pos_ev_slate.n_bets == 0:
                continue

            bets = pos_ev_slate.bets

            # Compute stake fractions
            try:
                stake_fractions = self._compute_stakes(bets=bets, bankroll=bankroll)
            except Exception as e:
                warnings.warn(f"Sizing failed on {slate.date}: {e}. Using flat sizing.")
                n = len(bets)
                stake_fractions = np.full(n, self.constraints.max_total_exposure / max(n, 1))
                stake_fractions = np.minimum(stake_fractions, self.constraints.max_per_bet)

            # Apply constraints
            stake_fractions = self.constraints.apply(bets, stake_fractions)

            # Settle bets
            for i, bet in enumerate(bets):
                f = float(stake_fractions[i])
                if f < self.constraints.min_bet_size:
                    continue  # Skip sub-threshold positions

                stake_dollars = f * bankroll

                # Look up outcome
                outcome = outcome_lookup.get(bet.bet_id)
                if outcome is None:
                    continue  # Bet not in outcomes data

                # Compute PnL
                if outcome == 1:
                    pnl = stake_dollars * (bet.decimal_odds - 1.0)
                else:
                    pnl = -stake_dollars

                bankroll += pnl

                all_records.append({
                    "date": slate.date,
                    "bet_id": bet.bet_id,
                    "game_id": bet.game_id,
                    "sport": bet.sport,
                    "market_type": bet.market_type,
                    "description": bet.description,
                    "decimal_odds": bet.decimal_odds,
                    "model_prob": bet.model_prob,
                    "book_implied_prob": bet.book_implied_prob,
                    "edge": bet.edge,
                    "stake_fraction": f,
                    "stake_dollars": stake_dollars,
                    "outcome": outcome,
                    "pnl": pnl,
                    "cumulative_bankroll": bankroll,
                })

        if not all_records:
            return pd.DataFrame()

        ledger = pd.DataFrame(all_records)
        ledger["date"] = pd.to_datetime(ledger["date"])
        ledger = ledger.sort_values(["date", "bet_id"]).reset_index(drop=True)
        return ledger

    def _compute_stakes(self, bets: list[Bet], bankroll: float) -> np.ndarray:
        """Compute stake fractions for a set of positive-EV bets.

        Dispatches to the appropriate sizing method.

        Args:
            bets: List of positive-EV Bet objects.
            bankroll: Current bankroll (used for reference, not scaling).

        Returns:
            Stake fractions array, shape (n_bets,).
        """
        n = len(bets)
        if n == 0:
            return np.array([])

        method = self.sizing_method

        if method == "fractional_kelly":
            from src.kelly.single_kelly import fractional_kelly
            fracs = np.array([
                fractional_kelly(b.model_prob, b.decimal_odds, self.kelly_fraction)
                for b in bets
            ])
            return fracs

        elif method == "multi_kelly":
            from src.kelly.multi_kelly import multi_kelly_optimize
            probs = np.array([b.model_prob for b in bets])
            odds = np.array([b.decimal_odds for b in bets])
            corr = self.correlation_estimator.build_correlation_matrix(bets)
            return multi_kelly_optimize(
                probs=probs,
                odds=odds,
                correlation_matrix=corr,
                max_per_bet=self.constraints.max_per_bet,
                max_total=self.constraints.max_total_exposure,
                n_scenarios=10_000,  # Reduced for speed in backtest
            )

        elif method == "bayesian_kelly":
            from src.kelly.bayesian_kelly import bayesian_kelly_with_model_uncertainty
            fracs = []
            for b in bets:
                result = bayesian_kelly_with_model_uncertainty(
                    model_prob=b.model_prob,
                    model_uncertainty=self.model_uncertainty,
                    odds=b.decimal_odds,
                    fraction=self.kelly_fraction,
                    n_samples=10_000,  # Reduced for speed
                )
                fracs.append(result["robust_f"])
            return np.array(fracs)

        elif method == "mean_variance":
            from src.portfolio.mean_variance import mean_variance_optimize
            from src.bet_modeling.correlation import BetCorrelationEstimator
            estimator = BetCorrelationEstimator()
            cov = estimator.build_covariance_matrix(bets)
            mu = np.array([b.expected_return for b in bets])
            return mean_variance_optimize(
                expected_returns=mu,
                cov_matrix=cov,
                risk_aversion=2.0,
                max_per_bet=self.constraints.max_per_bet,
                max_total=self.constraints.max_total_exposure,
            )

        elif method == "cvar":
            from src.portfolio.cvar_optimizer import cvar_optimize
            corr = self.correlation_estimator.build_correlation_matrix(bets)
            return cvar_optimize(
                bets=bets,
                correlation_matrix=corr,
                alpha=0.05,
                min_expected_return=0.005,
                max_per_bet=self.constraints.max_per_bet,
                max_total=self.constraints.max_total_exposure,
                n_scenarios=10_000,  # Reduced for speed
            )

        elif method == "flat":
            # Equal stake on all positive EV bets
            flat_stake = min(
                self.constraints.max_total_exposure / n,
                self.constraints.max_per_bet,
            )
            return np.full(n, flat_stake)

        else:
            raise ValueError(f"Unknown sizing method: {method}")


class MonteCarloBacktest:
    """Monte Carlo simulation of bankroll paths under model probabilities.

    Instead of using historical outcomes, this engine simulates outcomes
    from each bet's model_prob. Running many paths gives a distribution
    of possible futures, useful for:
    - Understanding best/worst case scenarios.
    - Computing probability of ruin.
    - Comparing expected behavior of different strategies.

    This is distinct from SequentialBacktest, which uses historical outcomes.
    MC backtest uses the model's assumed probabilities as the true probabilities.

    Attributes:
        n_paths: Number of Monte Carlo paths to simulate.
        initial_bankroll: Starting bankroll in dollars.

    Examples:
        >>> mc = MonteCarloBacktest(n_paths=1000, initial_bankroll=10000.0)
        >>> paths = mc.run(slates, sizing_method="fractional_kelly")
        >>> paths.shape
        (1000, 101)  # n_paths x (n_slates + 1)
        >>> mc.summary(paths)["median_final_bankroll"]
        12500.0
    """

    def __init__(
        self,
        n_paths: int = 1000,
        initial_bankroll: float = 10_000.0,
    ) -> None:
        """Initialize the Monte Carlo backtest engine.

        Args:
            n_paths: Number of simulation paths. Default: 1000.
            initial_bankroll: Starting bankroll per path. Default: 10,000.
        """
        self.n_paths = n_paths
        self.initial_bankroll = initial_bankroll
        self.correlation_estimator = BetCorrelationEstimator()

    def run(
        self,
        bet_slates: list[BetSlate],
        sizing_method: str = "fractional_kelly",
        kelly_fraction: float = 0.25,
        constraints: Optional[PortfolioConstraints] = None,
        seed: int = 42,
    ) -> np.ndarray:
        """Run Monte Carlo simulation across all paths.

        For each path, processes each slate sequentially but draws outcomes
        from model_prob (Bernoulli) rather than historical data.

        Args:
            bet_slates: List of BetSlate objects.
            sizing_method: One of the supported sizing methods.
            kelly_fraction: Fraction for fractional Kelly.
            constraints: Portfolio constraints.
            seed: Random seed for reproducibility.

        Returns:
            NumPy array of shape (n_paths, n_slates+1) with bankroll at each
            time point. Column 0 = initial bankroll, column k = bankroll after
            processing slate k.

        Examples:
            >>> paths = mc.run(slates, sizing_method="fractional_kelly")
            >>> paths[:, 0].mean()
            10000.0  # All paths start at initial_bankroll
        """
        constraints = constraints or PortfolioConstraints()
        rng = np.random.default_rng(seed)

        # Pre-compute stake fractions (identical for all paths since same bets)
        backtest = SequentialBacktest(
            initial_bankroll=self.initial_bankroll,
            sizing_method=sizing_method,
            kelly_fraction=kelly_fraction,
            constraints=constraints,
            verbose=False,
        )

        # Cache stake fractions per slate (deterministic given model probs)
        slate_stakes: list[tuple[list[Bet], np.ndarray]] = []
        for slate in bet_slates:
            pos_ev = slate.positive_ev_only()
            if pos_ev.n_bets == 0:
                slate_stakes.append(([], np.array([])))
                continue
            bets = pos_ev.bets
            try:
                fracs = backtest._compute_stakes(bets=bets, bankroll=self.initial_bankroll)
                fracs = constraints.apply(bets, fracs)
            except Exception:
                fracs = np.zeros(len(bets))
            slate_stakes.append((bets, fracs))

        n_slates = len(bet_slates)
        bankroll_paths = np.zeros((self.n_paths, n_slates + 1))
        bankroll_paths[:, 0] = self.initial_bankroll

        for path_idx in range(self.n_paths):
            bankroll = float(self.initial_bankroll)

            for slate_idx, (bets, fracs) in enumerate(slate_stakes):
                if len(bets) == 0:
                    bankroll_paths[path_idx, slate_idx + 1] = bankroll
                    continue

                for i, (bet, f) in enumerate(zip(bets, fracs)):
                    if f < constraints.min_bet_size:
                        continue

                    stake = f * bankroll
                    # Simulate outcome from model probability
                    win = rng.binomial(1, bet.model_prob)
                    if win:
                        bankroll += stake * (bet.decimal_odds - 1.0)
                    else:
                        bankroll -= stake

                    # Bankroll floor at 0
                    bankroll = max(bankroll, 0.0)

                bankroll_paths[path_idx, slate_idx + 1] = bankroll

        return bankroll_paths

    def summary(
        self,
        bankroll_paths: np.ndarray,
        ruin_threshold: float = 0.1,
    ) -> dict[str, float]:
        """Compute summary statistics across Monte Carlo paths.

        Args:
            bankroll_paths: Array from run(), shape (n_paths, n_slates+1).
            ruin_threshold: Define "ruin" as bankroll < ruin_threshold * initial.
                Default: 0.1 (10% of starting bankroll).

        Returns:
            Dictionary with:
            - median_final_bankroll: Median ending bankroll.
            - mean_final_bankroll: Mean ending bankroll.
            - p05_final_bankroll: 5th percentile final bankroll.
            - p95_final_bankroll: 95th percentile final bankroll.
            - prob_ruin: Fraction of paths where bankroll ever < ruin threshold.
            - median_max_drawdown: Median max drawdown across paths.
            - median_return: Median return (final/initial - 1).
            - mean_return: Mean return.
            - p05_return: 5th percentile return.
            - p95_return: 95th percentile return.

        Examples:
            >>> summary = mc.summary(paths)
            >>> 0 <= summary["prob_ruin"] <= 1
            True
        """
        initial = bankroll_paths[:, 0]
        final = bankroll_paths[:, -1]
        returns = final / initial - 1.0

        # Probability of ruin
        ruin_level = ruin_threshold * self.initial_bankroll
        prob_ruin = float(np.mean(np.any(bankroll_paths < ruin_level, axis=1)))

        # Max drawdown per path
        max_drawdowns = []
        for path in bankroll_paths:
            peak = path[0]
            max_dd = 0.0
            for val in path:
                if val > peak:
                    peak = val
                if peak > 1e-10:
                    dd = (peak - val) / peak
                    max_dd = max(max_dd, dd)
            max_drawdowns.append(max_dd)

        return {
            "median_final_bankroll": float(np.median(final)),
            "mean_final_bankroll": float(np.mean(final)),
            "p05_final_bankroll": float(np.percentile(final, 5)),
            "p95_final_bankroll": float(np.percentile(final, 95)),
            "prob_ruin": prob_ruin,
            "median_max_drawdown": float(np.median(max_drawdowns)),
            "mean_max_drawdown": float(np.mean(max_drawdowns)),
            "median_return": float(np.median(returns)),
            "mean_return": float(np.mean(returns)),
            "p05_return": float(np.percentile(returns, 5)),
            "p95_return": float(np.percentile(returns, 95)),
        }
