"""CVaR-constrained portfolio optimization for sports betting.

Conditional Value at Risk (CVaR), also known as Expected Shortfall (ES),
measures the expected loss in the worst α% of scenarios. Unlike VaR (which
only gives the loss threshold), CVaR quantifies the average severity of
tail losses.

For sports betting, CVaR is particularly relevant because:
1. Bet outcomes are binary — tail losses are concentrated "bad day" scenarios.
2. Correlated bets (same-game parlays, same-sport exposure) amplify tail risk.
3. Bankroll protection is paramount: severe drawdowns are psychologically
   and practically harmful.

CVaR Formulation:
    CVaR_α = E[L | L > VaR_α]
    where L = -R_portfolio is the portfolio loss.

Optimization Problem:
    minimize  CVaR_α(w)
    subject to:
        E[R_portfolio] >= min_expected_return
        0 <= w_j <= max_per_bet
        Σ w_j <= max_total

Using the Rockafellar-Uryasev (2000) linear reformulation with scenario
sampling for tractable computation:

    CVaR_α ≈ min_{θ} [ θ + (1/α) * mean(max(−R_portfolio − θ, 0)) ]

References:
    - Rockafellar, R. T., & Uryasev, S. (2000). "Optimization of Conditional
      Value-at-Risk." Journal of Risk.
    - Lim, A. E. B., Shanthikumar, J. G., & Vahn, G. Y. (2011). "Conditional
      Value-at-Risk in Portfolio Optimization."
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
from scipy import optimize

from src.bet_modeling.bet import Bet


def _generate_scenarios(
    bets: list[Bet],
    correlation_matrix: np.ndarray,
    n_scenarios: int = 50_000,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate correlated return scenarios using Gaussian copula.

    Args:
        bets: List of Bet objects.
        correlation_matrix: Correlation matrix, shape (n_bets, n_bets).
        n_scenarios: Number of Monte Carlo scenarios.
        rng: Random generator.

    Returns:
        Array of shape (n_scenarios, n_bets) with per-unit returns.
    """
    from scipy import stats

    if rng is None:
        rng = np.random.default_rng(42)

    n_bets = len(bets)
    probs = np.array([b.model_prob for b in bets])
    odds = np.array([b.decimal_odds for b in bets])

    if n_bets == 0:
        return np.zeros((n_scenarios, 0))

    if n_bets == 1:
        outcomes = rng.binomial(1, probs[0], size=n_scenarios).astype(float)
        returns = outcomes * (odds[0] - 1.0) - (1.0 - outcomes)
        return returns[:, None]

    # Cholesky for correlated MVN sampling
    try:
        L = np.linalg.cholesky(correlation_matrix)
        z = rng.standard_normal((n_scenarios, n_bets))
        z_corr = z @ L.T
    except np.linalg.LinAlgError:
        eigenvalues, eigenvectors = np.linalg.eigh(correlation_matrix)
        eigenvalues = np.maximum(eigenvalues, 1e-10)
        L = eigenvectors @ np.diag(np.sqrt(eigenvalues))
        z = rng.standard_normal((n_scenarios, n_bets))
        z_corr = z @ L.T

    # Gaussian copula → uniform marginals
    u = stats.norm.cdf(z_corr)

    # Win if uniform < win probability
    outcomes = (u < probs[None, :]).astype(float)

    # Returns
    win_returns = odds - 1.0
    returns = outcomes * win_returns[None, :] - (1.0 - outcomes)
    return returns


def cvar_optimize(
    bets: list[Bet],
    correlation_matrix: np.ndarray,
    alpha: float = 0.05,
    min_expected_return: float = 0.01,
    max_per_bet: float = 0.05,
    max_total: float = 0.25,
    n_scenarios: int = 50_000,
    seed: int = 42,
) -> np.ndarray:
    """Optimize portfolio weights to minimize CVaR (tail risk).

    Generates correlated outcome scenarios and minimizes Conditional Value
    at Risk at the specified confidence level, subject to a minimum expected
    return constraint and position limits.

    Uses the Rockafellar-Uryasev linear reformulation of CVaR for numerical
    stability, approximated via scenario sampling.

    Args:
        bets: List of Bet objects to optimize over.
        correlation_matrix: Correlation matrix, shape (n_bets, n_bets).
        alpha: CVaR confidence level. alpha=0.05 means we minimize the
            expected loss in the worst 5% of scenarios. Default: 0.05.
        min_expected_return: Minimum required expected return for the
            portfolio. Acts as a return floor. Default: 0.01 (1%).
        max_per_bet: Maximum weight per individual bet. Default: 0.05.
        max_total: Maximum total weight. Default: 0.25.
        n_scenarios: Number of Monte Carlo scenarios. Default: 50,000.
        seed: Random seed. Default: 42.

    Returns:
        Optimal weight vector, shape (n_bets,). Minimizes tail risk subject
        to the return floor and position constraints.

    Examples:
        >>> w = cvar_optimize(bets, corr_matrix, alpha=0.05)
        >>> w.sum() <= 0.25
        True
        >>> (w >= 0).all()
        True
    """
    n_bets = len(bets)

    if n_bets == 0:
        return np.array([])

    if n_bets == 1:
        return np.array([max_per_bet if bets[0].is_positive_ev else 0.0])

    rng = np.random.default_rng(seed)
    scenarios = _generate_scenarios(
        bets=bets,
        correlation_matrix=correlation_matrix,
        n_scenarios=n_scenarios,
        rng=rng,
    )  # shape: (n_scenarios, n_bets)

    n_scenarios_actual = scenarios.shape[0]
    expected_returns = np.array([b.expected_return for b in bets])

    # CVaR via Rockafellar-Uryasev auxiliary variable θ (VaR threshold)
    # CVaR_α = min_{θ, w} θ + (1/α) * E[max(-R_portfolio - θ, 0)]
    # We optimize over (w, θ) jointly.
    # Variable layout: x = [w_0, ..., w_{n-1}, θ]

    def cvar_objective(x: np.ndarray) -> float:
        """CVaR objective (Rockafellar-Uryasev formulation)."""
        w = x[:n_bets]
        theta = x[n_bets]
        port_returns = scenarios @ w  # shape: (n_scenarios,)
        shortfall = np.maximum(-port_returns - theta, 0.0)
        return theta + (1.0 / alpha) * float(np.mean(shortfall))

    def cvar_gradient(x: np.ndarray) -> np.ndarray:
        """Gradient of CVaR objective."""
        w = x[:n_bets]
        theta = x[n_bets]
        port_returns = scenarios @ w
        indicator = (-port_returns > theta).astype(float)  # shortfall scenarios

        # Gradient w.r.t. w
        # d/dw: (1/α) * mean(-indicator * R_j) for each bet j
        grad_w = -(1.0 / alpha) * np.mean(indicator[:, None] * scenarios, axis=0)

        # Gradient w.r.t. θ
        # d/dθ: 1 - (1/α) * mean(indicator)
        grad_theta = 1.0 - (1.0 / alpha) * float(np.mean(indicator))

        return np.append(grad_w, grad_theta)

    # Initial guess: equal weights, θ = -expected portfolio return
    w0 = np.full(n_bets, min(max_total / n_bets, max_per_bet) * 0.5)
    theta0 = -float(w0 @ expected_returns)
    x0 = np.append(w0, theta0)

    # Bounds: 0 <= w_j <= max_per_bet, θ is unbounded
    bounds = [(0.0, max_per_bet)] * n_bets + [(-1.0, 1.0)]

    # Constraints
    constraints = [
        # Total weight constraint
        {
            "type": "ineq",
            "fun": lambda x: max_total - np.sum(x[:n_bets]),
            "jac": lambda x: np.append(-np.ones(n_bets), 0.0),
        },
        # Expected return floor
        {
            "type": "ineq",
            "fun": lambda x: float(x[:n_bets] @ expected_returns) - min_expected_return,
            "jac": lambda x: np.append(expected_returns, 0.0),
        },
    ]

    result = optimize.minimize(
        fun=cvar_objective,
        x0=x0,
        jac=cvar_gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 1000},
    )

    # If min_expected_return constraint is infeasible, relax it
    if not result.success:
        # Try with relaxed or zero return constraint
        port_ev = float(np.array([b.expected_return for b in bets]).max())
        min_return_relaxed = min(min_expected_return * 0.5, port_ev * 0.3)
        constraints_relaxed = [
            {
                "type": "ineq",
                "fun": lambda x: max_total - np.sum(x[:n_bets]),
            },
            {
                "type": "ineq",
                "fun": lambda x: float(x[:n_bets] @ expected_returns) - min_return_relaxed,
            },
        ]
        result2 = optimize.minimize(
            fun=cvar_objective,
            x0=x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints_relaxed,
            options={"ftol": 1e-8, "maxiter": 500},
        )
        if result2.fun < result.fun:
            result = result2

    w_opt = np.maximum(result.x[:n_bets], 0.0)
    w_opt = np.minimum(w_opt, max_per_bet)
    if w_opt.sum() > max_total:
        w_opt = w_opt * max_total / w_opt.sum()

    return w_opt


def cvar_efficient_frontier(
    bets: list[Bet],
    correlation_matrix: np.ndarray,
    n_points: int = 20,
    n_scenarios: int = 20_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute the CVaR-return efficient frontier.

    Traces the frontier by solving CVaR optimization across a range of
    minimum expected return targets, from zero (pure tail-risk minimization)
    to the maximum achievable return.

    Args:
        bets: List of Bet objects.
        correlation_matrix: Correlation matrix.
        n_points: Number of frontier points. Default: 20.
        n_scenarios: Scenarios per optimization. Default: 20,000.
        seed: Random seed. Default: 42.

    Returns:
        DataFrame with columns:
        - min_return_target: The return floor used in optimization.
        - achieved_return: Actual portfolio expected return at optimal weights.
        - cvar: Achieved CVaR at 5% confidence level.
        - weights: Optimal weight vector.
        - n_active_bets: Number of bets with weight > 0.001.

    Examples:
        >>> frontier = cvar_efficient_frontier(bets, corr_matrix)
        >>> (frontier["achieved_return"].diff() >= -1e-6).all()
        True  # Return increases along frontier
    """
    if not bets:
        return pd.DataFrame()

    expected_returns = np.array([b.expected_return for b in bets])

    # Max achievable return: all positive EV bets at max_per_bet
    max_weights = np.full(len(bets), 0.05)
    max_weights[expected_returns <= 0] = 0.0
    max_return = float(max_weights @ expected_returns)
    max_return = max(max_return, 0.01)

    return_targets = np.linspace(0.0, max_return * 0.90, n_points)

    # Pre-generate scenarios once for consistency
    rng = np.random.default_rng(seed)
    scenarios = _generate_scenarios(
        bets=bets,
        correlation_matrix=correlation_matrix,
        n_scenarios=n_scenarios,
        rng=rng,
    )

    records = []
    for return_target in return_targets:
        try:
            w = cvar_optimize(
                bets=bets,
                correlation_matrix=correlation_matrix,
                alpha=0.05,
                min_expected_return=float(return_target),
                n_scenarios=n_scenarios,
                seed=seed,
            )
        except Exception:
            w = np.zeros(len(bets))

        achieved_return = float(w @ expected_returns)

        # Compute CVaR at achieved weights
        if w.sum() > 1e-6:
            port_returns = scenarios @ w
            sorted_returns = np.sort(port_returns)
            n_tail = max(1, int(0.05 * len(sorted_returns)))
            cvar_val = float(-np.mean(sorted_returns[:n_tail]))
        else:
            cvar_val = 0.0

        records.append({
            "min_return_target": float(return_target),
            "achieved_return": achieved_return,
            "cvar": cvar_val,
            "weights": w.tolist(),
            "n_active_bets": int(np.sum(w > 0.001)),
        })

    return pd.DataFrame(records)
