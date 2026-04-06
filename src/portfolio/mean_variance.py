"""Markowitz mean-variance optimization adapted for sports bet portfolios.

The classical Markowitz portfolio theory is directly applicable to sports
betting when we treat:
    - Bets as assets.
    - Expected returns (model EV) as asset expected returns.
    - Bet outcome correlations as asset return correlations.
    - Bankroll as AUM (assets under management).

The mean-variance optimizer maximizes:
    w^T * μ - (λ/2) * w^T * Σ * w

where:
    μ = vector of expected returns per bet
    Σ = covariance matrix of bet returns
    λ = risk aversion parameter (λ=0 → max return, λ→∞ → min variance)
    w = portfolio weight vector (fraction of bankroll on each bet)

Key difference from equity portfolios:
    - Bet outcomes are binary (win/lose), not continuous.
    - Short positions are meaningless (can't bet on losing).
    - Position sizes are constrained by bookmaker limits and bankroll management.

References:
    - Markowitz, H. (1952). "Portfolio Selection." Journal of Finance.
    - Thorp, E. O. (2008). "The Kelly Criterion in Blackjack, Sports Betting,
      and the Stock Market." in Handbook of Asset and Liability Management.
"""

from __future__ import annotations

from typing import Optional
import warnings

import numpy as np
import pandas as pd
from scipy import optimize


def mean_variance_optimize(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    risk_aversion: float = 2.0,
    max_per_bet: float = 0.05,
    max_total: float = 0.25,
) -> np.ndarray:
    """Compute Markowitz-optimal bet portfolio weights.

    Solves:
        maximize  w^T * μ - (λ/2) * w^T * Σ * w
        subject to:
            0 <= w_i <= max_per_bet   (long-only, position cap)
            Σ w_i <= max_total        (total exposure cap)

    Args:
        expected_returns: Expected return per unit stake for each bet, shape (n,).
            For a bet with model_prob p and decimal odds d:
            expected_return = p * (d - 1) - (1 - p).
        cov_matrix: Covariance matrix of bet returns, shape (n, n).
            Must be positive semi-definite.
        risk_aversion: Risk aversion coefficient λ. Higher values produce
            more conservative portfolios:
            - λ = 0.1: nearly maximum expected return (risk-seeking).
            - λ = 2.0: moderate risk-return balance (default).
            - λ = 50.0: nearly minimum variance.
        max_per_bet: Maximum weight per individual bet. Default: 0.05 (5%).
        max_total: Maximum total portfolio weight. Default: 0.25 (25%).

    Returns:
        Optimal weight vector, shape (n,). Weights are in [0, max_per_bet]
        and sum to at most max_total.

    Examples:
        >>> mu = np.array([0.05, 0.03, 0.08])
        >>> sigma = np.diag([0.25, 0.20, 0.30])
        >>> w = mean_variance_optimize(mu, sigma, risk_aversion=2.0)
        >>> w.sum() <= 0.25
        True
        >>> (w >= 0).all()
        True
    """
    expected_returns = np.asarray(expected_returns, dtype=float)
    cov_matrix = np.asarray(cov_matrix, dtype=float)
    n = len(expected_returns)

    if n == 0:
        return np.array([])

    if n == 1:
        # Single bet: allocate max_per_bet if positive EV
        return np.array([max_per_bet if expected_returns[0] > 0 else 0.0])

    def neg_utility(w: np.ndarray) -> float:
        """Negative mean-variance utility (for minimization)."""
        portfolio_return = float(w @ expected_returns)
        portfolio_variance = float(w @ cov_matrix @ w)
        return -(portfolio_return - (risk_aversion / 2.0) * portfolio_variance)

    def neg_utility_gradient(w: np.ndarray) -> np.ndarray:
        """Gradient of negative utility."""
        return -(expected_returns - risk_aversion * cov_matrix @ w)

    bounds = [(0.0, max_per_bet)] * n
    constraints = [
        {"type": "ineq", "fun": lambda w: max_total - np.sum(w)}
    ]

    # Start from equal-weight allocation (adjusted to stay within bounds)
    w0 = np.full(n, min(max_total / n, max_per_bet))

    result = optimize.minimize(
        fun=neg_utility,
        x0=w0,
        jac=neg_utility_gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 1000},
    )

    if not result.success:
        # Try alternative starting point
        w0_zeros = np.zeros(n)
        result2 = optimize.minimize(
            fun=neg_utility,
            x0=w0_zeros,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-8, "maxiter": 500},
        )
        if result2.fun < result.fun:
            result = result2

    w_opt = np.maximum(result.x, 0.0)

    # Enforce constraints numerically
    w_opt = np.minimum(w_opt, max_per_bet)
    if w_opt.sum() > max_total:
        w_opt = w_opt * max_total / w_opt.sum()

    return w_opt


def efficient_frontier(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    n_points: int = 50,
    max_per_bet: float = 0.05,
    max_total: float = 0.25,
) -> pd.DataFrame:
    """Compute the efficient frontier by varying risk aversion.

    Traces the efficient frontier by solving the mean-variance optimization
    across a range of risk aversion values from very low (high return / high risk)
    to very high (low return / low risk).

    Args:
        expected_returns: Expected returns vector, shape (n,).
        cov_matrix: Covariance matrix, shape (n, n).
        n_points: Number of frontier points to compute. Default: 50.
        max_per_bet: Per-bet weight cap. Default: 0.05.
        max_total: Total exposure cap. Default: 0.25.

    Returns:
        DataFrame with columns:
        - risk_aversion: The λ value used.
        - portfolio_return: Expected portfolio return (w^T * μ).
        - portfolio_risk: Portfolio standard deviation (sqrt(w^T * Σ * w)).
        - sharpe: Return / risk (Sharpe ratio without risk-free rate).
        - weights: List of optimal weights.
        - n_active_bets: Number of bets with weight > 0.001.

    Examples:
        >>> frontier = efficient_frontier(mu, sigma)
        >>> frontier.shape[0]
        50
        >>> (frontier["portfolio_return"] >= 0).all()
        True
    """
    expected_returns = np.asarray(expected_returns, dtype=float)
    cov_matrix = np.asarray(cov_matrix, dtype=float)

    # Log-spaced risk aversion values (covers a wide range)
    risk_aversions = np.logspace(-1, np.log10(50), n_points)

    records = []
    for lambda_val in risk_aversions:
        w = mean_variance_optimize(
            expected_returns=expected_returns,
            cov_matrix=cov_matrix,
            risk_aversion=float(lambda_val),
            max_per_bet=max_per_bet,
            max_total=max_total,
        )

        port_return = float(w @ expected_returns)
        port_variance = float(w @ cov_matrix @ w)
        port_risk = float(np.sqrt(max(port_variance, 0.0)))
        sharpe = port_return / port_risk if port_risk > 1e-10 else 0.0

        records.append({
            "risk_aversion": float(lambda_val),
            "portfolio_return": port_return,
            "portfolio_risk": port_risk,
            "sharpe": sharpe,
            "weights": w.tolist(),
            "n_active_bets": int(np.sum(w > 0.001)),
        })

    return pd.DataFrame(records)
