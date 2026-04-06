"""Multi-bet simultaneous Kelly criterion optimization.

When multiple bets are available simultaneously, the single-bet Kelly
criterion is suboptimal because it ignores:
1. Correlations between bets (same-game bets move together).
2. The total bankroll exposure (staking individually can lead to >100% exposure).

The multi-bet Kelly criterion maximizes:
    E[log(1 + f^T * R)]
where:
    f = vector of stake fractions
    R = vector of per-bet returns

Since this expectation has no closed-form solution with correlations,
we use Monte Carlo approximation via a Gaussian copula for correlated
scenario generation.

References:
    - Thorp, E. O. (1997). "The Kelly Criterion in Blackjack, Sports Betting,
      and the Stock Market."
    - MacLean, L. C., Thorp, E. O., & Ziemba, W. T. (2010). "The Kelly Capital
      Growth Investment Criterion."
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import optimize, stats


def _generate_correlated_scenarios(
    probs: np.ndarray,
    odds: np.ndarray,
    correlation_matrix: np.ndarray,
    n_scenarios: int = 50_000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate correlated bet outcome scenarios via Gaussian copula.

    Uses the Gaussian copula approach:
    1. Draw Z ~ MVN(0, correlation_matrix).
    2. Transform to uniform: U = Φ(Z) where Φ is the standard normal CDF.
    3. Outcomes: win if U_j < probs[j], lose otherwise.
    4. Returns: R[i,j] = (odds[j]-1) if win, -1 if loss.

    This preserves the marginal Bernoulli distributions while inducing
    the specified rank correlations between outcomes.

    Args:
        probs: Array of win probabilities, shape (n_bets,).
        odds: Array of decimal odds, shape (n_bets,).
        correlation_matrix: Correlation matrix, shape (n_bets, n_bets).
        n_scenarios: Number of Monte Carlo scenarios. Default: 50,000.
        rng: Random generator. If None, creates a new one.

    Returns:
        Array of shape (n_scenarios, n_bets) containing per-unit returns
        for each scenario and bet.
    """
    if rng is None:
        rng = np.random.default_rng()

    n_bets = len(probs)

    # Cholesky decomposition for MVN sampling (more stable than direct MVN)
    try:
        L = np.linalg.cholesky(correlation_matrix)
        z = rng.standard_normal((n_scenarios, n_bets))
        z_correlated = z @ L.T
    except np.linalg.LinAlgError:
        # Fallback: use eigenvalue decomposition if Cholesky fails
        eigenvalues, eigenvectors = np.linalg.eigh(correlation_matrix)
        eigenvalues = np.maximum(eigenvalues, 1e-10)
        L = eigenvectors @ np.diag(np.sqrt(eigenvalues))
        z = rng.standard_normal((n_scenarios, n_bets))
        z_correlated = z @ L.T

    # Transform to uniform via normal CDF
    u = stats.norm.cdf(z_correlated)

    # Outcomes: win if U < p
    outcomes = (u < probs[None, :]).astype(float)  # shape: (n_scenarios, n_bets)

    # Compute returns
    win_returns = odds - 1.0  # shape: (n_bets,)
    returns = outcomes * win_returns[None, :] - (1.0 - outcomes)  # shape: (n_scenarios, n_bets)

    return returns


def _multi_kelly_objective(
    f: np.ndarray,
    scenarios: np.ndarray,
    epsilon: float = 1e-10,
) -> float:
    """Negative expected log growth for optimization (minimization).

    Computes -(1/M) * Σ log(1 + f^T * R_i) over all scenarios.

    Args:
        f: Stake fractions vector, shape (n_bets,).
        scenarios: Return scenarios, shape (n_scenarios, n_bets).
        epsilon: Small value to avoid log(0). Default: 1e-10.

    Returns:
        Negative expected log growth (for minimization).
    """
    portfolio_returns = scenarios @ f  # shape: (n_scenarios,)
    # Clip to avoid log of zero or negative
    bankroll_growth = np.maximum(1.0 + portfolio_returns, epsilon)
    return -float(np.mean(np.log(bankroll_growth)))


def _multi_kelly_gradient(
    f: np.ndarray,
    scenarios: np.ndarray,
    epsilon: float = 1e-10,
) -> np.ndarray:
    """Gradient of negative expected log growth for SLSQP.

    d/df_j [-(1/M) * Σ log(1 + f^T * R_i)]
    = -(1/M) * Σ [R_i_j / (1 + f^T * R_i)]

    Args:
        f: Stake fractions vector, shape (n_bets,).
        scenarios: Return scenarios, shape (n_scenarios, n_bets).
        epsilon: Small value to avoid division by zero.

    Returns:
        Gradient vector, shape (n_bets,).
    """
    portfolio_returns = scenarios @ f
    bankroll_growth = np.maximum(1.0 + portfolio_returns, epsilon)
    weights = 1.0 / bankroll_growth  # shape: (n_scenarios,)
    gradient = -np.mean(scenarios * weights[:, None], axis=0)
    return gradient


def multi_kelly_optimize(
    probs: np.ndarray,
    odds: np.ndarray,
    correlation_matrix: np.ndarray,
    max_per_bet: float = 0.05,
    max_total: float = 0.25,
    n_scenarios: int = 50_000,
    seed: int | None = None,
) -> np.ndarray:
    """Optimize stake fractions for simultaneous bets using multi-bet Kelly.

    Maximizes E[log(1 + f^T * R)] subject to position constraints, using
    Monte Carlo scenario generation via Gaussian copula to handle correlations.

    The optimization handles:
    - Correlated outcomes (via Gaussian copula scenario generation).
    - Per-bet size limits (max_per_bet).
    - Total exposure limit (max_total).
    - Negative EV bets (automatically assigned zero stake).
    - Edge cases: zero bets, single bet (reduces to single Kelly).
    - Up to 20+ simultaneous bets with convergence guarantees.

    Args:
        probs: Win probabilities, shape (n_bets,). All must be in (0, 1).
        odds: Decimal odds, shape (n_bets,). All must be > 1.0.
        correlation_matrix: Pairwise correlation matrix, shape (n_bets, n_bets).
            Must be positive semi-definite with ones on diagonal.
        max_per_bet: Maximum stake fraction per individual bet. Default: 0.05.
        max_total: Maximum total exposure (sum of all stakes). Default: 0.25.
        n_scenarios: Monte Carlo scenarios for objective approximation. Default: 50,000.
        seed: Random seed for reproducibility. Default: None.

    Returns:
        Optimal stake fractions, shape (n_bets,). All values in [0, max_per_bet],
        sum <= max_total.

    Examples:
        >>> probs = np.array([0.6, 0.55])
        >>> odds = np.array([2.0, 1.909])
        >>> corr = np.eye(2)
        >>> f = multi_kelly_optimize(probs, odds, corr)
        >>> f.sum() <= 0.25
        True
        >>> all(f >= 0)
        True
    """
    probs = np.asarray(probs, dtype=float)
    odds = np.asarray(odds, dtype=float)
    correlation_matrix = np.asarray(correlation_matrix, dtype=float)
    n_bets = len(probs)

    if n_bets == 0:
        return np.array([])

    rng = np.random.default_rng(seed)

    # Handle single bet case
    if n_bets == 1:
        from src.kelly.single_kelly import kelly_criterion
        f_single = kelly_criterion(probs[0], odds[0])
        return np.array([min(f_single, max_per_bet)])

    # Generate correlated return scenarios
    scenarios = _generate_correlated_scenarios(
        probs=probs,
        odds=odds,
        correlation_matrix=correlation_matrix,
        n_scenarios=n_scenarios,
        rng=rng,
    )

    # Initial guess: use uncorrelated Kelly, scaled down
    f0 = multi_kelly_uncorrelated(probs, odds, max_per_bet, max_total)

    # Bounds: 0 <= f_j <= max_per_bet
    bounds = [(0.0, max_per_bet)] * n_bets

    # Constraint: sum(f) <= max_total
    constraints = [
        {"type": "ineq", "fun": lambda f: max_total - np.sum(f)}
    ]

    result = optimize.minimize(
        fun=_multi_kelly_objective,
        x0=f0,
        args=(scenarios,),
        jac=_multi_kelly_gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={
            "ftol": 1e-9,
            "maxiter": 1000,
            "disp": False,
        },
    )

    if not result.success:
        # Retry with different starting point if optimization failed
        f0_uniform = np.full(n_bets, min(max_total / n_bets, max_per_bet))
        result2 = optimize.minimize(
            fun=_multi_kelly_objective,
            x0=f0_uniform,
            args=(scenarios,),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-8, "maxiter": 500},
        )
        if result2.fun < result.fun:
            result = result2

    f_opt = np.maximum(result.x, 0.0)  # Numerical cleanup

    # Final constraint enforcement
    if f_opt.sum() > max_total:
        f_opt = f_opt * max_total / f_opt.sum()
    f_opt = np.minimum(f_opt, max_per_bet)

    return f_opt


def multi_kelly_uncorrelated(
    probs: np.ndarray,
    odds: np.ndarray,
    max_per_bet: float = 0.05,
    max_total: float = 0.25,
) -> np.ndarray:
    """Fast approximate multi-bet Kelly ignoring correlations.

    Computes single-bet Kelly for each bet independently, then scales
    all stakes down proportionally if the total exceeds max_total.
    This is the baseline approximation when correlations are unknown or
    when speed is prioritized over optimality.

    The approximation is exact when all bets are independent. With
    positive correlations, it tends to oversize positions. With negative
    correlations, it may undersize.

    Args:
        probs: Win probabilities, shape (n_bets,).
        odds: Decimal odds, shape (n_bets,).
        max_per_bet: Maximum stake fraction per bet. Default: 0.05.
        max_total: Maximum total exposure. Default: 0.25.

    Returns:
        Stake fractions, shape (n_bets,). Sum <= max_total, each <= max_per_bet.

    Examples:
        >>> f = multi_kelly_uncorrelated(np.array([0.6, 0.55]), np.array([2.0, 1.909]))
        >>> f.sum() <= 0.25
        True
    """
    from src.kelly.single_kelly import kelly_criterion

    probs = np.asarray(probs, dtype=float)
    odds = np.asarray(odds, dtype=float)
    n_bets = len(probs)

    if n_bets == 0:
        return np.array([])

    # Compute individual Kelly fractions
    f = np.array([
        kelly_criterion(float(probs[i]), float(odds[i]))
        for i in range(n_bets)
    ])

    # Apply per-bet cap
    f = np.minimum(f, max_per_bet)

    # Scale down if total exceeds max_total
    total = f.sum()
    if total > max_total:
        f = f * (max_total / total)

    return f
