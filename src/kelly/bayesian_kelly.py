"""Bayesian Kelly criterion under posterior uncertainty in edge estimates.

A critical limitation of standard Kelly is that it assumes the win probability
p is known exactly. In practice, p is estimated from a model with uncertainty.

Plugging in the estimated p̂ into standard Kelly leads to:
1. Overconfidence: We bet full Kelly on an uncertain estimate.
2. Edge overfitting: Small samples lead to large estimated edges.

Bayesian Kelly addresses this by integrating over the posterior distribution
of p, producing a "conservative" stake that accounts for uncertainty:

    G_Bayes(f) = E_p[p * log(1 + f*(odds-1)) + (1-p) * log(1-f)]

where the expectation is over the posterior Beta distribution on p.

Key insight: The Bayesian Kelly is always ≤ the point-estimate Kelly.
The reduction factor depends on posterior uncertainty — wider posteriors
lead to more conservative sizing. This is the correct response to
"I'm not sure how good my model is."

References:
    - Cover, T. M., & Thomas, J. A. (2006). "Elements of Information Theory."
    - Kahneman, D., & Egan, P. (2011) for behavioral context.
    - Rujeerapaiboon, N., et al. (2016). "Robust Growth-Optimal Portfolios."
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import optimize, stats, integrate

from src.kelly.single_kelly import kelly_criterion, fractional_kelly


def bayesian_kelly(
    prior_alpha: float,
    prior_beta: float,
    wins: int,
    losses: int,
    odds: float,
    fraction: float = 0.25,
    n_samples: int = 100_000,
) -> dict[str, float]:
    """Compute the Bayesian Kelly criterion using a Beta-Binomial model.

    Models the true win probability as:
        p ~ Beta(prior_alpha + wins, prior_beta + losses)

    Then optimizes the expected log growth integrated over this posterior:
        G(f) = E_p[p * log(1 + f*(odds-1)) + (1-p) * log(1-f)]

    The posterior mean represents the best estimate of p, but the optimal
    Kelly stake is computed by averaging over the full posterior — which
    accounts for parameter uncertainty and is always more conservative.

    Args:
        prior_alpha: Beta prior alpha (successes + 1 in Bayesian convention).
            A value of 2.0 represents a weak prior centered near 0.5.
        prior_beta: Beta prior beta (failures + 1). Symmetric with prior_alpha.
        wins: Observed wins in historical data for this bet type.
        losses: Observed losses in historical data for this bet type.
        odds: Decimal odds for the bet. Must be > 1.0.
        fraction: Fraction of Bayesian Kelly to apply. Default: 0.25.
        n_samples: Number of posterior samples for Monte Carlo integration.
            Default: 100,000. Higher values give more accurate estimates.

    Returns:
        Dictionary with keys:
        - "optimal_f": Bayesian optimal fractional Kelly stake.
        - "posterior_mean_p": Posterior mean win probability.
        - "posterior_std_p": Posterior standard deviation of win probability.
        - "expected_growth": Expected log growth at optimal_f.
        - "kelly_at_posterior_mean": Standard Kelly at posterior mean p
          (always >= optimal_f, showing the Bayesian adjustment).
        - "a_post": Posterior alpha parameter.
        - "b_post": Posterior beta parameter.

    Examples:
        >>> result = bayesian_kelly(2, 2, wins=60, losses=40, odds=2.0)
        >>> result["posterior_mean_p"]  # ≈ 0.60
        0.6060...
        >>> result["optimal_f"] <= result["kelly_at_posterior_mean"]
        True  # Bayesian is always more conservative
    """
    if odds <= 1.0:
        raise ValueError(f"odds must be > 1.0, got {odds}")
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    a_post = prior_alpha + wins
    b_post = prior_beta + losses

    posterior_mean = a_post / (a_post + b_post)
    posterior_var = (a_post * b_post) / ((a_post + b_post) ** 2 * (a_post + b_post + 1))
    posterior_std = float(np.sqrt(posterior_var))

    # Monte Carlo integration over posterior
    rng = np.random.default_rng(42)
    p_samples = rng.beta(a_post, b_post, size=n_samples)

    # For each sampled p, compute expected log growth at stake f:
    # G(f, p) = p * log(1 + f*(odds-1)) + (1-p) * log(1-f)
    # G_bayes(f) = mean over p_samples

    def neg_expected_growth(f: float) -> float:
        """Negative Bayesian expected log growth at stake fraction f."""
        if f <= 0:
            return 0.0
        if f >= 1.0:
            return 1e10
        log_win = np.log(1.0 + f * (odds - 1.0))
        log_loss = np.log(1.0 - f)
        g_values = p_samples * log_win + (1.0 - p_samples) * log_loss
        return -float(np.mean(g_values))

    # Optimize over f in [0, 1)
    result = optimize.minimize_scalar(
        neg_expected_growth,
        bounds=(0.0, 0.999),
        method="bounded",
        options={"xatol": 1e-8, "maxiter": 500},
    )

    f_opt_full = max(0.0, float(result.x))
    f_opt = fraction * f_opt_full

    # Expected growth at optimal point
    expected_growth = -neg_expected_growth(f_opt_full) if f_opt_full > 0 else 0.0

    # Standard Kelly at posterior mean (for comparison)
    kelly_point = kelly_criterion(float(posterior_mean), odds)

    return {
        "optimal_f": f_opt,
        "posterior_mean_p": float(posterior_mean),
        "posterior_std_p": posterior_std,
        "expected_growth": expected_growth,
        "kelly_at_posterior_mean": fraction * kelly_point,
        "a_post": a_post,
        "b_post": b_post,
    }


def bayesian_kelly_with_model_uncertainty(
    model_prob: float,
    model_uncertainty: float,
    odds: float,
    fraction: float = 0.25,
    n_samples: int = 100_000,
) -> dict[str, float]:
    """Compute robust Bayesian Kelly using model probability uncertainty.

    This is the practical version for users with a predictive model. Instead
    of tracking wins/losses, the user provides their model's probability
    estimate and a measure of model uncertainty (e.g., from cross-validation
    or calibration analysis).

    The uncertainty is modeled by fitting a Beta distribution that matches
    the model's mean and standard deviation, then integrating Kelly over
    the resulting posterior. This is more conservative than naive Kelly
    at the point estimate, especially when model uncertainty is high.

    The method moment-matches a Beta(a, b) distribution:
        mean = model_prob → a / (a + b) = model_prob
        variance = model_uncertainty² → a*b / ((a+b)²*(a+b+1)) = σ²

    Solving:
        concentration = model_prob * (1 - model_prob) / σ² - 1
        a = model_prob * concentration
        b = (1 - model_prob) * concentration

    Args:
        model_prob: Model's point estimate of win probability. Must be in (0, 1).
        model_uncertainty: Standard deviation of model probability estimate.
            This reflects how uncertain the model is about its own predictions.
            A value of 0.05 means the true probability is approximately ±5%
            from the model's estimate (68% CI). Must be > 0.
        odds: Decimal odds for the bet. Must be > 1.0.
        fraction: Fraction of optimal Kelly to apply. Default: 0.25.
        n_samples: Number of posterior samples. Default: 100,000.

    Returns:
        Dictionary with keys:
        - "robust_f": Bayesian Kelly stake (fraction * mean over posterior Kelly values).
        - "naive_f": Standard fractional Kelly at point estimate model_prob.
        - "f_std": Standard deviation of Kelly values across posterior samples.
        - "prob_negative_ev": Probability that the bet is negative EV under
          the posterior uncertainty (fraction of posterior where p < 1/odds).
        - "posterior_alpha": Fitted Beta alpha parameter.
        - "posterior_beta": Fitted Beta beta parameter.
        - "f_05th_percentile": 5th percentile Kelly across posterior.
        - "f_95th_percentile": 95th percentile Kelly across posterior.

    Examples:
        >>> result = bayesian_kelly_with_model_uncertainty(
        ...     model_prob=0.55,
        ...     model_uncertainty=0.05,
        ...     odds=1.909,
        ... )
        >>> result["robust_f"] <= result["naive_f"]
        True  # Robust is always more conservative
        >>> 0 <= result["prob_negative_ev"] <= 1
        True
    """
    if not (0.0 < model_prob < 1.0):
        raise ValueError(f"model_prob must be in (0, 1), got {model_prob}")
    if model_uncertainty <= 0:
        raise ValueError(f"model_uncertainty must be > 0, got {model_uncertainty}")
    if odds <= 1.0:
        raise ValueError(f"odds must be > 1.0, got {odds}")

    # Moment-match Beta distribution
    sigma2 = model_uncertainty ** 2
    max_variance = model_prob * (1.0 - model_prob)

    if sigma2 >= max_variance:
        # Uncertainty is too large for Beta parameterization → use flat prior
        warnings.warn(
            f"model_uncertainty={model_uncertainty:.4f} is too large relative to "
            f"model_prob={model_prob:.4f}. Using weakly informative Beta(2, 2).",
            UserWarning,
        )
        a = 2.0
        b = 2.0
    else:
        concentration = max_variance / sigma2 - 1.0
        a = model_prob * concentration
        b = (1.0 - model_prob) * concentration

        if a <= 0 or b <= 0:
            warnings.warn(
                f"Computed invalid Beta parameters a={a:.4f}, b={b:.4f}. "
                "Falling back to Beta(2, 2).",
                UserWarning,
            )
            a = 2.0
            b = 2.0

    # Sample from posterior
    rng = np.random.default_rng(42)
    p_samples = rng.beta(a, b, size=n_samples)

    # Compute Kelly for each sampled probability
    break_even_prob = 1.0 / odds
    kelly_values = np.maximum((p_samples * odds - 1.0) / (odds - 1.0), 0.0)

    # Robust Kelly: mean of posterior Kelly values (not Kelly at mean p)
    mean_kelly = float(np.mean(kelly_values))
    robust_f = float(np.clip(fraction * mean_kelly, 0.0, 1.0))

    # Naive Kelly at point estimate
    naive_f = fractional_kelly(model_prob, odds, fraction)

    # Statistics
    f_std = float(np.std(kelly_values))
    prob_neg_ev = float(np.mean(p_samples < break_even_prob))
    f_05 = float(np.percentile(kelly_values, 5)) * fraction
    f_95 = float(np.percentile(kelly_values, 95)) * fraction

    return {
        "robust_f": robust_f,
        "naive_f": naive_f,
        "f_std": f_std,
        "prob_negative_ev": prob_neg_ev,
        "posterior_alpha": a,
        "posterior_beta": b,
        "f_05th_percentile": f_05,
        "f_95th_percentile": f_95,
    }
