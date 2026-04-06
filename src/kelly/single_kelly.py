"""Single-bet Kelly criterion and fractional Kelly implementations.

The Kelly criterion is the mathematically optimal bet sizing strategy for
maximizing the long-run geometric growth rate of a bankroll. It was derived
by John L. Kelly Jr. in 1956 ("A New Interpretation of Information Rate").

Mathematical Derivation:
    For a binary bet with:
        p = probability of winning
        q = 1 - p = probability of losing
        b = net odds (profit per unit stake on a win)
        f = fraction of bankroll to stake

    After one bet, bankroll W becomes:
        W * (1 + f*b) with probability p
        W * (1 - f)   with probability q

    We want to maximize the expected log growth:
        G(f) = p * log(1 + f*b) + q * log(1 - f)

    Taking the derivative and setting to zero:
        dG/df = p*b/(1 + f*b) - q/(1 - f) = 0
        p*b*(1 - f) = q*(1 + f*b)
        p*b - p*b*f = q + q*f*b
        p*b - q = f*(p*b + q*b) = f*b*(p + q) = f*b
        f* = (p*b - q) / b = p - q/b

    Since b = odds - 1 and q = 1 - p:
        f* = (p*(odds-1) - (1-p)) / (odds-1)
           = (p*odds - 1) / (odds - 1)

    This is the Kelly criterion formula implemented below.

Key properties:
    - f* > 0 only when p*odds > 1 (positive expected value).
    - Betting exactly f* maximizes the expected log growth rate.
    - Betting > 2*f* results in negative expected growth (overbetting).
    - Fractional Kelly (fraction * f*) reduces variance at cost of some growth.
"""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure


def kelly_criterion(p: float, odds: float) -> float:
    """Compute the full Kelly criterion stake fraction.

    The Kelly criterion gives the fraction of bankroll that maximizes
    expected logarithmic growth. It is derived as:

        f* = (p * odds - 1) / (odds - 1)

    where odds is the decimal odds offered by the bookmaker.

    Args:
        p: Model's estimated win probability. Must be in (0, 1).
        odds: Decimal odds (total payout per unit staked, including stake).
            Must be > 1.0. E.g., 1.909 for -110 American odds.

    Returns:
        Optimal Kelly fraction in [0, 1]. Returns 0.0 if the bet has
        negative or zero expected value (p * odds <= 1).

    Raises:
        ValueError: If p is not in (0, 1) or odds <= 1.0.

    Examples:
        >>> kelly_criterion(0.6, 2.0)
        0.2
        >>> kelly_criterion(0.4, 2.0)  # Negative EV → no bet
        0.0
        >>> kelly_criterion(0.55, 1.909)  # Standard -110 bet with edge
        0.05...
        >>> kelly_criterion(0.5, 2.0)  # Fair bet → Kelly = 0
        0.0
    """
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability p must be in (0, 1), got {p}")
    if odds <= 1.0:
        raise ValueError(f"Decimal odds must be > 1.0, got {odds}")

    b = odds - 1.0  # Net odds (profit per unit stake on win)
    f_star = (p * odds - 1.0) / b  # Equivalent to (p*b - (1-p)) / b

    return max(0.0, f_star)


def fractional_kelly(p: float, odds: float, fraction: float = 0.25) -> float:
    """Compute a fractional Kelly stake to reduce variance.

    Full Kelly maximizes long-run growth but can result in large swings.
    Fractional Kelly (typically quarter-Kelly = 0.25) provides more
    conservative sizing with dramatically reduced variance at the cost
    of somewhat slower bankroll growth.

    The variance-reduction benefit is substantial:
        - Quarter Kelly has ~6% of full Kelly's variance.
        - Quarter Kelly sacrifices only ~12% of the growth rate.

    Args:
        p: Model's estimated win probability. Must be in (0, 1).
        odds: Decimal odds. Must be > 1.0.
        fraction: Fraction of full Kelly to use. Typically 0.25 (quarter
            Kelly) for sports betting. Must be in (0, 1].

    Returns:
        Fractional Kelly stake: fraction * kelly_criterion(p, odds).
        Always >= 0 (full Kelly is clipped to 0 before multiplying).

    Raises:
        ValueError: If fraction is not in (0, 1].

    Examples:
        >>> fractional_kelly(0.6, 2.0, 0.25)
        0.05
        >>> fractional_kelly(0.4, 2.0, 0.25)  # Negative EV → 0
        0.0
        >>> fractional_kelly(0.6, 2.0, 0.5)   # Half Kelly
        0.1
    """
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    full_kelly = kelly_criterion(p, odds)
    return max(0.0, fraction * full_kelly)


def kelly_expected_log_growth(p: float, odds: float, f: float) -> float:
    """Compute the expected log growth rate G(f) at stake fraction f.

    The expected log growth is the key objective function of the Kelly
    criterion. It represents the per-bet expected change in log(bankroll):

        G(f) = p * log(1 + f*(odds-1)) + (1-p) * log(1-f)

    Properties:
        - G(0) = 0 (no betting, no growth).
        - G(f*) is maximized at the Kelly fraction.
        - G(f) < 0 for f > 2*f* (overbetting destroys capital).
        - G(f) is concave in f (unique maximum).

    Args:
        p: Win probability. Must be in (0, 1).
        odds: Decimal odds. Must be > 1.0.
        f: Stake fraction to evaluate. Must be in [0, 1).

    Returns:
        Expected log growth rate G(f). Positive values indicate capital
        growth; negative values indicate long-run ruin.

    Raises:
        ValueError: If f is outside [0, 1) or would cause log(0).

    Examples:
        >>> kelly_expected_log_growth(0.6, 2.0, 0.2)   # At Kelly optimum
        0.020027...
        >>> kelly_expected_log_growth(0.6, 2.0, 0.0)   # No bet
        0.0
        >>> kelly_expected_log_growth(0.6, 2.0, 0.4)   # Overbetting (2x Kelly)
        -0.040...  # Negative → long-run ruin
    """
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be in (0, 1), got {p}")
    if odds <= 1.0:
        raise ValueError(f"odds must be > 1.0, got {odds}")
    if not (0.0 <= f < 1.0):
        raise ValueError(f"f must be in [0, 1), got {f}")

    win_term = np.log(1.0 + f * (odds - 1.0))
    loss_term = np.log(1.0 - f)
    return float(p * win_term + (1.0 - p) * loss_term)


def plot_kelly_curve(p: float, odds: float) -> Figure:
    """Plot the Kelly expected log growth curve with key annotations.

    Visualizes G(f) = p*log(1+f*(odds-1)) + (1-p)*log(1-f) as a function
    of f, marking the optimal Kelly fraction and common fractional Kelly
    choices (1/2 Kelly, 1/4 Kelly).

    Args:
        p: Win probability for the bet.
        odds: Decimal odds for the bet.

    Returns:
        Matplotlib Figure with the Kelly curve plot.

    Examples:
        >>> fig = plot_kelly_curve(0.6, 2.0)
        >>> fig.savefig("kelly_curve.png")
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    f_star = kelly_criterion(p, odds)
    if f_star == 0:
        # No positive EV, plot around 0
        f_max = 0.5
    else:
        f_max = min(2.0 * f_star + 0.05, 0.99)

    f_values = np.linspace(0, f_max, 500)
    # Avoid log(0)
    f_values = f_values[f_values < 1.0]

    g_values = np.array([
        kelly_expected_log_growth(p, odds, f) if f > 0 else 0.0
        for f in f_values
    ])

    fig, ax = plt.subplots(figsize=(10, 6))

    # Main curve
    ax.plot(f_values, g_values, "b-", linewidth=2.5, label="Expected Log Growth G(f)")
    ax.axhline(y=0, color="k", linestyle="-", linewidth=0.8, alpha=0.5)

    if f_star > 0:
        g_star = kelly_expected_log_growth(p, odds, f_star)

        # Annotate f*, f*/2, f*/4
        fractions = [
            (f_star, "f* (Full Kelly)", "red", "▲"),
            (f_star / 2, "f*/2 (Half Kelly)", "orange", "▲"),
            (f_star / 4, "f*/4 (Quarter Kelly)", "green", "▲"),
        ]

        for frac, label, color, marker in fractions:
            if frac > 0:
                g_val = kelly_expected_log_growth(p, odds, frac)
                ax.axvline(x=frac, color=color, linestyle="--", alpha=0.7, linewidth=1.5)
                ax.plot(frac, g_val, marker="o", color=color, markersize=10,
                        label=f"{label} = {frac:.3f} (G={g_val:.4f})")

        # Overbetting zone
        ax.axvspan(2 * f_star, f_max, alpha=0.1, color="red", label="Overbetting zone (G < 0)")

    ax.set_xlabel("Stake Fraction f (fraction of bankroll)", fontsize=12)
    ax.set_ylabel("Expected Log Growth G(f) per bet", fontsize=12)
    ax.set_title(
        f"Kelly Criterion: p={p:.3f}, odds={odds:.3f}\n"
        f"Optimal stake: f*={f_star:.4f} ({f_star*100:.2f}% of bankroll)",
        fontsize=13,
    )
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    return fig
