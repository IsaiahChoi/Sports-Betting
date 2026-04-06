"""Visualization functions for sports betting portfolio analysis.

Provides publication-quality plots for:
- Equity curves with drawdown shading.
- Strategy comparison overlays.
- Monte Carlo fan charts.
- Risk metrics tables.
- Kelly sensitivity analysis.
- Correlation impact visualization.
- Efficient frontier charts.

All functions return matplotlib Figure objects for flexibility
(can be saved, displayed in notebooks, or embedded in reports).
"""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

from src.bet_modeling.bet import Bet


# ── Style defaults ──────────────────────────────────────────────────────────

STRATEGY_COLORS = {
    "Full Kelly": "#e63946",
    "Quarter Kelly": "#457b9d",
    "Half Kelly": "#f4a261",
    "Mean-Variance": "#2a9d8f",
    "CVaR": "#8338ec",
    "Bayesian Kelly": "#ff006e",
    "Flat": "#6c757d",
    "fractional_kelly": "#457b9d",
    "multi_kelly": "#2a9d8f",
    "bayesian_kelly": "#ff006e",
    "mean_variance": "#2a9d8f",
    "cvar": "#8338ec",
    "flat": "#6c757d",
}

FIGURE_STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f9fa",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
}


def _apply_style() -> None:
    """Apply consistent plot style."""
    plt.rcParams.update(FIGURE_STYLE)


def plot_equity_curve(
    ledger: pd.DataFrame,
    title: str = "Equity Curve",
    figsize: tuple[int, int] = (12, 6),
) -> Figure:
    """Plot cumulative bankroll with drawdown shading.

    Creates a line plot of bankroll over time, with red shading to highlight
    drawdown periods (times when the bankroll is below its previous peak).
    Annotates the maximum drawdown point.

    Args:
        ledger: Backtest ledger with columns: date, cumulative_bankroll.
        title: Plot title. Default: "Equity Curve".
        figsize: Figure size tuple. Default: (12, 6).

    Returns:
        Matplotlib Figure object.

    Examples:
        >>> fig = plot_equity_curve(ledger)
        >>> fig.savefig("equity_curve.png", dpi=150)
    """
    _apply_style()

    ledger = ledger.copy()
    ledger["date"] = pd.to_datetime(ledger["date"])
    daily = ledger.groupby("date")["cumulative_bankroll"].last().reset_index()
    daily = daily.sort_values("date")

    dates = daily["date"].values
    bankroll = daily["cumulative_bankroll"].values

    # Compute running peak
    peak = np.maximum.accumulate(bankroll)
    is_drawdown = bankroll < peak

    fig, ax = plt.subplots(figsize=figsize)

    # Shade drawdown periods
    in_dd = False
    dd_start = None
    for i in range(len(dates)):
        if is_drawdown[i] and not in_dd:
            in_dd = True
            dd_start = dates[i]
        elif not is_drawdown[i] and in_dd:
            ax.axvspan(dd_start, dates[i], alpha=0.2, color="red", label="_nolegend_")
            in_dd = False
    if in_dd:
        ax.axvspan(dd_start, dates[-1], alpha=0.2, color="red", label="_nolegend_")

    # Main equity line
    ax.plot(dates, bankroll, color="#457b9d", linewidth=2.5, label="Bankroll")
    ax.plot(dates, peak, color="#a8dadc", linewidth=1.0, linestyle="--",
            alpha=0.7, label="Running Peak")

    # Annotate max drawdown
    dd_pct = (peak - bankroll) / peak
    max_dd_idx = np.argmax(dd_pct)
    if dd_pct[max_dd_idx] > 0.001:
        ax.annotate(
            f"Max DD: {dd_pct[max_dd_idx]:.1%}",
            xy=(dates[max_dd_idx], bankroll[max_dd_idx]),
            xytext=(dates[max_dd_idx], bankroll[max_dd_idx] * 0.92),
            arrowprops=dict(arrowstyle="->", color="red"),
            fontsize=9,
            color="red",
        )

    # Reference line at initial bankroll
    ax.axhline(y=bankroll[0], color="gray", linestyle=":", alpha=0.5,
               label=f"Initial: ${bankroll[0]:,.0f}")

    ax.set_xlabel("Date")
    ax.set_ylabel("Bankroll ($)")
    ax.set_title(title)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # Add drawdown patch to legend
    dd_patch = mpatches.Patch(color="red", alpha=0.2, label="Drawdown period")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [dd_patch], loc="upper left", fontsize=9)

    plt.tight_layout()
    return fig


def plot_strategy_comparison(
    ledgers: dict[str, pd.DataFrame],
    figsize: tuple[int, int] = (13, 7),
) -> Figure:
    """Overlay equity curves for multiple strategies.

    Args:
        ledgers: Dictionary mapping strategy name to its backtest ledger.
            E.g., {"Full Kelly": ledger1, "Quarter Kelly": ledger2}.
        figsize: Figure size. Default: (13, 7).

    Returns:
        Matplotlib Figure with overlaid equity curves and summary legend.

    Examples:
        >>> fig = plot_strategy_comparison({
        ...     "Quarter Kelly": ledger_qk,
        ...     "CVaR": ledger_cvar,
        ... })
    """
    from src.backtesting.metrics import compute_metrics

    _apply_style()
    fig, ax = plt.subplots(figsize=figsize)

    legend_entries = []

    for strategy_name, ledger in ledgers.items():
        if ledger is None or ledger.empty:
            continue

        ledger = ledger.copy()
        ledger["date"] = pd.to_datetime(ledger["date"])
        daily = ledger.groupby("date")["cumulative_bankroll"].last().sort_index()

        color = STRATEGY_COLORS.get(strategy_name, None)

        line, = ax.plot(
            daily.index, daily.values,
            linewidth=2.2,
            label=strategy_name,
            color=color,
            alpha=0.85,
        )

        metrics = compute_metrics(ledger)
        final_br = metrics.get("bankroll_final", daily.iloc[-1])
        sharpe = metrics.get("sharpe_ratio", 0.0)
        roi = metrics.get("roi", 0.0)
        max_dd = metrics.get("max_drawdown", 0.0)
        legend_entries.append(
            f"{strategy_name}: ${final_br:,.0f} | "
            f"ROI={roi:.1%} | Sharpe={sharpe:.2f} | MaxDD={max_dd:.1%}"
        )

    # Custom legend with metrics
    ax.legend(
        loc="upper left",
        fontsize=8.5,
        framealpha=0.9,
        labels=legend_entries,
        handles=[ax.lines[i] for i in range(len(ledgers))],
    )

    initial = None
    for ledger in ledgers.values():
        if ledger is not None and not ledger.empty:
            ledger_copy = ledger.copy()
            ledger_copy["date"] = pd.to_datetime(ledger_copy["date"])
            daily_first = ledger_copy.groupby("date")["cumulative_bankroll"].last().sort_index()
            if len(daily_first) > 0:
                initial = daily_first.iloc[0]
                break

    if initial is not None:
        ax.axhline(y=initial, color="gray", linestyle=":", alpha=0.5)

    ax.set_xlabel("Date")
    ax.set_ylabel("Bankroll ($)")
    ax.set_title("Strategy Comparison: Equity Curves", fontsize=14)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    plt.tight_layout()
    return fig


def plot_mc_fan_chart(
    bankroll_paths: np.ndarray,
    initial_bankroll: float = 10_000.0,
    figsize: tuple[int, int] = (12, 7),
    n_sample_paths: int = 50,
) -> Figure:
    """Plot Monte Carlo fan chart showing path distribution.

    Visualizes the distribution of possible bankroll paths:
    - Median path as solid line.
    - 10th-90th percentile band (darker shading).
    - 5th-95th percentile band (lighter shading).
    - Individual sampled paths (thin, transparent).

    Args:
        bankroll_paths: Array of shape (n_paths, n_slates+1).
        initial_bankroll: Initial bankroll for reference line. Default: 10,000.
        figsize: Figure size. Default: (12, 7).
        n_sample_paths: Number of individual paths to overlay. Default: 50.

    Returns:
        Matplotlib Figure object.

    Examples:
        >>> fig = plot_mc_fan_chart(paths, initial_bankroll=10000)
        >>> fig.savefig("mc_fan.png")
    """
    _apply_style()

    n_paths, n_steps = bankroll_paths.shape
    x = np.arange(n_steps)

    p05 = np.percentile(bankroll_paths, 5, axis=0)
    p10 = np.percentile(bankroll_paths, 10, axis=0)
    p50 = np.median(bankroll_paths, axis=0)
    p90 = np.percentile(bankroll_paths, 90, axis=0)
    p95 = np.percentile(bankroll_paths, 95, axis=0)
    mean_path = np.mean(bankroll_paths, axis=0)

    fig, ax = plt.subplots(figsize=figsize)

    # Individual sample paths
    sample_indices = np.random.choice(n_paths, min(n_sample_paths, n_paths), replace=False)
    for idx in sample_indices:
        ax.plot(x, bankroll_paths[idx], color="#457b9d", alpha=0.05,
                linewidth=0.7, zorder=1)

    # Confidence bands
    ax.fill_between(x, p05, p95, alpha=0.12, color="#457b9d",
                    label="5th–95th Pctile", zorder=2)
    ax.fill_between(x, p10, p90, alpha=0.25, color="#457b9d",
                    label="10th–90th Pctile", zorder=3)

    # Median and mean paths
    ax.plot(x, p50, color="#457b9d", linewidth=2.5, label="Median", zorder=5)
    ax.plot(x, mean_path, color="#e63946", linewidth=1.8, linestyle="--",
            label="Mean", zorder=4, alpha=0.8)

    # Reference lines
    ax.axhline(y=initial_bankroll, color="gray", linestyle=":", alpha=0.6,
               label=f"Initial: ${initial_bankroll:,.0f}")
    ax.axhline(y=initial_bankroll * 2, color="green", linestyle=":", alpha=0.4,
               label=f"2x: ${initial_bankroll*2:,.0f}")
    ax.axhline(y=initial_bankroll * 0.5, color="red", linestyle=":", alpha=0.4,
               label=f"0.5x: ${initial_bankroll*0.5:,.0f}")

    # Compute and annotate probability of ruin and 2x
    prob_ruin = float(np.mean(bankroll_paths[:, -1] < 0.1 * initial_bankroll))
    prob_2x = float(np.mean(bankroll_paths[:, -1] > 2 * initial_bankroll))

    ax.text(
        0.02, 0.97,
        f"n_paths={n_paths:,}\n"
        f"Median final: ${p50[-1]:,.0f}\n"
        f"P(ruin): {prob_ruin:.1%}\n"
        f"P(2x): {prob_2x:.1%}",
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    ax.set_xlabel("Slate (Day Index)")
    ax.set_ylabel("Bankroll ($)")
    ax.set_title(f"Monte Carlo Fan Chart ({n_paths:,} paths)", fontsize=13)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    return fig


def plot_risk_metrics_table(
    metrics: dict,
    figsize: tuple[int, int] = (10, 8),
) -> Figure:
    """Render key risk metrics as a formatted matplotlib table.

    Args:
        metrics: Dictionary from compute_metrics().
        figsize: Figure size. Default: (10, 8).

    Returns:
        Matplotlib Figure with formatted metrics table.

    Examples:
        >>> fig = plot_risk_metrics_table(compute_metrics(ledger))
        >>> fig.savefig("metrics.png")
    """
    _apply_style()

    # Organize metrics for display
    rows = [
        ("Win Rate", f"{metrics.get('win_rate', 0):.1%}"),
        ("Total Bets", f"{metrics.get('total_bets', 0):,}"),
        ("Wins / Losses", f"{metrics.get('total_won', 0):,} / {metrics.get('total_lost', 0):,}"),
        ("Total Staked", f"${metrics.get('total_staked', 0):,.2f}"),
        ("Net P&L", f"${metrics.get('total_pnl', 0):,.2f}"),
        ("ROI", f"{metrics.get('roi', 0):.2%}"),
        ("Avg Edge", f"{metrics.get('avg_edge', 0):.3f}"),
        ("Avg Odds", f"{metrics.get('avg_odds', 0):.3f}"),
        ("Final Bankroll", f"${metrics.get('bankroll_final', 0):,.2f}"),
        ("Peak Bankroll", f"${metrics.get('bankroll_peak', 0):,.2f}"),
        ("Max Drawdown", f"{metrics.get('max_drawdown', 0):.1%}"),
        ("Max DD Duration", f"{metrics.get('max_drawdown_duration', 0)} days"),
        ("Sharpe Ratio", f"{metrics.get('sharpe_ratio', 0):.3f}"),
        ("Sortino Ratio", f"{metrics.get('sortino_ratio', 0):.3f}"),
        ("Calmar Ratio", f"{metrics.get('calmar_ratio', 0):.3f}"),
        ("Longest Losing Streak", f"{metrics.get('longest_losing_streak', 0)} bets"),
        ("Profit Factor", f"{metrics.get('profit_factor', 0):.3f}"),
    ]

    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")

    table = ax.table(
        cellText=[[r[0], r[1]] for r in rows],
        colLabels=["Metric", "Value"],
        loc="center",
        cellLoc="left",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)

    # Style header
    for j in range(2):
        table[0, j].set_facecolor("#457b9d")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Alternate row shading
    for i in range(1, len(rows) + 1):
        color = "#f8f9fa" if i % 2 == 0 else "white"
        for j in range(2):
            table[i, j].set_facecolor(color)

        # Color P&L row based on sign
        if "P&L" in rows[i-1][0]:
            pnl = metrics.get("total_pnl", 0)
            for j in range(2):
                table[i, j].set_facecolor("#d4edda" if pnl >= 0 else "#f8d7da")

    ax.set_title("Portfolio Performance Metrics", fontsize=14, pad=20, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_kelly_sensitivity(
    model_prob: float,
    odds: float,
    n_mc_paths: int = 1000,
    n_bets_per_path: int = 500,
    figsize: tuple[int, int] = (13, 11),
) -> Figure:
    """2x2 panel sensitivity analysis of Kelly fraction choices.

    Panels:
    1. Kelly stake vs edge (for fixed odds).
    2. Expected log growth rate vs fraction of Kelly.
    3. P(reach 2x bankroll before 0.5x bankroll) vs Kelly fraction.
    4. Expected time to 2x bankroll vs Kelly fraction.

    Panels 3 and 4 are computed via Monte Carlo simulation.

    Args:
        model_prob: Win probability for the bet.
        odds: Decimal odds.
        n_mc_paths: MC paths for panels 3 & 4. Default: 1000.
        n_bets_per_path: Bets per MC path. Default: 500.
        figsize: Figure size. Default: (13, 11).

    Returns:
        Matplotlib Figure with 2x2 panel layout.

    Examples:
        >>> fig = plot_kelly_sensitivity(0.55, 1.909)
        >>> fig.savefig("kelly_sensitivity.png")
    """
    from src.kelly.single_kelly import kelly_criterion, kelly_expected_log_growth

    _apply_style()

    f_star = kelly_criterion(model_prob, odds)
    fractions_of_kelly = np.linspace(0.05, 2.0, 80)
    f_values = fractions_of_kelly * f_star
    f_values = np.clip(f_values, 0, 0.999)

    fig = plt.figure(figsize=figsize)
    gs = GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    # Panel 1: Kelly stake vs edge (fixed odds)
    ax1 = fig.add_subplot(gs[0, 0])
    edges = np.linspace(-0.05, 0.15, 100)
    implied_prob = 1.0 / odds
    kelly_stakes = np.array([
        kelly_criterion(float(np.clip(implied_prob + e, 0.01, 0.99)), odds)
        for e in edges
    ])
    ax1.plot(edges * 100, kelly_stakes * 100, color="#457b9d", linewidth=2.5)
    ax1.axvline(x=(model_prob - implied_prob) * 100, color="red",
                linestyle="--", label=f"Current edge: {(model_prob-implied_prob):.3f}")
    ax1.axhline(y=0, color="gray", linewidth=0.8)
    ax1.set_xlabel("Edge (%)")
    ax1.set_ylabel("Kelly Stake (% bankroll)")
    ax1.set_title(f"Kelly Stake vs Edge\n(odds={odds:.3f})", fontsize=11)
    ax1.legend(fontsize=8)
    ax1.set_ylim(bottom=0)

    # Panel 2: Expected log growth vs fraction of Kelly
    ax2 = fig.add_subplot(gs[0, 1])
    g_values = np.array([
        kelly_expected_log_growth(model_prob, odds, float(f))
        if f > 0 else 0.0
        for f in f_values
    ])
    ax2.plot(fractions_of_kelly, g_values * 100, color="#2a9d8f", linewidth=2.5)
    ax2.axvline(x=1.0, color="red", linestyle="--", label="Full Kelly (1x)")
    ax2.axvline(x=0.25, color="orange", linestyle="--", label="Quarter Kelly (0.25x)")
    ax2.axvline(x=0.5, color="blue", linestyle="--", alpha=0.7, label="Half Kelly (0.5x)")
    ax2.axhline(y=0, color="gray", linewidth=0.8)
    ax2.set_xlabel("Fraction of Kelly")
    ax2.set_ylabel("Expected Log Growth (%)")
    ax2.set_title(f"Growth Rate vs Kelly Fraction\n(p={model_prob:.3f}, odds={odds:.3f})", fontsize=11)
    ax2.legend(fontsize=7)

    # Panels 3 & 4: Monte Carlo simulations
    rng = np.random.default_rng(42)
    test_fractions = np.linspace(0.1, 2.0, 20)
    prob_2x_before_half = []
    expected_time_to_2x = []

    for frac in test_fractions:
        f = frac * f_star
        f = min(f, 0.99)
        n_success = 0
        times_to_2x = []

        for _ in range(n_mc_paths):
            bankroll = 1.0
            hit_2x = False
            for t in range(n_bets_per_path):
                if bankroll <= 0.5:
                    break
                if bankroll >= 2.0:
                    n_success += 1
                    times_to_2x.append(t)
                    hit_2x = True
                    break
                win = rng.binomial(1, model_prob)
                if win:
                    bankroll *= (1 + f * (odds - 1))
                else:
                    bankroll *= (1 - f)

        prob_2x_before_half.append(n_success / n_mc_paths)
        expected_time_to_2x.append(np.mean(times_to_2x) if times_to_2x else n_bets_per_path)

    # Panel 3: P(2x before 0.5x) vs fraction
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(test_fractions, prob_2x_before_half, "o-", color="#8338ec",
             linewidth=2, markersize=5)
    ax3.axvline(x=1.0, color="red", linestyle="--", alpha=0.7, label="Full Kelly")
    ax3.axvline(x=0.25, color="orange", linestyle="--", alpha=0.7, label="Quarter Kelly")
    ax3.set_xlabel("Fraction of Kelly")
    ax3.set_ylabel("P(reach 2x before 0.5x)")
    ax3.set_title(f"Ruin Probability vs Kelly Fraction\n(MC: {n_mc_paths} paths)", fontsize=11)
    ax3.legend(fontsize=8)
    ax3.set_ylim(0, 1)

    # Panel 4: Expected time to 2x vs fraction
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(test_fractions, expected_time_to_2x, "s-", color="#e63946",
             linewidth=2, markersize=5)
    ax4.axvline(x=1.0, color="red", linestyle="--", alpha=0.7, label="Full Kelly")
    ax4.axvline(x=0.25, color="orange", linestyle="--", alpha=0.7, label="Quarter Kelly")
    ax4.set_xlabel("Fraction of Kelly")
    ax4.set_ylabel("Expected Bets to 2x")
    ax4.set_title(f"Time to 2x Bankroll vs Kelly Fraction\n(MC: {n_mc_paths} paths)", fontsize=11)
    ax4.legend(fontsize=8)

    fig.suptitle(
        f"Kelly Criterion Sensitivity Analysis\n"
        f"p={model_prob:.3f}, odds={odds:.3f}, f*={f_star:.4f}",
        fontsize=13, fontweight="bold",
    )

    return fig


def plot_correlation_impact(
    bets: list[Bet],
    figsize: tuple[int, int] = (14, 6),
) -> Figure:
    """Show correlation matrix heatmap and correlated vs uncorrelated weights.

    Two-panel figure:
    1. Correlation matrix heatmap.
    2. Side-by-side bar chart: weights with vs without correlation.

    Args:
        bets: List of Bet objects to analyze.
        figsize: Figure size. Default: (14, 6).

    Returns:
        Matplotlib Figure object.

    Examples:
        >>> fig = plot_correlation_impact(bets)
        >>> fig.savefig("correlation_impact.png")
    """
    from src.bet_modeling.correlation import BetCorrelationEstimator
    from src.kelly.multi_kelly import multi_kelly_optimize, multi_kelly_uncorrelated

    _apply_style()

    estimator = BetCorrelationEstimator()
    corr_matrix = estimator.build_correlation_matrix(bets)

    probs = np.array([b.model_prob for b in bets])
    odds = np.array([b.decimal_odds for b in bets])

    # Compute weights with and without correlation
    f_corr = multi_kelly_optimize(probs, odds, corr_matrix, n_scenarios=20_000)
    f_uncorr = multi_kelly_uncorrelated(probs, odds)

    n_bets = len(bets)
    labels = [f"Bet {i+1}\n({b.market_type[:3]})" for i, b in enumerate(bets)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Panel 1: Correlation heatmap
    mask = np.eye(n_bets, dtype=bool)
    sns.heatmap(
        corr_matrix,
        ax=ax1,
        annot=n_bets <= 10,
        fmt=".2f" if n_bets <= 10 else "",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        xticklabels=labels if n_bets <= 10 else False,
        yticklabels=labels if n_bets <= 10 else False,
        square=True,
        linewidths=0.5 if n_bets <= 10 else 0,
    )
    ax1.set_title(f"Bet Correlation Matrix\n({n_bets} bets)", fontsize=12)

    # Panel 2: Weight comparison bar chart
    x = np.arange(min(n_bets, 15))
    width = 0.35
    display_labels = labels[:15]
    f_corr_display = f_corr[:15]
    f_uncorr_display = f_uncorr[:15]

    bars1 = ax2.bar(x - width/2, f_uncorr_display * 100, width,
                    label="Without Correlation", color="#457b9d", alpha=0.8)
    bars2 = ax2.bar(x + width/2, f_corr_display * 100, width,
                    label="With Correlation", color="#e63946", alpha=0.8)

    ax2.set_xlabel("Bet")
    ax2.set_ylabel("Stake (% of bankroll)")
    ax2.set_title("Optimal Weights: Correlated vs Uncorrelated\n(Multi-Kelly)", fontsize=11)
    ax2.set_xticks(x)
    ax2.set_xticklabels(display_labels, fontsize=8, rotation=30)
    ax2.legend(fontsize=9)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}%"))

    # Annotate totals
    ax2.text(
        0.98, 0.95,
        f"Total (no corr): {f_uncorr.sum()*100:.1f}%\n"
        f"Total (with corr): {f_corr.sum()*100:.1f}%",
        transform=ax2.transAxes,
        ha="right", va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    plt.tight_layout()
    return fig


def plot_efficient_frontier_chart(
    frontier: pd.DataFrame,
    figsize: tuple[int, int] = (10, 7),
) -> Figure:
    """Plot the efficient frontier with risk-return tradeoff.

    Scatter plot of portfolio risk vs expected return, colored by risk aversion.
    Annotates the tangency (max-Sharpe) portfolio.

    Args:
        frontier: DataFrame from efficient_frontier() or cvar_efficient_frontier().
            Expected columns: portfolio_risk, portfolio_return, risk_aversion or cvar.
        figsize: Figure size. Default: (10, 7).

    Returns:
        Matplotlib Figure object.

    Examples:
        >>> frontier = efficient_frontier(mu, sigma)
        >>> fig = plot_efficient_frontier_chart(frontier)
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=figsize)

    # Determine color axis
    if "risk_aversion" in frontier.columns:
        color_col = "risk_aversion"
        color_label = "Risk Aversion (λ)"
        color_scale = np.log10(frontier[color_col] + 1)
    elif "min_return_target" in frontier.columns:
        color_col = "min_return_target"
        color_label = "Min Return Target"
        color_scale = frontier[color_col]
    else:
        color_scale = np.arange(len(frontier))
        color_label = "Index"

    scatter = ax.scatter(
        frontier["portfolio_risk"] * 100,
        frontier["portfolio_return"] * 100,
        c=color_scale,
        cmap="viridis_r",
        s=80,
        alpha=0.8,
        zorder=5,
    )
    plt.colorbar(scatter, ax=ax, label=color_label)

    # Connect points with line
    sorted_frontier = frontier.sort_values("portfolio_risk")
    ax.plot(
        sorted_frontier["portfolio_risk"] * 100,
        sorted_frontier["portfolio_return"] * 100,
        color="gray", linewidth=1.0, alpha=0.5, zorder=4,
    )

    # Annotate max-Sharpe portfolio
    if "sharpe" in frontier.columns:
        max_sharpe_idx = frontier["sharpe"].idxmax()
        best = frontier.loc[max_sharpe_idx]
        ax.scatter(
            best["portfolio_risk"] * 100,
            best["portfolio_return"] * 100,
            s=200, marker="*", color="gold", zorder=10,
            edgecolors="darkorange", linewidths=1.5,
            label=f"Max Sharpe: {best['sharpe']:.3f}",
        )
        ax.annotate(
            "Max Sharpe",
            xy=(best["portfolio_risk"] * 100, best["portfolio_return"] * 100),
            xytext=(best["portfolio_risk"] * 100 + 0.3, best["portfolio_return"] * 100 + 0.002),
            fontsize=9,
        )

    ax.set_xlabel("Portfolio Risk (Std Dev, %)")
    ax.set_ylabel("Portfolio Expected Return (%)")
    ax.set_title("Efficient Frontier: Risk–Return Tradeoff", fontsize=13)
    ax.legend(fontsize=9)

    plt.tight_layout()
    return fig
