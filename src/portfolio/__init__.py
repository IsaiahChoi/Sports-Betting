"""Portfolio optimization modules for sports betting capital allocation.

Provides three optimization approaches:
- Mean-variance (Markowitz) optimization for bet portfolios.
- CVaR-constrained optimization for tail-risk management.
- Portfolio constraint application (exposure caps, game/sport limits).
"""

from src.portfolio.mean_variance import mean_variance_optimize, efficient_frontier
from src.portfolio.cvar_optimizer import cvar_optimize, cvar_efficient_frontier
from src.portfolio.constraints import PortfolioConstraints

__all__ = [
    "mean_variance_optimize",
    "efficient_frontier",
    "cvar_optimize",
    "cvar_efficient_frontier",
    "PortfolioConstraints",
]
