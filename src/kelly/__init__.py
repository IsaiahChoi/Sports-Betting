"""Kelly criterion implementations for optimal stake sizing.

Provides three Kelly variants:
- Single-bet Kelly (full and fractional).
- Multi-bet simultaneous Kelly with correlation modeling.
- Bayesian Kelly under posterior uncertainty in the edge estimate.
"""

from src.kelly.single_kelly import (
    kelly_criterion,
    fractional_kelly,
    kelly_expected_log_growth,
)
from src.kelly.multi_kelly import (
    multi_kelly_optimize,
    multi_kelly_uncorrelated,
)
from src.kelly.bayesian_kelly import (
    bayesian_kelly,
    bayesian_kelly_with_model_uncertainty,
)

__all__ = [
    "kelly_criterion",
    "fractional_kelly",
    "kelly_expected_log_growth",
    "multi_kelly_optimize",
    "multi_kelly_uncorrelated",
    "bayesian_kelly",
    "bayesian_kelly_with_model_uncertainty",
]
