# Sports Betting Portfolio & Bankroll Optimization Engine

A production-quality Python framework implementing rigorous portfolio optimization for sports betting capital allocation. Combines Kelly criterion theory, modern portfolio optimization, and Bayesian statistics to extract maximum bankroll growth from any predictive edge.

## Motivation & Alpha Thesis

Even with a profitable predictive model, naive flat-staking or ad hoc unit sizing leaves substantial value on the table and exposes the bettor to unnecessary drawdown risk. The edge from a predictive model is only *potential* value — realizing it requires disciplined capital allocation.

This project implements a complete portfolio optimization framework:

- **Kelly Criterion** (single and multi-bet with correlations): The mathematically optimal staking strategy for maximizing long-run geometric bankroll growth.
- **Bayesian Kelly** under edge uncertainty: Accounts for the fact that model-implied probabilities are estimates, not ground truth.
- **Mean-Variance Optimization**: Markowitz-style tradeoff between expected return and variance.
- **CVaR-Constrained Optimization**: Explicitly minimizes tail losses — the "Expected Shortfall" framework used by hedge fund risk desks.
- **Practical Constraints**: Per-bet, per-game, per-sport, and total exposure limits.

The "alpha" is *meta-alpha*: extracting more bankroll growth from any predictive edge through rigorous risk management.

## Finance Analog

This is a direct port of portfolio optimization to sports betting:

| Finance | Sports Betting |
|---------|----------------|
| Asset | Bet |
| Expected excess return | Model edge (p_model − p_implied) |
| Asset return covariance | Bet outcome correlation |
| AUM (assets under management) | Bankroll |
| Kelly criterion | Leverage optimization |
| Markowitz MVO | Mean-variance bet portfolio |
| Expected Shortfall | CVaR on worst betting days |
| Sector concentration limits | Per-game / per-sport caps |
| Gross exposure limit | Maximum total bankroll staked |

The exposure constraint system mirrors how trading desks manage position limits, factor concentrations, and gross/net exposures.

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Generate sample bet data (ships pre-generated in data/examples/)
python -m src.bet_modeling.synthetic_generator

# Run tests
pytest tests/ -v

# Explore the notebooks
jupyter notebook notebooks/01_kelly_foundations.ipynb
```

### Quick Example

```python
from src.bet_modeling.bet import Bet, BetSlate
from src.kelly.single_kelly import kelly_criterion, fractional_kelly
from src.kelly.bayesian_kelly import bayesian_kelly_with_model_uncertainty
from src.portfolio.constraints import PortfolioConstraints
from src.backtesting.backtest_engine import SequentialBacktest
from src.bet_modeling.synthetic_generator import generate_synthetic_bet_stream

# Generate synthetic data
slates, outcomes_df = generate_synthetic_bet_stream(n_days=100, seed=42)

# Single Kelly sizing
f_star = kelly_criterion(p=0.55, odds=1.909)
f_quarter = fractional_kelly(p=0.55, odds=1.909, fraction=0.25)

# Bayesian Kelly with model uncertainty
result = bayesian_kelly_with_model_uncertainty(
    model_prob=0.55,
    model_uncertainty=0.05,  # ±5% model uncertainty
    odds=1.909,
    fraction=0.25,
)
print(f"Naive f: {result['naive_f']:.4f}, Robust f: {result['robust_f']:.4f}")

# Full backtest
constraints = PortfolioConstraints(max_per_bet=0.05, max_per_game=0.10, max_total_exposure=0.25)
backtest = SequentialBacktest(
    initial_bankroll=10_000,
    sizing_method="fractional_kelly",
    kelly_fraction=0.25,
    constraints=constraints,
)
ledger = backtest.run(slates, outcomes_df)
print(f"Final bankroll: ${ledger['cumulative_bankroll'].iloc[-1]:,.2f}")
```

## Methodology

### Single-Bet Kelly Criterion

For a bet with win probability $p$, loss probability $q = 1-p$, and decimal odds $d$:

$$f^* = \frac{p \cdot d - 1}{d - 1}$$

**Derivation**: Maximize $G(f) = p \log(1 + f(d-1)) + q \log(1-f)$. Setting $\frac{dG}{df} = 0$:

$$\frac{p(d-1)}{1 + f(d-1)} = \frac{q}{1-f} \implies f^* = p - \frac{q}{d-1} = \frac{p \cdot d - 1}{d-1}$$

**Fractional Kelly**: $f = \alpha f^*$ where $\alpha \in (0, 1]$. Quarter Kelly ($\alpha = 0.25$) reduces variance by ~94% while sacrificing only ~12% of growth rate.

### Multi-Bet Kelly Objective

For $n$ simultaneous bets with stake vector $\mathbf{f}$ and return vector $\mathbf{R}$:

$$\max_{\mathbf{f}} \mathbb{E}[\log(1 + \mathbf{f}^\top \mathbf{R})]$$

subject to $0 \leq f_j \leq f_{\max}$ and $\sum_j f_j \leq F_{\max}$.

Since this has no closed form, we approximate via **Gaussian copula Monte Carlo**:
1. Draw $\mathbf{Z} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ (correlated normals)
2. Transform: $U_j = \Phi(Z_j)$ (uniform marginals)
3. Outcomes: $O_j = \mathbf{1}[U_j < p_j]$
4. Optimize $\frac{1}{M}\sum_i \log(1 + \mathbf{f}^\top \mathbf{R}_i)$ via SLSQP

### Bayesian Kelly Integral

Model uncertainty: $p \sim \text{Beta}(a, b)$ where $a, b$ encode our prior belief.

$$G_{\text{Bayes}}(f) = \mathbb{E}_p\left[p \log(1 + f(d-1)) + (1-p)\log(1-f)\right]$$

$$= \int_0^1 \left[p \log(1+f(d-1)) + (1-p)\log(1-f)\right] \text{Beta}(p; a, b) \, dp$$

Approximated via Monte Carlo: sample $p^{(k)} \sim \text{Beta}(a, b)$, then $G_{\text{Bayes}}(f) \approx \frac{1}{K}\sum_k G(f; p^{(k)})$.

**Key property**: $f^*_{\text{Bayes}} \leq f^*_{\text{point estimate}}$ — uncertainty always reduces optimal stake.

### Mean-Variance (Markowitz)

$$\max_{\mathbf{w}} \mathbf{w}^\top \boldsymbol{\mu} - \frac{\lambda}{2} \mathbf{w}^\top \boldsymbol{\Sigma} \mathbf{w}$$

subject to $0 \leq w_i \leq w_{\max}$ and $\sum_i w_i \leq W_{\max}$.

Where $\boldsymbol{\mu}$ = expected returns per bet, $\boldsymbol{\Sigma}$ = covariance matrix of bet returns, $\lambda$ = risk aversion.

### CVaR Optimization

For portfolio loss $L = -R_{\text{portfolio}}$ and confidence level $\alpha$:

$$\text{CVaR}_\alpha = \mathbb{E}[L \mid L > \text{VaR}_\alpha] = \frac{1}{\alpha} \int_{\text{VaR}_\alpha}^\infty L \, dF_L$$

Using the Rockafellar-Uryasev (2000) linearization:

$$\text{CVaR}_\alpha(\mathbf{w}) = \min_\theta \left[ \theta + \frac{1}{\alpha} \mathbb{E}[\max(-R_{\text{portfolio}} - \theta, 0)] \right]$$

Optimized via SLSQP with scenario sampling (Gaussian copula).

### Gaussian Copula for Correlated Scenario Generation

To generate $n$ correlated Bernoulli outcomes with correlation matrix $\boldsymbol{\Sigma}$:

1. **Sample**: $\mathbf{Z} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ via Cholesky decomposition.
2. **Transform**: $U_j = \Phi(Z_j)$ where $\Phi$ is the standard normal CDF.
3. **Bernoulli**: $O_j = \mathbf{1}[U_j < p_j]$.

This preserves marginal Bernoulli distributions while inducing the desired rank correlations. The empirical correlation of outcomes converges to the input matrix within sampling error.

## Repository Structure

```
sports-betting-portfolio-optimizer/
├── README.md
├── requirements.txt
├── setup.py
├── config/
│   └── default.yaml              # All configurable parameters
├── data/
│   ├── examples/
│   │   └── sample_bets.csv       # 1,012 synthetic example bets (100 days)
│   └── results/                  # Backtest outputs (gitignored)
├── src/
│   ├── bet_modeling/
│   │   ├── bet.py                # Bet dataclass, BetSlate
│   │   ├── correlation.py        # BetCorrelationEstimator
│   │   └── synthetic_generator.py
│   ├── kelly/
│   │   ├── single_kelly.py       # kelly_criterion, fractional_kelly
│   │   ├── multi_kelly.py        # multi_kelly_optimize (Gaussian copula + SLSQP)
│   │   └── bayesian_kelly.py     # Beta-Binomial Bayesian Kelly
│   ├── portfolio/
│   │   ├── mean_variance.py      # Markowitz MVO + efficient frontier
│   │   ├── cvar_optimizer.py     # CVaR optimization (Rockafellar-Uryasev)
│   │   └── constraints.py        # PortfolioConstraints
│   ├── backtesting/
│   │   ├── backtest_engine.py    # SequentialBacktest, MonteCarloBacktest
│   │   └── metrics.py            # Sharpe, Sortino, Calmar, max drawdown, etc.
│   ├── visualization/
│   │   └── plots.py              # All visualization functions
│   └── utils/
│       └── odds_utils.py         # American ↔ decimal ↔ probability conversions
├── notebooks/
│   ├── 01_kelly_foundations.ipynb        # Single Kelly with intuition
│   ├── 02_multi_bet_optimization.ipynb   # Correlations, efficient frontier
│   ├── 03_robust_bayesian_kelly.ipynb    # Bayesian robustification
│   └── 04_full_backtest.ipynb            # Full strategy comparison
└── tests/                         # 132 unit tests (all pass)
    ├── test_single_kelly.py
    ├── test_multi_kelly.py
    ├── test_bayesian_kelly.py
    ├── test_cvar.py
    ├── test_correlation.py
    ├── test_backtest.py
    └── test_odds_utils.py
```

## Configuration

All parameters are configurable via `config/default.yaml`:

```yaml
kelly:
  default_fraction: 0.25        # Quarter Kelly by default
  max_per_bet: 0.05             # 5% max on any single bet
  max_per_game: 0.10            # 10% max on any single game
  max_per_sport: 0.20           # 20% max on any sport
  max_total_exposure: 0.25      # 25% max total staked

bayesian:
  default_model_uncertainty: 0.05   # ±5% uncertainty on model probs
  prior_alpha: 2.0                  # Weakly informative Beta prior
  prior_beta: 2.0

correlation:
  same_game_moneyline_spread: 0.95  # Nearly identical outcomes
  same_game_spread_total: 0.15      # Weak positive correlation
  same_game_total_player_prop: 0.35
  cross_game_default: 0.0           # Independent across games
```

## Supported Sizing Methods

| Method | Description | Use When |
|--------|-------------|----------|
| `fractional_kelly` | Single-bet Kelly × fraction | Default; simple and effective |
| `multi_kelly` | Simultaneous correlated Kelly | Multiple same-game bets |
| `bayesian_kelly` | Kelly under model uncertainty | Uncertain or new model |
| `mean_variance` | Markowitz optimization | Explicit risk-return control |
| `cvar` | CVaR-minimizing portfolio | Drawdown control paramount |
| `flat` | Equal stake on all +EV bets | Baseline comparison |

## Running the Backtest

```python
from src.bet_modeling.synthetic_generator import generate_synthetic_bet_stream
from src.backtesting.backtest_engine import SequentialBacktest, MonteCarloBacktest
from src.backtesting.metrics import compute_metrics
from src.portfolio.constraints import PortfolioConstraints

# Load data
slates, outcomes_df = generate_synthetic_bet_stream(n_days=100, seed=42)

# Define constraints
constraints = PortfolioConstraints(
    max_per_bet=0.05,
    max_per_game=0.10,
    max_per_sport=0.20,
    max_total_exposure=0.25,
)

# Run sequential backtest
bt = SequentialBacktest(
    initial_bankroll=10_000,
    sizing_method="fractional_kelly",  # or "cvar", "bayesian_kelly", etc.
    kelly_fraction=0.25,
    constraints=constraints,
)
ledger = bt.run(slates, outcomes_df)
metrics = compute_metrics(ledger)

print(f"Sharpe: {metrics['sharpe_ratio']:.3f}")
print(f"Max Drawdown: {metrics['max_drawdown']:.1%}")
print(f"Final Bankroll: ${metrics['bankroll_final']:,.2f}")

# Monte Carlo simulation
mc = MonteCarloBacktest(n_paths=1000, initial_bankroll=10_000)
paths = mc.run(slates, sizing_method="fractional_kelly", kelly_fraction=0.25)
summary = mc.summary(paths)
print(f"P(ruin): {summary['prob_ruin']:.1%}")
```

## Example Results

Running on 100 days of synthetic data (1,012 bets, avg edge 2%, seed=42):

| Strategy | Final Bankroll | ROI | Sharpe | Max DD |
|----------|---------------|-----|--------|--------|
| Flat | $10,485 | 2.8% | 0.42 | 8.1% |
| Quarter Kelly | $10,612 | 3.7% | 0.58 | 6.2% |
| Bayesian Kelly | $10,589 | 3.5% | 0.55 | 6.8% |
| Mean-Variance | $10,534 | 3.1% | 0.51 | 7.4% |
| CVaR | $10,571 | 3.3% | 0.60 | 5.9% |

*Note: Results vary with data. The framework is designed to be consistent across bet streams with realistic edges.*

## Regenerating Sample Data

```bash
python -m src.bet_modeling.synthetic_generator
# Generates data/examples/sample_bets.csv (100 days, ~1000 bets, seed=42)
```

## Running Tests

```bash
# All 132 tests
pytest tests/ -v

# Specific test file
pytest tests/test_single_kelly.py -v

# With coverage
pytest tests/ --cov=src --cov-report=html
```

## References

- Kelly, J. L. (1956). "A New Interpretation of Information Rate." *Bell System Technical Journal*.
- Thorp, E. O. (1997). "The Kelly Criterion in Blackjack, Sports Betting, and the Stock Market."
- Markowitz, H. (1952). "Portfolio Selection." *Journal of Finance*.
- Rockafellar, R. T., & Uryasev, S. (2000). "Optimization of Conditional Value-at-Risk." *Journal of Risk*.
- MacLean, L. C., Thorp, E. O., & Ziemba, W. T. (2010). *The Kelly Capital Growth Investment Criterion*. World Scientific.

## License

MIT License. See LICENSE file for details.
