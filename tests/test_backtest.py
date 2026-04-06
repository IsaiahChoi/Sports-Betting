"""Tests for backtest engine.

Verifies:
- Ledger structure and content.
- PnL computation correctness.
- Bankroll tracking.
- Known-outcome hand-computed backtest.
- Monte Carlo summary statistics.
"""

import numpy as np
import pandas as pd
import pytest
from datetime import datetime, date

from src.bet_modeling.bet import Bet, BetSlate
from src.backtesting.backtest_engine import SequentialBacktest, MonteCarloBacktest
from src.backtesting.metrics import compute_metrics, compute_daily_returns
from src.portfolio.constraints import PortfolioConstraints


def make_bet(
    bet_id: str,
    game_id: str = "g1",
    market_type: str = "spread",
    model_prob: float = 0.55,
    decimal_odds: float = 2.0,
    team: str | None = "LAL",
    sport: str = "NBA",
) -> Bet:
    """Helper to create Bet objects."""
    return Bet(
        bet_id=bet_id,
        game_id=game_id,
        market_type=market_type,
        description=f"Test {bet_id}",
        decimal_odds=decimal_odds,
        model_prob=model_prob,
        book_implied_prob=1.0 / decimal_odds,
        timestamp=datetime(2024, 1, 15, 12, 0),
        sport=sport,
        team=team,
    )


class TestSequentialBacktest:
    """Tests for SequentialBacktest."""

    def _make_simple_setup(self):
        """Create 2 slates with 3 positive EV bets each, known outcomes."""
        # Bets: p=0.6, odds=2.0, so EV > 0 (Kelly = 0.2, quarter = 0.05)
        slates = []
        outcome_records = []

        for day_idx in range(2):
            day = date(2024, 1, day_idx + 1)
            bets = []
            for i in range(3):
                bid = f"bet_d{day_idx}_b{i}"
                bet = make_bet(bid, model_prob=0.6, decimal_odds=2.0)
                bets.append(bet)
            slates.append(BetSlate(bets=bets, date=day))

        # Day 0: all wins; Day 1: all losses
        for day_idx in range(2):
            for i in range(3):
                bid = f"bet_d{day_idx}_b{i}"
                outcome = 1 if day_idx == 0 else 0
                outcome_records.append({"bet_id": bid, "outcome": outcome})

        outcomes_df = pd.DataFrame(outcome_records)
        return slates, outcomes_df

    def test_ledger_has_required_columns(self):
        """Ledger must contain required columns."""
        slates, outcomes_df = self._make_simple_setup()
        bt = SequentialBacktest(
            initial_bankroll=10000.0,
            sizing_method="fractional_kelly",
            kelly_fraction=0.25,
            verbose=False,
        )
        ledger = bt.run(slates, outcomes_df)

        required_cols = {
            "date", "bet_id", "game_id", "decimal_odds", "model_prob",
            "edge", "stake_fraction", "stake_dollars", "outcome",
            "pnl", "cumulative_bankroll",
        }
        assert required_cols.issubset(set(ledger.columns))

    def test_all_wins_increase_bankroll(self):
        """All winning bets must increase the bankroll."""
        slates = [BetSlate(
            bets=[make_bet("win1", model_prob=0.6, decimal_odds=2.0)],
            date=date(2024, 1, 1),
        )]
        outcomes_df = pd.DataFrame([{"bet_id": "win1", "outcome": 1}])

        bt = SequentialBacktest(
            initial_bankroll=10000.0,
            sizing_method="fractional_kelly",
            kelly_fraction=0.25,
            verbose=False,
        )
        ledger = bt.run(slates, outcomes_df)

        assert ledger["cumulative_bankroll"].iloc[-1] > 10000.0

    def test_all_losses_decrease_bankroll(self):
        """All losing bets must decrease the bankroll."""
        slates = [BetSlate(
            bets=[make_bet("loss1", model_prob=0.6, decimal_odds=2.0)],
            date=date(2024, 1, 1),
        )]
        outcomes_df = pd.DataFrame([{"bet_id": "loss1", "outcome": 0}])

        bt = SequentialBacktest(
            initial_bankroll=10000.0,
            sizing_method="fractional_kelly",
            kelly_fraction=0.25,
            verbose=False,
        )
        ledger = bt.run(slates, outcomes_df)

        assert ledger["cumulative_bankroll"].iloc[-1] < 10000.0

    def test_hand_computed_backtest(self):
        """Verify exact PnL against hand-computed values.

        Setup:
            - Initial bankroll: $10,000
            - 1 bet: p=0.6, odds=2.0, quarter Kelly → f = 0.25 * 0.2 = 0.05
            - Stake: 0.05 * 10000 = $500
            - Win: PnL = 500 * (2.0 - 1) = +$500. Bankroll = $10,500.
        """
        initial_bankroll = 10_000.0
        bet = make_bet("test_bet", model_prob=0.6, decimal_odds=2.0)
        slate = BetSlate(bets=[bet], date=date(2024, 1, 1))
        outcomes_df = pd.DataFrame([{"bet_id": "test_bet", "outcome": 1}])

        bt = SequentialBacktest(
            initial_bankroll=initial_bankroll,
            sizing_method="fractional_kelly",
            kelly_fraction=0.25,
            constraints=PortfolioConstraints(
                max_per_bet=0.10, max_per_game=1.0, max_per_sport=1.0,
                max_total_exposure=1.0, min_bet_size=0.0
            ),
            verbose=False,
        )
        ledger = bt.run([slate], outcomes_df)

        expected_stake = 0.25 * 0.2 * initial_bankroll  # = 500
        expected_pnl = expected_stake * (2.0 - 1.0)  # = 500
        expected_final = initial_bankroll + expected_pnl  # = 10500

        assert abs(ledger["stake_dollars"].iloc[0] - expected_stake) < 1e-6
        assert abs(ledger["pnl"].iloc[0] - expected_pnl) < 1e-6
        assert abs(ledger["cumulative_bankroll"].iloc[-1] - expected_final) < 1e-6

    def test_hand_computed_loss(self):
        """Verify exact loss PnL.

        Setup:
            - Initial: $10,000. Stake: $500. Loss: PnL = -$500. Final = $9,500.
        """
        initial_bankroll = 10_000.0
        bet = make_bet("test_loss", model_prob=0.6, decimal_odds=2.0)
        slate = BetSlate(bets=[bet], date=date(2024, 1, 1))
        outcomes_df = pd.DataFrame([{"bet_id": "test_loss", "outcome": 0}])

        bt = SequentialBacktest(
            initial_bankroll=initial_bankroll,
            sizing_method="fractional_kelly",
            kelly_fraction=0.25,
            constraints=PortfolioConstraints(
                max_per_bet=0.10, max_per_game=1.0, max_per_sport=1.0,
                max_total_exposure=1.0, min_bet_size=0.0
            ),
            verbose=False,
        )
        ledger = bt.run([slate], outcomes_df)

        expected_stake = 0.25 * 0.2 * initial_bankroll  # = 500
        expected_pnl = -expected_stake  # = -500
        expected_final = initial_bankroll + expected_pnl  # = 9500

        assert abs(ledger["pnl"].iloc[0] - expected_pnl) < 1e-6
        assert abs(ledger["cumulative_bankroll"].iloc[-1] - expected_final) < 1e-6

    def test_negative_ev_bets_excluded(self):
        """Bets with negative EV should not appear in the ledger."""
        neg_ev_bet = make_bet("neg_ev", model_prob=0.40, decimal_odds=2.0)
        pos_ev_bet = make_bet("pos_ev", model_prob=0.60, decimal_odds=2.0)

        slate = BetSlate(bets=[neg_ev_bet, pos_ev_bet], date=date(2024, 1, 1))
        outcomes_df = pd.DataFrame([
            {"bet_id": "neg_ev", "outcome": 1},
            {"bet_id": "pos_ev", "outcome": 1},
        ])

        bt = SequentialBacktest(
            initial_bankroll=10000.0, sizing_method="fractional_kelly",
            kelly_fraction=0.25, verbose=False,
        )
        ledger = bt.run([slate], outcomes_df)

        assert "neg_ev" not in ledger["bet_id"].values
        assert "pos_ev" in ledger["bet_id"].values

    def test_flat_sizing_produces_equal_stakes(self):
        """Flat sizing should give equal stakes to all positive EV bets."""
        bets = [
            make_bet("b1", model_prob=0.6, decimal_odds=2.0),
            make_bet("b2", model_prob=0.55, decimal_odds=1.909),
        ]
        slate = BetSlate(bets=bets, date=date(2024, 1, 1))
        outcomes_df = pd.DataFrame([
            {"bet_id": "b1", "outcome": 1},
            {"bet_id": "b2", "outcome": 1},
        ])

        bt = SequentialBacktest(
            initial_bankroll=10000.0, sizing_method="flat", verbose=False,
        )
        ledger = bt.run([slate], outcomes_df)

        stakes = ledger["stake_fraction"].values
        assert abs(stakes[0] - stakes[1]) < 1e-9


class TestMonteCarloBacktest:
    """Tests for MonteCarloBacktest."""

    def _make_slates(self, n_slates: int = 10) -> list[BetSlate]:
        """Create simple slates for MC testing."""
        base = date(2024, 1, 1)
        return [
            BetSlate(
                bets=[make_bet(f"bet_{i}", model_prob=0.55, decimal_odds=2.0)],
                date=date(2024, 1, 1) + __import__('datetime').timedelta(days=i),
            )
            for i in range(n_slates)
        ]

    def test_paths_shape(self):
        """Bankroll paths should be (n_paths, n_slates+1)."""
        n_paths = 100
        n_slates = 10
        mc = MonteCarloBacktest(n_paths=n_paths, initial_bankroll=10000.0)
        slates = self._make_slates(n_slates)
        paths = mc.run(slates, sizing_method="fractional_kelly", seed=42)

        assert paths.shape == (n_paths, n_slates + 1)

    def test_initial_bankroll_column(self):
        """First column should be initial bankroll."""
        mc = MonteCarloBacktest(n_paths=50, initial_bankroll=10000.0)
        slates = self._make_slates(5)
        paths = mc.run(slates, sizing_method="fractional_kelly", seed=42)

        assert np.allclose(paths[:, 0], 10000.0)

    def test_summary_has_required_keys(self):
        """Summary dict must have required keys."""
        mc = MonteCarloBacktest(n_paths=100, initial_bankroll=10000.0)
        slates = self._make_slates(10)
        paths = mc.run(slates, sizing_method="flat", seed=42)
        summary = mc.summary(paths)

        required = {
            "median_final_bankroll", "mean_final_bankroll",
            "p05_final_bankroll", "p95_final_bankroll",
            "prob_ruin", "median_max_drawdown",
        }
        assert required.issubset(set(summary.keys()))

    def test_prob_ruin_in_range(self):
        """Probability of ruin must be in [0, 1]."""
        mc = MonteCarloBacktest(n_paths=100, initial_bankroll=10000.0)
        slates = self._make_slates(5)
        paths = mc.run(slates, sizing_method="fractional_kelly", seed=42)
        summary = mc.summary(paths)

        assert 0.0 <= summary["prob_ruin"] <= 1.0

    def test_positive_ev_positive_expected_growth(self):
        """With consistent positive EV bets, median final bankroll > initial."""
        mc = MonteCarloBacktest(n_paths=500, initial_bankroll=10000.0)
        # Create many slates with strong edge
        from datetime import timedelta
        slates = [
            BetSlate(
                bets=[make_bet(f"bet_{i}", model_prob=0.60, decimal_odds=2.0)],
                date=date(2024, 1, 1) + timedelta(days=i),
            )
            for i in range(50)
        ]
        paths = mc.run(slates, sizing_method="fractional_kelly", kelly_fraction=0.25, seed=42)
        summary = mc.summary(paths)

        # With p=0.6, odds=2.0, quarter Kelly should grow over 50 bets
        assert summary["median_final_bankroll"] > 10000.0


class TestComputeMetrics:
    """Tests for compute_metrics function."""

    def _make_sample_ledger(self) -> pd.DataFrame:
        """Create a small sample ledger for metrics testing."""
        records = []
        bankroll = 10000.0
        for i in range(10):
            outcome = 1 if i % 3 != 0 else 0
            stake = 500.0
            pnl = stake * 1.0 if outcome == 1 else -stake
            bankroll += pnl
            records.append({
                "date": pd.Timestamp(f"2024-01-{i+1:02d}"),
                "bet_id": f"bet_{i}",
                "game_id": f"g{i}",
                "outcome": outcome,
                "stake_dollars": stake,
                "pnl": pnl,
                "cumulative_bankroll": bankroll,
                "edge": 0.03,
                "decimal_odds": 2.0,
                "stake_fraction": 0.05,
            })
        return pd.DataFrame(records)

    def test_win_rate_in_range(self):
        """Win rate must be in [0, 1]."""
        ledger = self._make_sample_ledger()
        metrics = compute_metrics(ledger)
        assert 0.0 <= metrics["win_rate"] <= 1.0

    def test_total_bets_count(self):
        """total_bets must match ledger length."""
        ledger = self._make_sample_ledger()
        metrics = compute_metrics(ledger)
        assert metrics["total_bets"] == len(ledger)

    def test_wins_plus_losses_equals_total(self):
        """total_won + total_lost = total_bets."""
        ledger = self._make_sample_ledger()
        metrics = compute_metrics(ledger)
        assert metrics["total_won"] + metrics["total_lost"] == metrics["total_bets"]

    def test_roi_formula(self):
        """ROI = total_pnl / total_staked."""
        ledger = self._make_sample_ledger()
        metrics = compute_metrics(ledger)
        expected_roi = metrics["total_pnl"] / metrics["total_staked"]
        assert abs(metrics["roi"] - expected_roi) < 1e-10

    def test_max_drawdown_non_negative(self):
        """Max drawdown must be non-negative."""
        ledger = self._make_sample_ledger()
        metrics = compute_metrics(ledger)
        assert metrics["max_drawdown"] >= 0.0
