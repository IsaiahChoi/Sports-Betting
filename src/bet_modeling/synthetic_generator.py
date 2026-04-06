"""Synthetic bet stream generator for backtesting and demonstration.

Generates realistic synthetic bet streams with configurable parameters.
The generator models:
- Multiple sports and market types with realistic odds distributions.
- A model with small positive average edge and noise (simulating a decent
  but imperfect predictive model).
- A "true" probability that differs from the model probability, representing
  model error.
- Within-game correlations via shared game IDs.

Usage:
    python -m src.bet_modeling.synthetic_generator
    # Generates data/examples/sample_bets.csv
"""

from __future__ import annotations

import os
import sys
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.bet_modeling.bet import Bet, BetSlate


# Sports and teams for realistic bet descriptions
SPORTS_TEAMS = {
    "NBA": [
        "LAL", "GSW", "BOS", "MIA", "PHX", "MIL", "DEN", "MEM",
        "PHI", "CLE", "LAC", "NYK", "DAL", "CHI", "ATL", "TOR",
    ],
    "NFL": [
        "KC", "SF", "PHI", "DAL", "BUF", "CIN", "LAR", "GB",
        "TB", "MIN", "MIA", "BAL", "JAX", "DET", "SEA", "NYG",
    ],
    "MLB": [
        "NYY", "LAD", "HOU", "ATL", "BOS", "PHI", "STL", "CLE",
        "SD", "SF", "CHC", "TOR", "NYM", "ARI", "MIL", "SEA",
    ],
}

PLAYERS = {
    "NBA": [
        "LeBron James", "Stephen Curry", "Giannis Antetokounmpo",
        "Nikola Jokic", "Kevin Durant", "Luka Doncic",
        "Joel Embiid", "Jayson Tatum", "Anthony Davis", "Devin Booker",
    ],
    "NFL": [
        "Patrick Mahomes", "Josh Allen", "Jalen Hurts", "Joe Burrow",
        "Lamar Jackson", "Justin Jefferson", "Tyreek Hill", "Travis Kelce",
    ],
    "MLB": [
        "Shohei Ohtani", "Mookie Betts", "Freddie Freeman",
        "Aaron Judge", "Juan Soto", "Trea Turner", "Ronald Acuna Jr.",
    ],
}


def _generate_bet(
    rng: np.random.Generator,
    bet_idx: int,
    game_id: str,
    day: date,
    sport: str,
    home_team: str,
    away_team: str,
    game_idx: int,
) -> tuple[Bet, float]:
    """Generate a single synthetic bet with model probability and true probability.

    Args:
        rng: NumPy random generator for reproducibility.
        bet_idx: Sequential index for bet ID generation.
        game_id: Game identifier for correlation grouping.
        day: Date of the bet.
        sport: Sport name (e.g., "NBA").
        home_team: Home team abbreviation.
        away_team: Away team abbreviation.
        game_idx: Game index within the day.

    Returns:
        Tuple of (Bet object, true_probability). The true_probability is
        the actual probability used for simulating outcomes (unknown to
        the bettor; represents ground truth).
    """
    market_types = ["spread", "total", "moneyline", "player_prop"]
    market_weights = [0.30, 0.25, 0.20, 0.25]
    market_type = rng.choice(market_types, p=market_weights)

    # Generate realistic odds by market type
    if market_type == "spread":
        # Standard -110 lines with slight variation
        decimal_odds = 1.909 + rng.uniform(-0.10, 0.15)
        team = rng.choice([home_team, away_team])
        direction = "+" if team == away_team else "-"
        spread_val = round(rng.choice([1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]) + rng.uniform(-0.5, 0.5), 1)
        description = f"{team} {direction}{spread_val}"
        player = None

    elif market_type == "total":
        decimal_odds = 1.909 + rng.uniform(-0.10, 0.15)
        team = None
        if sport == "NBA":
            total_val = round(rng.uniform(210, 240), 1)
        elif sport == "NFL":
            total_val = round(rng.uniform(37, 52), 1)
        else:  # MLB
            total_val = round(rng.uniform(7.5, 10.5), 1)
        direction = rng.choice(["Over", "Under"])
        description = f"{home_team} vs {away_team} {direction} {total_val}"
        player = None

    elif market_type == "moneyline":
        # Favorites: 1.3-1.8, underdogs: 2.0-4.0
        if rng.random() < 0.5:  # favorite
            decimal_odds = rng.uniform(1.30, 1.80)
            team = home_team
            description = f"{home_team} ML"
        else:  # underdog
            decimal_odds = rng.uniform(2.00, 4.00)
            team = away_team
            description = f"{away_team} ML"
        player = None

    else:  # player_prop
        decimal_odds = rng.uniform(1.70, 2.20)
        team = rng.choice([home_team, away_team])
        sport_players = PLAYERS.get(sport, PLAYERS["NBA"])
        player = rng.choice(sport_players)
        if sport == "NBA":
            stat = rng.choice(["Points", "Rebounds", "Assists"])
            val = round(rng.uniform(12, 35), 1)
        elif sport == "NFL":
            stat = rng.choice(["Passing Yards", "Rushing Yards", "Receiving Yards"])
            val = round(rng.uniform(50, 300), 1)
        else:
            stat = rng.choice(["Hits", "Strikeouts", "Total Bases"])
            val = round(rng.uniform(0.5, 2.5), 1)
        direction = rng.choice(["Over", "Under"])
        description = f"{player} {direction} {val} {stat}"

    # Clip odds to valid range
    decimal_odds = float(np.clip(decimal_odds, 1.05, 10.0))
    book_implied_prob = 1.0 / decimal_odds

    # Generate model probability: book implied + edge with noise
    # Edge ~ N(0.02, 0.03) clipped to [-0.05, 0.15]
    edge = float(np.clip(rng.normal(0.02, 0.03), -0.05, 0.15))
    model_prob = float(np.clip(book_implied_prob + edge, 0.02, 0.98))

    # True probability: slightly positive EV on average but different from model
    # true_prob = book_implied_prob + N(0.01, 0.02)
    true_edge = float(np.clip(rng.normal(0.01, 0.02), -0.08, 0.12))
    true_prob = float(np.clip(book_implied_prob + true_edge, 0.02, 0.98))

    bet_id = f"{day.strftime('%Y%m%d')}_{game_id}_{market_type}_{bet_idx}"

    bet = Bet(
        bet_id=bet_id,
        game_id=game_id,
        market_type=market_type,
        description=description,
        decimal_odds=decimal_odds,
        model_prob=model_prob,
        book_implied_prob=book_implied_prob,
        timestamp=datetime(day.year, day.month, day.day, 10, 0),
        sport=sport,
        team=team,
        player=player,
        correlation_group=game_id,
    )

    return bet, true_prob


def generate_synthetic_bet_stream(
    n_days: int = 100,
    bets_per_day: tuple[int, int] = (5, 15),
    seed: int = 42,
    start_date: Optional[date] = None,
) -> tuple[list[BetSlate], pd.DataFrame]:
    """Generate a realistic synthetic stream of bet slates for backtesting.

    Simulates n_days worth of betting opportunities, with realistic:
    - Odds distributions by market type.
    - Small positive average model edge (mimicking a decent predictive model).
    - True probabilities that differ from model probabilities (model error).
    - Within-game correlations via shared game IDs.
    - Multiple sports and teams.

    Args:
        n_days: Number of days to generate. Default: 100.
        bets_per_day: Tuple of (min_bets, max_bets) per day. Default: (5, 15).
        seed: Random seed for reproducibility. Default: 42.
        start_date: Starting date. Defaults to 2024-01-01.

    Returns:
        Tuple of:
        - List of BetSlate objects, one per day.
        - DataFrame with columns: date, bet_id, game_id, market_type,
          description, decimal_odds, model_prob, book_implied_prob,
          outcome (1=win, 0=loss), pnl_per_unit, true_prob.
          This DataFrame contains the "ground truth" for backtesting.

    Examples:
        >>> slates, outcomes = generate_synthetic_bet_stream(n_days=10)
        >>> len(slates)
        10
        >>> "outcome" in outcomes.columns
        True
    """
    rng = np.random.default_rng(seed)

    if start_date is None:
        start_date = date(2024, 1, 1)

    slates: list[BetSlate] = []
    all_records: list[dict] = []
    sports = list(SPORTS_TEAMS.keys())

    bet_counter = 0

    for day_idx in range(n_days):
        current_date = start_date + timedelta(days=day_idx)

        n_bets = int(rng.integers(bets_per_day[0], bets_per_day[1] + 1))
        n_games = max(n_bets // 3, 1)

        # Generate games for this day
        games = []
        for g_idx in range(n_games):
            sport = rng.choice(sports)
            teams = SPORTS_TEAMS[sport]
            home_team, away_team = rng.choice(teams, size=2, replace=False)
            game_id = f"{current_date.strftime('%Y%m%d')}_G{g_idx:02d}"
            games.append((game_id, sport, home_team, away_team))

        # Generate bets for this day
        day_bets: list[Bet] = []
        for bet_idx in range(n_bets):
            game_id, sport, home_team, away_team = games[bet_idx % n_games]
            bet, true_prob = _generate_bet(
                rng=rng,
                bet_idx=bet_counter,
                game_id=game_id,
                day=current_date,
                sport=sport,
                home_team=home_team,
                away_team=away_team,
                game_idx=bet_idx % n_games,
            )
            bet_counter += 1

            # Simulate outcome from true probability
            outcome = int(rng.binomial(1, true_prob))
            pnl_per_unit = (bet.decimal_odds - 1.0) if outcome == 1 else -1.0

            day_bets.append(bet)
            all_records.append({
                "date": current_date,
                "bet_id": bet.bet_id,
                "game_id": bet.game_id,
                "market_type": bet.market_type,
                "description": bet.description,
                "decimal_odds": bet.decimal_odds,
                "model_prob": bet.model_prob,
                "book_implied_prob": bet.book_implied_prob,
                "true_prob": true_prob,
                "outcome": outcome,
                "pnl_per_unit": pnl_per_unit,
                "sport": bet.sport,
                "team": bet.team if bet.team else "",
                "player": bet.player if bet.player else "",
                "edge": bet.edge,
                "expected_return": bet.expected_return,
                "is_positive_ev": bet.is_positive_ev,
            })

        slate = BetSlate(bets=day_bets, date=current_date)
        slates.append(slate)

    outcomes_df = pd.DataFrame(all_records)
    return slates, outcomes_df


def generate_sample_csv(filepath: str, n_days: int = 100, seed: int = 42) -> None:
    """Generate a synthetic bet stream and save it to a CSV file.

    This is the main entry point for generating the sample dataset that
    ships with the repository. Uses generate_synthetic_bet_stream internally.

    The CSV contains all information needed for backtesting: bet metadata,
    model probabilities, and actual outcomes.

    Args:
        filepath: Path where the CSV file will be saved. Parent directories
            will be created if they don't exist.
        n_days: Number of days to generate. Default: 100.
        seed: Random seed for reproducibility. Default: 42.

    Examples:
        >>> generate_sample_csv("data/examples/sample_bets.csv", n_days=100)
        Generated 847 bets across 100 days → data/examples/sample_bets.csv
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    _, outcomes_df = generate_synthetic_bet_stream(n_days=n_days, seed=seed)

    # Reorder and select columns for the CSV
    csv_columns = [
        "date", "bet_id", "game_id", "sport", "market_type", "description",
        "team", "player", "decimal_odds", "model_prob", "book_implied_prob",
        "edge", "expected_return", "is_positive_ev", "outcome", "pnl_per_unit",
    ]
    outcomes_df[csv_columns].to_csv(filepath, index=False)
    print(
        f"Generated {len(outcomes_df)} bets across {n_days} days → {filepath}"
    )


if __name__ == "__main__":
    # Generate sample CSV when run as a module
    repo_root = Path(__file__).parent.parent.parent
    output_path = repo_root / "data" / "examples" / "sample_bets.csv"
    generate_sample_csv(str(output_path), n_days=100, seed=42)
