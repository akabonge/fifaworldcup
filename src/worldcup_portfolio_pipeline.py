"""Portfolio-grade FIFA World Cup analysis pipeline.

The script cleans the Kaggle-style World Cup CSVs, creates exploratory
visualizations, builds first-pass supervised and unsupervised models, runs a
simple Elo-based future tournament simulation, and exports SQL-ready tables.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "reports" / "figures"
OUTPUTS_DIR = ROOT / "outputs"
PROCESSED_DIR = ROOT / "data" / "processed"

TEAM_FIXES = {
    "rn\">Bosnia and Herzegovina": "Bosnia and Herzegovina",
    "rn\">Republic of Ireland": "Republic of Ireland",
    "rn\">Serbia and Montenegro": "Serbia and Montenegro",
    "rn\">Trinidad and Tobago": "Trinidad and Tobago",
    "rn\">United Arab Emirates": "United Arab Emirates",
    "C�te d'Ivoire": "Cote d'Ivoire",
    "Germany FR": "Germany",
    "FR Germany": "Germany",
    "IR Iran": "Iran",
}

TEXT_FIXES = {
    "C�te d'Ivoire": "Cote d'Ivoire",
    "PEL�": "PELE",
    "M�LLER": "MULLER",
}

PLOT_PALETTE = {
    "Home win": "#1f77b4",
    "Draw": "#7f7f7f",
    "Away win": "#d62728",
}

CONFEDERATION_MAP = {
    "Algeria": "CAF",
    "Angola": "CAF",
    "Argentina": "CONMEBOL",
    "Australia": "AFC",
    "Austria": "UEFA",
    "Belgium": "UEFA",
    "Bolivia": "CONMEBOL",
    "Bosnia and Herzegovina": "UEFA",
    "Brazil": "CONMEBOL",
    "Bulgaria": "UEFA",
    "Cameroon": "CAF",
    "Canada": "CONCACAF",
    "Chile": "CONMEBOL",
    "China PR": "AFC",
    "Colombia": "CONMEBOL",
    "Costa Rica": "CONCACAF",
    "Cote d'Ivoire": "CAF",
    "Croatia": "UEFA",
    "Cuba": "CONCACAF",
    "Czech Republic": "UEFA",
    "Czechoslovakia": "UEFA",
    "Denmark": "UEFA",
    "Dutch East Indies": "AFC",
    "Ecuador": "CONMEBOL",
    "Egypt": "CAF",
    "El Salvador": "CONCACAF",
    "England": "UEFA",
    "France": "UEFA",
    "German DR": "UEFA",
    "Germany": "UEFA",
    "Ghana": "CAF",
    "Greece": "UEFA",
    "Haiti": "CONCACAF",
    "Honduras": "CONCACAF",
    "Hungary": "UEFA",
    "Iran": "AFC",
    "Iraq": "AFC",
    "Israel": "UEFA",
    "Italy": "UEFA",
    "Jamaica": "CONCACAF",
    "Japan": "AFC",
    "Korea DPR": "AFC",
    "Korea Republic": "AFC",
    "Kuwait": "AFC",
    "Mexico": "CONCACAF",
    "Morocco": "CAF",
    "Netherlands": "UEFA",
    "New Zealand": "OFC",
    "Nigeria": "CAF",
    "Northern Ireland": "UEFA",
    "Norway": "UEFA",
    "Paraguay": "CONMEBOL",
    "Peru": "CONMEBOL",
    "Poland": "UEFA",
    "Portugal": "UEFA",
    "Republic of Ireland": "UEFA",
    "Romania": "UEFA",
    "Russia": "UEFA",
    "Saudi Arabia": "AFC",
    "Scotland": "UEFA",
    "Senegal": "CAF",
    "Serbia": "UEFA",
    "Serbia and Montenegro": "UEFA",
    "Slovakia": "UEFA",
    "Slovenia": "UEFA",
    "South Africa": "CAF",
    "Soviet Union": "UEFA",
    "Spain": "UEFA",
    "Sweden": "UEFA",
    "Switzerland": "UEFA",
    "Togo": "CAF",
    "Trinidad and Tobago": "CONCACAF",
    "Tunisia": "CAF",
    "Turkey": "UEFA",
    "USA": "CONCACAF",
    "Ukraine": "UEFA",
    "United Arab Emirates": "AFC",
    "Uruguay": "CONMEBOL",
    "Wales": "UEFA",
    "Yugoslavia": "UEFA",
    "Zaire": "CAF",
}

CAF_TEAMS = {team for team, confed in CONFEDERATION_MAP.items() if confed == "CAF"}
INACTIVE_2026_TEAMS = {
    "Czechoslovakia",
    "Dutch East Indies",
    "German DR",
    "Serbia and Montenegro",
    "Soviet Union",
    "Yugoslavia",
    "Zaire",
}
WORLD_CUP_2026_HOSTS = {"Canada", "Mexico", "USA"}


def ensure_directories() -> None:
    for directory in [FIGURES_DIR, OUTPUTS_DIR, PROCESSED_DIR, ROOT / "sql", ROOT / "docs"]:
        directory.mkdir(parents=True, exist_ok=True)


def clean_team_name(value: Any) -> Any:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    text = text.replace("rn\">", "")
    text = re.sub(r"\s+", " ", text)
    return TEAM_FIXES.get(text, text)


def clean_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    for bad, good in TEXT_FIXES.items():
        text = text.replace(bad, good)
    text = text.replace("\ufffd", "")
    return re.sub(r"\s+", " ", text)


def parse_attendance(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().replace(",", "")
    if not text:
        return np.nan
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", text):
        text = text.replace(".", "")
    try:
        return float(text)
    except ValueError:
        return np.nan


def stage_family(stage: Any) -> str:
    text = clean_text(stage)
    if text.startswith("Group"):
        return "Group"
    if text in {"Round of 16", "Quarter-finals", "Semi-finals", "Final"}:
        return text
    if "Third place" in text:
        return "Third place"
    if "Play-off" in text:
        return "Play-off"
    if "Preliminary" in text:
        return "Preliminary"
    return text or "Unknown"


def split_host_countries(country: str) -> set[str]:
    country = clean_text(country)
    if country == "Korea/Japan":
        return {"Korea Republic", "Japan"}
    return {clean_team_name(part) for part in re.split(r"/|,", country) if part.strip()}


def resolve_match_winner(row: pd.Series) -> str:
    home = row["Home Team Name"]
    away = row["Away Team Name"]
    home_goals = row["Home Team Goals"]
    away_goals = row["Away Team Goals"]

    if home_goals > away_goals:
        return home
    if away_goals > home_goals:
        return away

    condition = clean_text(row.get("Win conditions", ""))
    if not condition:
        return "Draw"

    named_winner = re.match(r"(.+?) win ", condition, flags=re.IGNORECASE)
    if named_winner:
        return clean_team_name(named_winner.group(1))

    shootout = re.search(r"\((\d+)\s*-\s*(\d+)\)", condition)
    if shootout:
        home_pens, away_pens = map(int, shootout.groups())
        if home_pens > away_pens:
            return home
        if away_pens > home_pens:
            return away

    return "Draw"


def load_and_clean_data() -> dict[str, pd.DataFrame]:
    cups = pd.read_csv(ROOT / "WorldCups.csv")
    cups.columns = [clean_text(col) for col in cups.columns]
    cups["Year"] = cups["Year"].astype(int)
    for col in ["Country", "Winner", "Runners-Up", "Third", "Fourth"]:
        cups[col] = cups[col].map(clean_team_name)
    cups["Attendance"] = cups["Attendance"].map(parse_attendance)
    cups["GoalsPerMatch"] = cups["GoalsScored"] / cups["MatchesPlayed"]
    cups["YearParity"] = np.where(cups["Year"] % 2 == 0, "Even", "Odd")
    cups["Decade"] = (cups["Year"] // 10) * 10

    matches_raw = pd.read_csv(ROOT / "WorldCupMatches.csv")
    raw_match_rows = len(matches_raw)
    matches = matches_raw.dropna(subset=["Year", "MatchID"]).drop_duplicates().copy()
    matches.columns = [clean_text(col) for col in matches.columns]

    integer_cols = [
        "Year",
        "Home Team Goals",
        "Away Team Goals",
        "Half-time Home Goals",
        "Half-time Away Goals",
        "RoundID",
        "MatchID",
    ]
    for col in integer_cols:
        matches[col] = pd.to_numeric(matches[col], errors="coerce").astype("Int64")
    matches["Attendance"] = matches["Attendance"].map(parse_attendance)

    text_cols = [
        "Datetime",
        "Stage",
        "Stadium",
        "City",
        "Home Team Name",
        "Away Team Name",
        "Win conditions",
        "Referee",
        "Assistant 1",
        "Assistant 2",
        "Home Team Initials",
        "Away Team Initials",
    ]
    for col in text_cols:
        matches[col] = matches[col].map(clean_text)
    for col in ["Home Team Name", "Away Team Name"]:
        matches[col] = matches[col].map(clean_team_name)

    matches["DatetimeParsed"] = pd.to_datetime(
        matches["Datetime"].str.replace(" - ", " ", regex=False),
        errors="coerce",
        dayfirst=True,
    )
    matches["TotalGoals"] = matches["Home Team Goals"] + matches["Away Team Goals"]
    matches["GoalDifference"] = matches["Home Team Goals"] - matches["Away Team Goals"]
    matches["GoalResult"] = np.select(
        [
            matches["Home Team Goals"] > matches["Away Team Goals"],
            matches["Home Team Goals"] == matches["Away Team Goals"],
            matches["Home Team Goals"] < matches["Away Team Goals"],
        ],
        ["Home win", "Draw", "Away win"],
        default="Unknown",
    )
    matches["WinnerTeam"] = matches.apply(resolve_match_winner, axis=1)
    matches["WinnerSide"] = np.select(
        [
            matches["WinnerTeam"] == matches["Home Team Name"],
            matches["WinnerTeam"] == matches["Away Team Name"],
            matches["WinnerTeam"] == "Draw",
        ],
        ["Home win", "Away win", "Draw"],
        default="Unknown",
    )
    matches["StageFamily"] = matches["Stage"].map(stage_family)
    matches["Decade"] = (matches["Year"].astype(int) // 10) * 10
    matches["YearParity"] = np.where(matches["Year"].astype(int) % 2 == 0, "Even", "Odd")
    matches["CleanedFromRows"] = raw_match_rows

    players_raw = pd.read_csv(ROOT / "WorldCupPlayers.csv")
    raw_player_rows = len(players_raw)
    players = players_raw.drop_duplicates().copy()
    players.columns = [clean_text(col) for col in players.columns]
    for col in ["RoundID", "MatchID", "Shirt Number"]:
        players[col] = pd.to_numeric(players[col], errors="coerce").astype("Int64")
    for col in ["Team Initials", "Coach Name", "Line-up", "Player Name", "Position", "Event"]:
        players[col] = players[col].map(clean_text)
    players["CleanedFromRows"] = raw_player_rows

    return {"cups": cups, "matches": matches, "players": players}


def build_team_match_table(matches: pd.DataFrame, cups: pd.DataFrame) -> pd.DataFrame:
    host_map = {row.Year: split_host_countries(row.Country) for row in cups.itertuples()}
    rows: list[dict[str, Any]] = []

    for _, match in matches.iterrows():
        pairings = [
            (
                match["Home Team Name"],
                match["Away Team Name"],
                int(match["Home Team Goals"]),
                int(match["Away Team Goals"]),
                "Home",
            ),
            (
                match["Away Team Name"],
                match["Home Team Name"],
                int(match["Away Team Goals"]),
                int(match["Home Team Goals"]),
                "Away",
            ),
        ]
        for team, opponent, goals_for, goals_against, side in pairings:
            winner = match["WinnerTeam"]
            if winner == "Draw":
                result = "Draw"
            elif winner == team:
                result = "Win"
            else:
                result = "Loss"
            rows.append(
                {
                    "Year": int(match["Year"]),
                    "RoundID": int(match["RoundID"]),
                    "MatchID": int(match["MatchID"]),
                    "Stage": match["Stage"],
                    "StageFamily": match["StageFamily"],
                    "Team": team,
                    "Opponent": opponent,
                    "Side": side,
                    "GoalsFor": goals_for,
                    "GoalsAgainst": goals_against,
                    "GoalDifference": goals_for - goals_against,
                    "Result": result,
                    "Win": int(result == "Win"),
                    "Draw": int(result == "Draw"),
                    "Loss": int(result == "Loss"),
                    "Points": 3 if result == "Win" else 1 if result == "Draw" else 0,
                    "IsHost": team in host_map.get(int(match["Year"]), set()),
                }
            )
    return pd.DataFrame(rows)


def build_team_stats(team_matches: pd.DataFrame, cups: pd.DataFrame) -> pd.DataFrame:
    stats = (
        team_matches.groupby("Team", as_index=False)
        .agg(
            Matches=("MatchID", "count"),
            Wins=("Win", "sum"),
            Draws=("Draw", "sum"),
            Losses=("Loss", "sum"),
            GoalsFor=("GoalsFor", "sum"),
            GoalsAgainst=("GoalsAgainst", "sum"),
            GoalDifference=("GoalDifference", "sum"),
            Points=("Points", "sum"),
            Tournaments=("Year", "nunique"),
            HostMatches=("IsHost", "sum"),
        )
        .sort_values(["Wins", "GoalDifference"], ascending=False)
    )
    stats["WinRate"] = stats["Wins"] / stats["Matches"]
    stats["PointsPerMatch"] = stats["Points"] / stats["Matches"]
    stats["GoalsForPerMatch"] = stats["GoalsFor"] / stats["Matches"]
    stats["GoalsAgainstPerMatch"] = stats["GoalsAgainst"] / stats["Matches"]
    stats["GoalDifferencePerMatch"] = stats["GoalDifference"] / stats["Matches"]

    champion_counts = cups["Winner"].value_counts().rename("Titles")
    runner_counts = cups["Runners-Up"].value_counts().rename("RunnerUps")
    top_four_counts = (
        pd.concat([cups["Winner"], cups["Runners-Up"], cups["Third"], cups["Fourth"]])
        .value_counts()
        .rename("TopFourFinishes")
    )
    stats = stats.merge(champion_counts, left_on="Team", right_index=True, how="left")
    stats = stats.merge(runner_counts, left_on="Team", right_index=True, how="left")
    stats = stats.merge(top_four_counts, left_on="Team", right_index=True, how="left")
    for col in ["Titles", "RunnerUps", "TopFourFinishes"]:
        stats[col] = stats[col].fillna(0).astype(int)
    return stats


def count_event_tokens(event: str, prefixes: tuple[str, ...]) -> int:
    if not event:
        return 0
    total = 0
    for token in event.split():
        if any(token.startswith(prefix) for prefix in prefixes):
            total += 1
    return total


def build_player_events(players: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    enriched = players.merge(
        matches[
            [
                "RoundID",
                "MatchID",
                "Year",
                "Stage",
                "StageFamily",
                "Home Team Name",
                "Away Team Name",
                "Home Team Initials",
                "Away Team Initials",
                "WinnerTeam",
            ]
        ],
        on=["RoundID", "MatchID"],
        how="left",
    )
    enriched["PlayerTeam"] = np.select(
        [
            enriched["Team Initials"] == enriched["Home Team Initials"],
            enriched["Team Initials"] == enriched["Away Team Initials"],
        ],
        [enriched["Home Team Name"], enriched["Away Team Name"]],
        default="Unknown",
    )
    enriched["GoalEvents"] = enriched["Event"].map(lambda event: count_event_tokens(event, ("G", "P")))
    enriched["OwnGoalEvents"] = enriched["Event"].map(lambda event: count_event_tokens(event, ("W",)))
    enriched["YellowCardEvents"] = enriched["Event"].map(lambda event: count_event_tokens(event, ("Y",)))
    enriched["RedCardEvents"] = enriched["Event"].map(lambda event: count_event_tokens(event, ("R", "RSY")))
    enriched["SubInEvents"] = enriched["Event"].map(lambda event: count_event_tokens(event, ("I", "IH")))
    enriched["SubOutEvents"] = enriched["Event"].map(lambda event: count_event_tokens(event, ("O", "OH")))
    enriched["Appeared"] = (
        (enriched["Line-up"] == "S") | enriched["Event"].str.contains(r"\bI|\bIH", regex=True, na=False)
    ).astype(int)
    enriched["PlayerMatchWin"] = (
        enriched["Appeared"].eq(1) & enriched["PlayerTeam"].eq(enriched["WinnerTeam"])
    ).astype(int)
    return enriched


def safe_rate(numerator: float, denominator: float, default: float = 0.0) -> float:
    return default if denominator == 0 else numerator / denominator


def build_temporal_features(matches: pd.DataFrame, cups: pd.DataFrame) -> pd.DataFrame:
    host_map = {row.Year: split_host_countries(row.Country) for row in cups.itertuples()}
    history: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "matches": 0.0,
            "wins": 0.0,
            "draws": 0.0,
            "losses": 0.0,
            "goals_for": 0.0,
            "goals_against": 0.0,
            "points": 0.0,
            "elo": 1500.0,
        }
    )
    ordered = matches.sort_values(["Year", "DatetimeParsed", "RoundID", "MatchID"]).copy()
    feature_rows: list[dict[str, Any]] = []

    for _, row in ordered.iterrows():
        home = row["Home Team Name"]
        away = row["Away Team Name"]
        h = history[home]
        a = history[away]
        home_matches = h["matches"]
        away_matches = a["matches"]

        feature_rows.append(
            {
                "Year": int(row["Year"]),
                "MatchID": int(row["MatchID"]),
                "StageFamily": row["StageFamily"],
                "HomeTeam": home,
                "AwayTeam": away,
                "HomeEloBefore": h["elo"],
                "AwayEloBefore": a["elo"],
                "EloDiff": h["elo"] - a["elo"],
                "HomeMatchesBefore": home_matches,
                "AwayMatchesBefore": away_matches,
                "ExperienceDiff": home_matches - away_matches,
                "HomeWinRateBefore": safe_rate(h["wins"], home_matches),
                "AwayWinRateBefore": safe_rate(a["wins"], away_matches),
                "WinRateDiff": safe_rate(h["wins"], home_matches) - safe_rate(a["wins"], away_matches),
                "HomeGoalsForPG": safe_rate(h["goals_for"], home_matches),
                "AwayGoalsForPG": safe_rate(a["goals_for"], away_matches),
                "HomeGoalsAgainstPG": safe_rate(h["goals_against"], home_matches),
                "AwayGoalsAgainstPG": safe_rate(a["goals_against"], away_matches),
                "GoalDiffPGDiff": safe_rate(h["goals_for"] - h["goals_against"], home_matches)
                - safe_rate(a["goals_for"] - a["goals_against"], away_matches),
                "HomeIsHost": int(home in host_map.get(int(row["Year"]), set())),
                "AwayIsHost": int(away in host_map.get(int(row["Year"]), set())),
                "GoalResult": row["GoalResult"],
                "WinnerSide": row["WinnerSide"],
                "HomeGoals": int(row["Home Team Goals"]),
                "AwayGoals": int(row["Away Team Goals"]),
            }
        )

        if row["WinnerTeam"] == home:
            home_score, away_score = 1.0, 0.0
        elif row["WinnerTeam"] == away:
            home_score, away_score = 0.0, 1.0
        else:
            home_score, away_score = 0.5, 0.5
        expected_home = 1 / (1 + 10 ** ((a["elo"] - h["elo"]) / 400))
        margin = abs(int(row["Home Team Goals"]) - int(row["Away Team Goals"]))
        margin_multiplier = math.log(margin + 1) + 1 if margin else 1
        k_factor = 32 * margin_multiplier
        h["elo"] += k_factor * (home_score - expected_home)
        a["elo"] += k_factor * (away_score - (1 - expected_home))

        for team_state, goals_for, goals_against, score in [
            (h, int(row["Home Team Goals"]), int(row["Away Team Goals"]), home_score),
            (a, int(row["Away Team Goals"]), int(row["Home Team Goals"]), away_score),
        ]:
            team_state["matches"] += 1
            team_state["goals_for"] += goals_for
            team_state["goals_against"] += goals_against
            if score == 1:
                team_state["wins"] += 1
                team_state["points"] += 3
            elif score == 0.5:
                team_state["draws"] += 1
                team_state["points"] += 1
            else:
                team_state["losses"] += 1

    features = pd.DataFrame(feature_rows)
    final_elo = pd.DataFrame(
        [{"Team": team, "FinalElo": values["elo"]} for team, values in history.items()]
    )
    features = features.merge(
        final_elo.rename(columns={"Team": "HomeTeam", "FinalElo": "HomeFinalElo"}),
        on="HomeTeam",
        how="left",
    )
    features = features.merge(
        final_elo.rename(columns={"Team": "AwayTeam", "FinalElo": "AwayFinalElo"}),
        on="AwayTeam",
        how="left",
    )
    return features


def save_figure(fig: plt.Figure, filename: str) -> Path:
    path = FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def create_eda_visuals(
    cups: pd.DataFrame,
    matches: pd.DataFrame,
    team_stats: pd.DataFrame,
    player_events: pd.DataFrame,
) -> list[Path]:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update({"axes.titleweight": "bold", "axes.labelsize": 11, "axes.titlesize": 14})
    paths: list[Path] = []

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.lineplot(data=cups, x="Year", y="GoalsScored", marker="o", linewidth=2.5, ax=ax)
    ax.set_title("Goals Scored by Tournament")
    ax.set_xlabel("World Cup year")
    ax.set_ylabel("Total goals")
    paths.append(save_figure(fig, "01_goals_scored_by_tournament.png"))

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.regplot(data=cups, x="Year", y="GoalsPerMatch", marker="o", color="#2ca02c", ax=ax)
    ax.set_title("Average Goals per Match Over Time")
    ax.set_xlabel("World Cup year")
    ax.set_ylabel("Goals per match")
    paths.append(save_figure(fig, "02_average_goals_per_match_trend.png"))

    top_winners = cups["Winner"].value_counts().head(10).reset_index()
    top_winners.columns = ["Team", "Titles"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(data=top_winners, x="Titles", y="Team", color="#ff7f0e", ax=ax)
    ax.set_title("Most Men's World Cup Titles")
    ax.set_xlabel("Titles")
    ax.set_ylabel("")
    paths.append(save_figure(fig, "03_most_world_cup_titles.png"))

    attendance_plot = cups.assign(AttendanceMillions=cups["Attendance"] / 1_000_000)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.lineplot(data=attendance_plot, x="Year", y="AttendanceMillions", marker="o", linewidth=2.5, ax=ax)
    ax.set_title("Tournament Attendance Growth")
    ax.set_xlabel("World Cup year")
    ax.set_ylabel("Attendance, millions")
    paths.append(save_figure(fig, "04_tournament_attendance_growth.png"))

    fig, ax = plt.subplots(figsize=(7.5, 7))
    scatter_df = matches.copy()
    scatter_df["HomeJitter"] = scatter_df["Home Team Goals"] + np.random.default_rng(7).normal(0, 0.04, len(scatter_df))
    scatter_df["AwayJitter"] = scatter_df["Away Team Goals"] + np.random.default_rng(8).normal(0, 0.04, len(scatter_df))
    sns.scatterplot(
        data=scatter_df,
        x="HomeJitter",
        y="AwayJitter",
        hue="GoalResult",
        palette=PLOT_PALETTE,
        alpha=0.68,
        s=52,
        ax=ax,
    )
    max_goals = int(max(matches["Home Team Goals"].max(), matches["Away Team Goals"].max()))
    ax.plot([0, max_goals], [0, max_goals], color="black", linewidth=1, linestyle="--", alpha=0.55)
    ax.set_title("Home-Team Goals vs Away-Team Goals")
    ax.set_xlabel("Home team goals")
    ax.set_ylabel("Away team goals")
    paths.append(save_figure(fig, "05_home_vs_away_goal_scatter.png"))

    eligible = team_stats[team_stats["Matches"] >= 20].nlargest(15, "WinRate").copy()
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=eligible, x="WinRate", y="Team", color="#17becf", ax=ax)
    ax.set_title("Highest Win Rate Among Teams with 20+ Matches")
    ax.set_xlabel("Win rate")
    ax.set_ylabel("")
    ax.set_xlim(0, max(0.8, eligible["WinRate"].max() + 0.05))
    paths.append(save_figure(fig, "06_best_team_win_rates_min_20_matches.png"))

    parity = cups.groupby(["YearParity", "Winner"], as_index=False).size()
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.countplot(data=cups, x="YearParity", color="#9467bd", ax=ax)
    ax.set_title("Champion Years by Even/Odd Year")
    ax.set_xlabel("Year parity")
    ax.set_ylabel("Tournaments won")
    ax.bar_label(ax.containers[0])
    ax.text(
        0.5,
        0.84,
        "All tournaments in this dataset occur in even years.",
        transform=ax.transAxes,
        ha="center",
        fontsize=10,
    )
    paths.append(save_figure(fig, "07_even_odd_year_champion_check.png"))
    parity.to_csv(OUTPUTS_DIR / "champions_by_year_parity.csv", index=False)

    top_scorers = (
        player_events.groupby("Player Name", as_index=False)
        .agg(GoalEvents=("GoalEvents", "sum"), Matches=("MatchID", "nunique"))
        .query("GoalEvents > 0")
        .sort_values(["GoalEvents", "Matches"], ascending=[False, True])
        .head(15)
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=top_scorers, x="GoalEvents", y="Player Name", color="#bcbd22", ax=ax)
    ax.set_title("Top Player Goal Events in the Player File")
    ax.set_xlabel("Goal and penalty-goal events")
    ax.set_ylabel("")
    paths.append(save_figure(fig, "08_top_player_goal_events.png"))

    return paths


def run_unsupervised_learning(team_stats: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any], Path]:
    features = team_stats[team_stats["Matches"] >= 10].copy()
    numeric_cols = [
        "Matches",
        "Wins",
        "Draws",
        "Losses",
        "GoalsFor",
        "GoalsAgainst",
        "GoalDifference",
        "WinRate",
        "PointsPerMatch",
        "GoalsForPerMatch",
        "GoalsAgainstPerMatch",
        "GoalDifferencePerMatch",
        "Tournaments",
        "Titles",
        "TopFourFinishes",
    ]
    matrix = features[numeric_cols].fillna(0)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    cluster_count = 4
    kmeans = KMeans(n_clusters=cluster_count, random_state=42, n_init=50)
    features["Cluster"] = kmeans.fit_predict(scaled)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(scaled)
    features["PCA1"] = coords[:, 0]
    features["PCA2"] = coords[:, 1]
    silhouette = silhouette_score(scaled, features["Cluster"]) if len(features) > cluster_count else np.nan

    cluster_summary = (
        features.groupby("Cluster", as_index=False)
        .agg(
            Teams=("Team", "count"),
            AvgWinRate=("WinRate", "mean"),
            AvgGoalDiffPG=("GoalDifferencePerMatch", "mean"),
            AvgTitles=("Titles", "mean"),
            AvgMatches=("Matches", "mean"),
        )
        .sort_values("AvgWinRate", ascending=False)
    )
    features.to_csv(OUTPUTS_DIR / "team_clusters.csv", index=False)
    cluster_summary.to_csv(OUTPUTS_DIR / "team_cluster_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=features, x="PCA1", y="PCA2", hue="Cluster", palette="tab10", s=90, ax=ax)
    for _, row in features.nlargest(12, "Matches").iterrows():
        ax.text(row["PCA1"] + 0.04, row["PCA2"] + 0.04, row["Team"], fontsize=8)
    ax.set_title("Team Archetypes from K-Means Clustering")
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    figure_path = save_figure(fig, "09_team_clusters_kmeans_pca.png")

    metrics = {
        "cluster_count": cluster_count,
        "silhouette_score": float(silhouette) if not np.isnan(silhouette) else None,
        "pca_explained_variance_ratio": [float(x) for x in pca.explained_variance_ratio_],
    }
    return features, metrics, figure_path


def run_supervised_learning(feature_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], Path]:
    modeling = feature_frame[feature_frame["GoalResult"].isin(["Home win", "Draw", "Away win"])].copy()
    train = modeling[modeling["Year"] < 2010].copy()
    test = modeling[modeling["Year"] >= 2010].copy()

    numeric_features = [
        "HomeEloBefore",
        "AwayEloBefore",
        "EloDiff",
        "HomeMatchesBefore",
        "AwayMatchesBefore",
        "ExperienceDiff",
        "HomeWinRateBefore",
        "AwayWinRateBefore",
        "WinRateDiff",
        "HomeGoalsForPG",
        "AwayGoalsForPG",
        "HomeGoalsAgainstPG",
        "AwayGoalsAgainstPG",
        "GoalDiffPGDiff",
        "HomeIsHost",
        "AwayIsHost",
    ]
    categorical_features = ["StageFamily"]
    X_train = train[numeric_features + categorical_features]
    y_train = train["GoalResult"]
    X_test = test[numeric_features + categorical_features]
    y_test = test["GoalResult"]

    preprocess = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            ),
        ]
    )
    models = {
        "logistic_regression": Pipeline(
            [
                ("preprocess", preprocess),
                (
                    "model",
                    LogisticRegression(
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("preprocess", preprocess),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=500,
                        min_samples_leaf=4,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    majority_class = y_train.value_counts().idxmax()
    baseline_pred = np.repeat(majority_class, len(y_test))
    model_metrics: list[dict[str, Any]] = [
        {
            "model": "majority_baseline",
            "train_years": f"{int(train['Year'].min())}-{int(train['Year'].max())}",
            "test_years": f"{int(test['Year'].min())}-{int(test['Year'].max())}",
            "accuracy": float(accuracy_score(y_test, baseline_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, baseline_pred)),
        }
    ]
    predictions = test[
        ["Year", "MatchID", "StageFamily", "HomeTeam", "AwayTeam", "HomeGoals", "AwayGoals", "GoalResult"]
    ].copy()

    best_name = "majority_baseline"
    best_score = model_metrics[0]["accuracy"]
    best_pred = baseline_pred
    best_report: dict[str, Any] | None = None

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        score = accuracy_score(y_test, pred)
        balanced = balanced_accuracy_score(y_test, pred)
        model_metrics.append(
            {
                "model": name,
                "train_years": f"{int(train['Year'].min())}-{int(train['Year'].max())}",
                "test_years": f"{int(test['Year'].min())}-{int(test['Year'].max())}",
                "accuracy": float(score),
                "balanced_accuracy": float(balanced),
            }
        )
        predictions[f"Predicted_{name}"] = pred
        if score > best_score:
            best_name = name
            best_score = score
            best_pred = pred
            best_report = classification_report(y_test, pred, output_dict=True, zero_division=0)

    metrics_df = pd.DataFrame(model_metrics).sort_values("accuracy", ascending=False)
    predictions["BestModelPrediction"] = best_pred
    predictions.to_csv(OUTPUTS_DIR / "match_result_predictions_2010_2014.csv", index=False)
    metrics_df.to_csv(OUTPUTS_DIR / "model_metrics.csv", index=False)

    labels = ["Home win", "Draw", "Away win"]
    cm = confusion_matrix(y_test, best_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(f"Match Result Prediction Confusion Matrix: {best_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    figure_path = save_figure(fig, "10_match_prediction_confusion_matrix.png")

    metrics = {
        "best_model": best_name,
        "best_accuracy": float(best_score),
        "majority_baseline_accuracy": float(model_metrics[0]["accuracy"]),
        "classification_report": best_report,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
    }
    return metrics_df, predictions, metrics, figure_path


def elo_probability(team_a_elo: float, team_b_elo: float) -> float:
    return 1 / (1 + 10 ** ((team_b_elo - team_a_elo) / 400))


def simulate_future_tournament(
    feature_frame: pd.DataFrame,
    team_stats: pd.DataFrame,
    n_simulations: int = 5000,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, Path]:
    rng = np.random.default_rng(random_seed)
    final_elo = (
        pd.concat(
            [
                feature_frame[["HomeTeam", "HomeFinalElo"]].rename(
                    columns={"HomeTeam": "Team", "HomeFinalElo": "FinalElo"}
                ),
                feature_frame[["AwayTeam", "AwayFinalElo"]].rename(
                    columns={"AwayTeam": "Team", "AwayFinalElo": "FinalElo"}
                ),
            ],
            ignore_index=True,
        )
        .dropna()
        .drop_duplicates("Team", keep="last")
    )
    participants = (
        team_stats.merge(final_elo, on="Team", how="left")
        .query("Matches >= 5")
        .fillna({"FinalElo": 1500})
        .nlargest(32, "FinalElo")
        .copy()
    )
    participants["SimulationElo"] = 1500 + 0.86 * (participants["FinalElo"] - 1500)
    elo_lookup = dict(zip(participants["Team"], participants["SimulationElo"]))
    champion_counts = defaultdict(int)
    draw_probability = 0.24

    teams = participants["Team"].to_numpy()
    for _ in range(n_simulations):
        shuffled = rng.permutation(teams)
        group_winners: list[str] = []
        group_runners_up: list[str] = []
        for group in shuffled.reshape(8, 4):
            standings = {team: {"points": 0.0, "rating": elo_lookup[team] + rng.normal(0, 12)} for team in group}
            for i in range(4):
                for j in range(i + 1, 4):
                    a, b = group[i], group[j]
                    p_a = elo_probability(elo_lookup[a], elo_lookup[b])
                    p_draw = draw_probability
                    outcome = rng.choice(["A", "D", "B"], p=[(1 - p_draw) * p_a, p_draw, (1 - p_draw) * (1 - p_a)])
                    if outcome == "A":
                        standings[a]["points"] += 3
                    elif outcome == "B":
                        standings[b]["points"] += 3
                    else:
                        standings[a]["points"] += 1
                        standings[b]["points"] += 1
            ordered = sorted(
                standings,
                key=lambda team: (standings[team]["points"], standings[team]["rating"]),
                reverse=True,
            )
            group_winners.append(ordered[0])
            group_runners_up.append(ordered[1])

        bracket = [team for pair in zip(group_winners, group_runners_up[::-1]) for team in pair]
        while len(bracket) > 1:
            next_round = []
            for i in range(0, len(bracket), 2):
                a, b = bracket[i], bracket[i + 1]
                p_a = elo_probability(elo_lookup[a], elo_lookup[b])
                next_round.append(a if rng.random() < p_a else b)
            bracket = next_round
        champion_counts[bracket[0]] += 1

    probs = (
        pd.DataFrame(
            [{"Team": team, "ChampionProbability": count / n_simulations} for team, count in champion_counts.items()]
        )
        .sort_values("ChampionProbability", ascending=False)
        .merge(participants[["Team", "FinalElo", "SimulationElo", "Matches", "Titles"]], on="Team", how="left")
    )
    probs.to_csv(OUTPUTS_DIR / "simulated_future_champion_probabilities.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_df = probs.head(15).copy()
    sns.barplot(data=plot_df, x="ChampionProbability", y="Team", color="#8c564b", ax=ax)
    ax.set_title("Elo-Based Neutral Tournament Simulation")
    ax.set_xlabel("Estimated champion probability")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    figure_path = save_figure(fig, "11_simulated_future_champion_probabilities.png")
    return probs, figure_path


def run_statistical_tests(cups: pd.DataFrame, team_matches: pd.DataFrame) -> dict[str, Any]:
    goal_trend = LinearRegression()
    x = cups[["Year"]].to_numpy()
    y = cups["GoalsPerMatch"].to_numpy()
    goal_trend.fit(x, y)

    contingency = pd.crosstab(team_matches["IsHost"], team_matches["Win"])
    if contingency.shape == (2, 2):
        chi2, p_value, dof, expected = chi2_contingency(contingency)
        host_test = {
            "chi_square": float(chi2),
            "p_value": float(p_value),
            "degrees_of_freedom": int(dof),
            "observed": contingency.to_dict(),
            "expected": expected.tolist(),
        }
    else:
        host_test = {"note": "Not enough host/non-host categories for chi-square test."}

    return {
        "goals_per_match_linear_slope_per_decade": float(goal_trend.coef_[0] * 10),
        "goals_per_match_linear_r2": float(goal_trend.score(x, y)),
        "host_win_rate_test": host_test,
    }


def assign_era(year: int) -> str:
    if year <= 1954:
        return "1930-1954 Early formation"
    if year <= 1978:
        return "1958-1978 Classic era"
    if year <= 1994:
        return "1982-1994 Expansion era"
    return "1998-2014 Modern 32-team era"


def minmax(series: pd.Series, invert: bool = False) -> pd.Series:
    values = series.astype(float)
    span = values.max() - values.min()
    if span == 0:
        scaled = pd.Series(np.ones(len(values)), index=values.index)
    else:
        scaled = (values - values.min()) / span
    return 1 - scaled if invert else scaled


def build_elo_expectation_rows(feature_frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in feature_frame.itertuples(index=False):
        home_expected = elo_probability(row.HomeEloBefore, row.AwayEloBefore)
        if row.WinnerSide == "Home win":
            home_actual, away_actual = 1.0, 0.0
        elif row.WinnerSide == "Away win":
            home_actual, away_actual = 0.0, 1.0
        else:
            home_actual, away_actual = 0.5, 0.5
        rows.extend(
            [
                {
                    "Year": row.Year,
                    "MatchID": row.MatchID,
                    "StageFamily": row.StageFamily,
                    "Team": row.HomeTeam,
                    "Opponent": row.AwayTeam,
                    "Side": "Home",
                    "TeamEloBefore": row.HomeEloBefore,
                    "OpponentEloBefore": row.AwayEloBefore,
                    "ExpectedScore": home_expected,
                    "ActualScore": home_actual,
                    "PerformanceVsExpectation": home_actual - home_expected,
                },
                {
                    "Year": row.Year,
                    "MatchID": row.MatchID,
                    "StageFamily": row.StageFamily,
                    "Team": row.AwayTeam,
                    "Opponent": row.HomeTeam,
                    "Side": "Away",
                    "TeamEloBefore": row.AwayEloBefore,
                    "OpponentEloBefore": row.HomeEloBefore,
                    "ExpectedScore": 1 - home_expected,
                    "ActualScore": away_actual,
                    "PerformanceVsExpectation": away_actual - (1 - home_expected),
                },
            ]
        )
    return pd.DataFrame(rows)


def analyze_overperformers(feature_frame: pd.DataFrame) -> tuple[pd.DataFrame, Path]:
    expected = build_elo_expectation_rows(feature_frame)
    team_overperformance = (
        expected.groupby("Team", as_index=False)
        .agg(
            Matches=("MatchID", "count"),
            ActualScore=("ActualScore", "sum"),
            ExpectedScore=("ExpectedScore", "sum"),
            PerformanceVsExpectation=("PerformanceVsExpectation", "sum"),
        )
        .query("Matches >= 10")
        .sort_values("PerformanceVsExpectation", ascending=False)
    )
    team_overperformance["PerformancePerMatch"] = (
        team_overperformance["PerformanceVsExpectation"] / team_overperformance["Matches"]
    )
    team_overperformance.to_csv(OUTPUTS_DIR / "overperformance_vs_elo_expectation.csv", index=False)

    plot_df = team_overperformance.nlargest(15, "PerformanceVsExpectation").copy()
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=plot_df, x="PerformanceVsExpectation", y="Team", color="#2ca02c", ax=ax)
    ax.set_title("Countries That Outperformed Pre-Match Elo Expectations")
    ax.set_xlabel("Actual score minus expected score")
    ax.set_ylabel("")
    return team_overperformance, save_figure(fig, "12_overperformance_vs_elo_expectation.png")


def analyze_host_advantage(
    team_matches: pd.DataFrame,
    stats_tests: dict[str, Any],
) -> tuple[pd.DataFrame, Path, dict[str, Any]]:
    host_summary = (
        team_matches.groupby("IsHost", as_index=False)
        .agg(
            TeamMatchRows=("MatchID", "count"),
            WinRate=("Win", "mean"),
            DrawRate=("Draw", "mean"),
            LossRate=("Loss", "mean"),
            PointsPerMatch=("Points", "mean"),
            GoalsForPerMatch=("GoalsFor", "mean"),
            GoalsAgainstPerMatch=("GoalsAgainst", "mean"),
            GoalDifferencePerMatch=("GoalDifference", "mean"),
        )
        .sort_values("IsHost", ascending=False)
    )
    host_summary["HostStatus"] = np.where(host_summary["IsHost"], "Host team", "Non-host team")
    host_summary.to_csv(OUTPUTS_DIR / "host_advantage_summary.csv", index=False)

    host_test = stats_tests.get("host_win_rate_test", {})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    sns.barplot(data=host_summary, x="HostStatus", y="WinRate", color="#1f77b4", ax=axes[0])
    axes[0].set_title("Host Advantage: Win Rate")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Win rate")
    axes[0].set_ylim(0, max(0.75, host_summary["WinRate"].max() + 0.08))
    axes[0].bar_label(axes[0].containers[0], fmt="%.2f")

    sns.barplot(data=host_summary, x="HostStatus", y="PointsPerMatch", color="#ff7f0e", ax=axes[1])
    axes[1].set_title("Host Advantage: Points Per Match")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Points per match")
    axes[1].set_ylim(0, max(2.5, host_summary["PointsPerMatch"].max() + 0.25))
    axes[1].bar_label(axes[1].containers[0], fmt="%.2f")

    test_summary = {
        "chi_square_p_value": host_test.get("p_value"),
        "host_win_rate": float(host_summary.loc[host_summary["IsHost"], "WinRate"].iloc[0])
        if host_summary["IsHost"].any()
        else None,
        "non_host_win_rate": float(host_summary.loc[~host_summary["IsHost"], "WinRate"].iloc[0])
        if (~host_summary["IsHost"]).any()
        else None,
    }
    return host_summary, save_figure(fig, "13_host_advantage_summary.png"), test_summary


def analyze_team_archetypes(team_stats: pd.DataFrame) -> tuple[pd.DataFrame, Path]:
    archetypes = team_stats.copy()
    archetypes["DominanceIndex"] = 100 * (
        0.30 * minmax(archetypes["Titles"])
        + 0.20 * minmax(archetypes["TopFourFinishes"])
        + 0.20 * minmax(archetypes["WinRate"])
        + 0.15 * minmax(archetypes["PointsPerMatch"])
        + 0.15 * minmax(archetypes["GoalDifferencePerMatch"])
    )

    conditions = [
        archetypes["Titles"] >= 3,
        (archetypes["TopFourFinishes"] >= 4) | ((archetypes["Matches"] >= 40) & (archetypes["WinRate"] >= 0.50)),
        (archetypes["Matches"] >= 20) & (archetypes["WinRate"] >= 0.35),
        archetypes["Matches"] < 10,
    ]
    choices = ["Dynasty", "Perennial contender", "Competitive regular", "Occasional qualifier"]
    archetypes["PortfolioArchetype"] = np.select(conditions, choices, default="Tournament participant")
    archetypes = archetypes.sort_values("DominanceIndex", ascending=False)
    archetypes.to_csv(OUTPUTS_DIR / "team_archetypes_dominance_index.csv", index=False)

    plot_df = archetypes.head(20).copy()
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=plot_df, x="DominanceIndex", y="Team", hue="PortfolioArchetype", dodge=False, ax=ax)
    ax.set_title("Dynasties, Contenders, and Regulars")
    ax.set_xlabel("Dominance index")
    ax.set_ylabel("")
    ax.legend(title="")
    return archetypes, save_figure(fig, "14_team_archetypes_dominance_index.png")


def analyze_era_competitiveness(cups: pd.DataFrame, matches: pd.DataFrame) -> tuple[pd.DataFrame, Path]:
    cups_era = cups.copy()
    matches_era = matches.copy()
    cups_era["Era"] = cups_era["Year"].map(assign_era)
    matches_era["Era"] = matches_era["Year"].astype(int).map(assign_era)
    matches_era["AbsGoalDifference"] = matches_era["GoalDifference"].abs()
    matches_era["OneGoalOrDraw"] = (matches_era["AbsGoalDifference"] <= 1).astype(int)
    matches_era["IsDraw"] = (matches_era["GoalResult"] == "Draw").astype(int)

    match_summary = (
        matches_era.groupby("Era", as_index=False)
        .agg(
            Matches=("MatchID", "count"),
            AvgGoals=("TotalGoals", "mean"),
            AvgAbsGoalDifference=("AbsGoalDifference", "mean"),
            CloseGameRate=("OneGoalOrDraw", "mean"),
            DrawRate=("IsDraw", "mean"),
        )
    )
    diversity_rows = []
    for era, group in cups_era.groupby("Era"):
        top_four = pd.concat([group["Winner"], group["Runners-Up"], group["Third"], group["Fourth"]])
        diversity_rows.append(
            {
                "Era": era,
                "Tournaments": len(group),
                "UniqueWinners": group["Winner"].nunique(),
                "WinnerDiversity": group["Winner"].nunique() / len(group),
                "UniqueTopFourTeams": top_four.nunique(),
                "TopFourDiversity": top_four.nunique() / (len(group) * 4),
            }
        )
    era_comp = match_summary.merge(pd.DataFrame(diversity_rows), on="Era", how="left")
    era_comp["CompetitivenessScore"] = (
        minmax(era_comp["CloseGameRate"])
        + minmax(era_comp["DrawRate"])
        + minmax(era_comp["WinnerDiversity"])
        + minmax(era_comp["TopFourDiversity"])
        + minmax(era_comp["AvgAbsGoalDifference"], invert=True)
    )
    era_comp = era_comp.sort_values("CompetitivenessScore", ascending=False)
    era_comp.to_csv(OUTPUTS_DIR / "era_competitiveness.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=era_comp, x="CompetitivenessScore", y="Era", color="#9467bd", ax=ax)
    ax.set_title("Most Competitive World Cup Eras")
    ax.set_xlabel("Composite competitiveness score")
    ax.set_ylabel("")
    return era_comp, save_figure(fig, "15_era_competitiveness_score.png")


def analyze_player_efficiency(player_events: pd.DataFrame) -> tuple[pd.DataFrame, Path]:
    events = player_events.copy()
    events["Appeared"] = (
        (events["Line-up"] == "S") | events["Event"].str.contains(r"\bI|\bIH", regex=True, na=False)
    ).astype(int)
    efficiency = (
        events.groupby("Player Name", as_index=False)
        .agg(
            GoalEvents=("GoalEvents", "sum"),
            Appearances=("Appeared", "sum"),
            ListedMatches=("MatchID", "nunique"),
            Tournaments=("Year", "nunique"),
        )
        .query("Appearances >= 5 and GoalEvents >= 3")
    )
    efficiency["GoalsPerAppearance"] = efficiency["GoalEvents"] / efficiency["Appearances"]
    efficiency = efficiency.sort_values(["GoalsPerAppearance", "GoalEvents"], ascending=False)
    efficiency.to_csv(OUTPUTS_DIR / "player_goal_efficiency.csv", index=False)

    plot_df = efficiency.head(15).copy()
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=plot_df, x="GoalsPerAppearance", y="Player Name", color="#bcbd22", ax=ax)
    ax.set_title("Most Efficient World Cup Scorers")
    ax.set_xlabel("Goal events per appearance")
    ax.set_ylabel("")
    return efficiency, save_figure(fig, "16_player_goal_efficiency.png")


def analyze_defense_first_winners(team_stats: pd.DataFrame) -> tuple[pd.DataFrame, Path]:
    teams = team_stats[team_stats["Matches"] >= 20].copy()
    teams["PointsPerGoalFor"] = teams["Points"] / teams["GoalsFor"].replace(0, np.nan)
    scoring_model = LinearRegression()
    scoring_model.fit(teams[["GoalsForPerMatch"]], teams["PointsPerMatch"])
    teams["ExpectedPointsPerMatchFromScoring"] = scoring_model.predict(teams[["GoalsForPerMatch"]])
    teams["PointsResidualVsScoring"] = teams["PointsPerMatch"] - teams["ExpectedPointsPerMatchFromScoring"]
    teams["DefenseFirstScore"] = (
        minmax(teams["PointsResidualVsScoring"])
        + 0.5 * minmax(teams["GoalsAgainstPerMatch"], invert=True)
        + 0.25 * minmax(teams["GoalDifferencePerMatch"])
    )
    teams = teams.sort_values("PointsResidualVsScoring", ascending=False)
    teams.to_csv(OUTPUTS_DIR / "defense_first_winners.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.regplot(
        data=teams,
        x="GoalsForPerMatch",
        y="PointsPerMatch",
        scatter=False,
        color="black",
        line_kws={"linewidth": 1.5, "linestyle": "--", "alpha": 0.6},
        ax=ax,
    )
    scatter = sns.scatterplot(
        data=teams,
        x="GoalsForPerMatch",
        y="PointsPerMatch",
        size="Matches",
        hue="PointsResidualVsScoring",
        palette="viridis",
        sizes=(50, 220),
        ax=ax,
    )
    for _, row in teams.head(8).iterrows():
        ax.text(row["GoalsForPerMatch"] + 0.02, row["PointsPerMatch"] + 0.02, row["Team"], fontsize=8)
    ax.set_title("Teams Getting More Points Than Scoring Volume Predicts")
    ax.set_xlabel("Goals for per match")
    ax.set_ylabel("Points per match")
    scatter.legend(title="Points residual", bbox_to_anchor=(1.02, 1), loc="upper left")
    return teams, save_figure(fig, "17_defense_first_winners.png")


def analyze_biggest_upsets(feature_frame: pd.DataFrame) -> tuple[pd.DataFrame, Path]:
    rows: list[dict[str, Any]] = []
    for row in feature_frame.itertuples(index=False):
        if row.WinnerSide == "Home win":
            winner, loser = row.HomeTeam, row.AwayTeam
            winner_elo, loser_elo = row.HomeEloBefore, row.AwayEloBefore
            winner_goals, loser_goals = row.HomeGoals, row.AwayGoals
        elif row.WinnerSide == "Away win":
            winner, loser = row.AwayTeam, row.HomeTeam
            winner_elo, loser_elo = row.AwayEloBefore, row.HomeEloBefore
            winner_goals, loser_goals = row.AwayGoals, row.HomeGoals
        else:
            continue
        elo_gap = loser_elo - winner_elo
        if elo_gap <= 0:
            continue
        rows.append(
            {
                "Year": row.Year,
                "MatchID": row.MatchID,
                "StageFamily": row.StageFamily,
                "Winner": winner,
                "Loser": loser,
                "WinnerGoals": winner_goals,
                "LoserGoals": loser_goals,
                "WinnerEloBefore": winner_elo,
                "LoserEloBefore": loser_elo,
                "UpsetEloGap": elo_gap,
                "WinnerPreMatchProbability": elo_probability(winner_elo, loser_elo),
            }
        )
    upsets = pd.DataFrame(rows).sort_values("UpsetEloGap", ascending=False)
    upsets.to_csv(OUTPUTS_DIR / "biggest_elo_upsets.csv", index=False)

    plot_df = upsets.head(15).copy()
    plot_df["MatchLabel"] = (
        plot_df["Year"].astype(str) + ": " + plot_df["Winner"] + " over " + plot_df["Loser"]
    )
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=plot_df, x="UpsetEloGap", y="MatchLabel", color="#d62728", ax=ax)
    ax.set_title("Biggest Upsets by Pre-Match Elo Gap")
    ax.set_xlabel("Loser's pre-match Elo advantage")
    ax.set_ylabel("")
    return upsets, save_figure(fig, "18_biggest_elo_upsets.png")


def analyze_knockout_defense(matches: pd.DataFrame) -> tuple[pd.DataFrame, Path, dict[str, Any]]:
    games = matches.copy()
    games["Era"] = games["Year"].astype(int).map(assign_era)
    games["StageType"] = np.where(games["StageFamily"] == "Group", "Group", "Knockout")
    games["AbsGoalDifference"] = games["GoalDifference"].abs()
    games["IsDraw"] = (games["GoalResult"] == "Draw").astype(int)
    summary = (
        games.groupby(["Era", "StageType"], as_index=False)
        .agg(
            Matches=("MatchID", "count"),
            AvgGoals=("TotalGoals", "mean"),
            AvgAbsGoalDifference=("AbsGoalDifference", "mean"),
            DrawRate=("IsDraw", "mean"),
        )
        .sort_values(["Era", "StageType"])
    )
    summary.to_csv(OUTPUTS_DIR / "knockout_vs_group_defense.csv", index=False)

    group_goals = games.loc[games["StageType"] == "Group", "TotalGoals"]
    knockout_goals = games.loc[games["StageType"] == "Knockout", "TotalGoals"]
    test = ttest_ind(group_goals, knockout_goals, equal_var=False, nan_policy="omit")
    test_summary = {
        "group_avg_goals": float(group_goals.mean()),
        "knockout_avg_goals": float(knockout_goals.mean()),
        "difference_knockout_minus_group": float(knockout_goals.mean() - group_goals.mean()),
        "welch_ttest_p_value": float(test.pvalue),
    }

    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.lineplot(data=summary, x="Era", y="AvgGoals", hue="StageType", marker="o", linewidth=2.5, ax=ax)
    ax.set_title("Do Knockout Games Become More Defensive?")
    ax.set_xlabel("")
    ax.set_ylabel("Average goals per match")
    ax.tick_params(axis="x", rotation=20)
    return summary, save_figure(fig, "19_knockout_vs_group_goals_by_era.png"), test_summary


def write_portfolio_questions_report(
    analyses: dict[str, Any],
    stats_tests: dict[str, Any],
    simulation: pd.DataFrame,
) -> Path:
    overperformers = analyses["overperformers"]
    host_summary = analyses["host_summary"]
    archetypes = analyses["archetypes"]
    era_comp = analyses["era_competitiveness"]
    player_efficiency = analyses["player_efficiency"]
    defense_first = analyses["defense_first"]
    upsets = analyses["upsets"]
    knockout_test = analyses["knockout_test"]

    host_row = host_summary.loc[host_summary["IsHost"]].iloc[0]
    non_host_row = host_summary.loc[~host_summary["IsHost"]].iloc[0]
    host_p = stats_tests.get("host_win_rate_test", {}).get("p_value")
    best_era = era_comp.iloc[0]
    top_upset = upsets.iloc[0]

    lines = [
        "# Portfolio Questions Answered",
        "",
        "This report answers the next layer of portfolio questions using reproducible analysis from `src/worldcup_portfolio_pipeline.py`. Each answer is backed by a CSV output in `outputs/` and a numbered figure in `reports/figures/`.",
        "",
        "## 1. Which Countries Overperform Relative To History?",
        "",
        "Definition: for each match, a rolling Elo-style rating estimates the expected score before kickoff. A team overperforms when actual score minus expected score is positive.",
        "",
        "Top overperformers by total performance above expectation:",
    ]
    for row in overperformers.head(8).itertuples(index=False):
        lines.append(
            f"- {row.Team}: {row.PerformanceVsExpectation:.2f} above expected score across {int(row.Matches)} matches."
        )
    lines.extend(
        [
            "",
            "Figure: `reports/figures/12_overperformance_vs_elo_expectation.png`",
            "Data: `outputs/overperformance_vs_elo_expectation.csv`",
            "",
            "## 2. Do Host Countries Have A Measurable Advantage?",
            "",
            f"Host teams won {host_row.WinRate:.1%} of their team-match rows and averaged {host_row.PointsPerMatch:.2f} points per match.",
            f"Non-host teams won {non_host_row.WinRate:.1%} and averaged {non_host_row.PointsPerMatch:.2f} points per match.",
            f"The chi-square test p-value for host status versus match win is {host_p:.4f}.",
            "",
            "Interpretation: host teams show a meaningful advantage in this historical dataset, but the sample is smaller than the non-host sample and includes unusually strong host nations.",
            "",
            "Figure: `reports/figures/13_host_advantage_summary.png`",
            "Data: `outputs/host_advantage_summary.csv`",
            "",
            "## 3. Which Teams Are Dynasties Versus Occasional Contenders?",
            "",
            "Definition: the dominance index combines titles, top-four finishes, win rate, points per match, and goal difference per match.",
            "",
            "Top dominance-index teams:",
        ]
    )
    for row in archetypes.head(10).itertuples(index=False):
        lines.append(
            f"- {row.Team}: {row.PortfolioArchetype}, dominance index {row.DominanceIndex:.1f}."
        )
    lines.extend(
        [
            "",
            "Figure: `reports/figures/14_team_archetypes_dominance_index.png`",
            "Data: `outputs/team_archetypes_dominance_index.csv`",
            "",
            "## 4. Which World Cup Era Was Most Competitive?",
            "",
            "Definition: competitiveness combines close-game rate, draw rate, winner diversity, top-four diversity, and lower average goal difference.",
            "",
            f"The top era by this composite score is {best_era.Era}, with a competitiveness score of {best_era.CompetitivenessScore:.2f}.",
            "",
            "Era ranking:",
        ]
    )
    for row in era_comp.itertuples(index=False):
        lines.append(
            f"- {row.Era}: score {row.CompetitivenessScore:.2f}, close-game rate {row.CloseGameRate:.1%}, average goal difference {row.AvgAbsGoalDifference:.2f}."
        )
    lines.extend(
        [
            "",
            "Figure: `reports/figures/15_era_competitiveness_score.png`",
            "Data: `outputs/era_competitiveness.csv`",
            "",
            "## 5. Which Players Were Most Efficient?",
            "",
            "Definition: player goal efficiency is goal events per actual appearance, where an appearance means a starter or a player subbed in. A minimum of 5 appearances and 3 goal events is required.",
            "",
            "Top efficient scorers:",
        ]
    )
    for _, row in player_efficiency.head(10).iterrows():
        lines.append(
            f"- {row['Player Name']}: {row['GoalsPerAppearance']:.2f} goals per appearance, {int(row['GoalEvents'])} goal events in {int(row['Appearances'])} appearances."
        )
    lines.extend(
        [
            "",
            "Figure: `reports/figures/16_player_goal_efficiency.png`",
            "Data: `outputs/player_goal_efficiency.csv`",
            "",
            "## 6. Which Teams Win Despite Scoring Less?",
            "",
            "Definition: a simple regression estimates expected points per match from goals for per match. Teams with positive residuals earn more points than their scoring volume predicts.",
            "",
            "Top teams by points residual versus scoring volume:",
        ]
    )
    for row in defense_first.head(10).itertuples(index=False):
        lines.append(
            f"- {row.Team}: {row.PointsPerMatch:.2f} points per match, {row.GoalsForPerMatch:.2f} goals for per match, residual {row.PointsResidualVsScoring:.2f}."
        )
    lines.extend(
        [
            "",
            "Figure: `reports/figures/17_defense_first_winners.png`",
            "Data: `outputs/defense_first_winners.csv`",
            "",
            "## 7. Which Matches Were The Biggest Upsets?",
            "",
            "Definition: an upset is a win by the team with the lower pre-match Elo rating. Upset size is the winner's pre-match Elo disadvantage.",
            "",
            f"Biggest upset: {int(top_upset.Year)} {top_upset.Winner} over {top_upset.Loser}, with the winner starting {top_upset.UpsetEloGap:.1f} Elo points behind.",
            "",
            "Top upsets:",
        ]
    )
    for row in upsets.head(10).itertuples(index=False):
        lines.append(
            f"- {int(row.Year)} {row.Winner} over {row.Loser}: {row.UpsetEloGap:.1f} Elo gap, pre-match win probability {row.WinnerPreMatchProbability:.1%}."
        )
    lines.extend(
        [
            "",
            "Figure: `reports/figures/18_biggest_elo_upsets.png`",
            "Data: `outputs/biggest_elo_upsets.csv`",
            "",
            "## 8. Do Knockout Games Become More Defensive?",
            "",
            f"Group matches averaged {knockout_test['group_avg_goals']:.2f} goals. Knockout matches averaged {knockout_test['knockout_avg_goals']:.2f} goals.",
            f"The knockout-minus-group difference is {knockout_test['difference_knockout_minus_group']:.2f} goals per match, with a Welch t-test p-value of {knockout_test['welch_ttest_p_value']:.4f}.",
            "",
            "Interpretation: overall, this dataset does not support the simple claim that knockout matches are always more defensive. Early-era knockout games were high scoring, while the modern 32-team era shows lower knockout scoring than group scoring.",
            "",
            "Figure: `reports/figures/19_knockout_vs_group_goals_by_era.png`",
            "Data: `outputs/knockout_vs_group_defense.csv`",
            "",
            "## 9. Which Teams Are Most Likely To Win A Future Simulated Tournament?",
            "",
            "Definition: the simulation uses historical-only Elo strength from this dataset, shrunk toward average, in a neutral 32-team tournament. This is not a modern prediction because the dataset ends in 2014.",
            "",
            "Top simulated champion probabilities:",
        ]
    )
    for row in simulation.head(10).itertuples(index=False):
        lines.append(f"- {row.Team}: {row.ChampionProbability:.1%}.")
    lines.extend(
        [
            "",
            "Figure: `reports/figures/11_simulated_future_champion_probabilities.png`",
            "Data: `outputs/simulated_future_champion_probabilities.csv`",
            "",
            "## 10. What Changes After Enrichment?",
            "",
            "The current files support strong historical analysis, but they do not contain player age, FIFA rankings, GDP, population, squad value, club strength, injuries, or minutes played.",
            "",
            "After enrichment, the project can answer deeper causal and predictive questions:",
            "",
            "- Player age: test whether prime-age squads score more, concede less, or advance farther.",
            "- FIFA rankings: improve match prediction with pre-tournament team strength.",
            "- GDP and population: identify countries that overperform relative to national resources.",
            "- Squad value: compare market talent against actual tournament outcomes.",
            "- Confederation and travel: test whether geography, climate, and host continent shape performance.",
            "",
            "This is the next big portfolio upgrade: moving from historical event analysis to explanatory sports analytics.",
        ]
    )

    path = ROOT / "docs" / "portfolio_questions_answered.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_portfolio_question_analyses(
    cups: pd.DataFrame,
    matches: pd.DataFrame,
    team_matches: pd.DataFrame,
    team_stats: pd.DataFrame,
    player_events: pd.DataFrame,
    feature_frame: pd.DataFrame,
    simulation: pd.DataFrame,
    stats_tests: dict[str, Any],
) -> tuple[dict[str, pd.DataFrame], list[Path], Path]:
    overperformers, overperformer_figure = analyze_overperformers(feature_frame)
    host_summary, host_figure, host_test = analyze_host_advantage(team_matches, stats_tests)
    archetypes, archetype_figure = analyze_team_archetypes(team_stats)
    era_competitiveness, era_figure = analyze_era_competitiveness(cups, matches)
    player_efficiency, player_figure = analyze_player_efficiency(player_events)
    defense_first, defense_figure = analyze_defense_first_winners(team_stats)
    upsets, upset_figure = analyze_biggest_upsets(feature_frame)
    knockout_summary, knockout_figure, knockout_test = analyze_knockout_defense(matches)

    analyses: dict[str, Any] = {
        "overperformers": overperformers,
        "host_summary": host_summary,
        "host_test": host_test,
        "archetypes": archetypes,
        "era_competitiveness": era_competitiveness,
        "player_efficiency": player_efficiency,
        "defense_first": defense_first,
        "upsets": upsets,
        "knockout_summary": knockout_summary,
        "knockout_test": knockout_test,
    }
    report_path = write_portfolio_questions_report(analyses, stats_tests, simulation)
    figures = [
        overperformer_figure,
        host_figure,
        archetype_figure,
        era_figure,
        player_figure,
        defense_figure,
        upset_figure,
        knockout_figure,
    ]
    return analyses, figures, report_path


STAGE_RANK = {
    "Group": 1,
    "Preliminary": 1,
    "First round": 1,
    "Round of 16": 2,
    "Quarter-finals": 3,
    "Semi-finals": 4,
    "Third place": 5,
    "Match for third place": 5,
    "Final": 6,
    "Play-off": 2,
}

STAGE_LABEL = {
    1: "Group stage",
    2: "Round of 16 / Play-off",
    3: "Quarter-finals",
    4: "Semi-finals",
    5: "Third-place match",
    6: "Final",
}


def build_final_elo_table(feature_frame: pd.DataFrame) -> pd.DataFrame:
    final_elo = (
        pd.concat(
            [
                feature_frame[["HomeTeam", "HomeFinalElo"]].rename(
                    columns={"HomeTeam": "Team", "HomeFinalElo": "FinalElo"}
                ),
                feature_frame[["AwayTeam", "AwayFinalElo"]].rename(
                    columns={"AwayTeam": "Team", "AwayFinalElo": "FinalElo"}
                ),
            ],
            ignore_index=True,
        )
        .dropna()
        .drop_duplicates("Team", keep="last")
    )
    return final_elo


def analyze_african_teams(
    cups: pd.DataFrame,
    team_matches: pd.DataFrame,
    team_stats: pd.DataFrame,
    player_events: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], list[Path]]:
    african_matches = team_matches[team_matches["Team"].isin(CAF_TEAMS)].copy()
    participation_rows = []
    for year, group in team_matches.groupby("Year"):
        african_teams = sorted(set(group.loc[group["Team"].isin(CAF_TEAMS), "Team"]))
        qualified = int(cups.loc[cups["Year"].eq(year), "QualifiedTeams"].iloc[0])
        year_africa = african_matches[african_matches["Year"].eq(year)]
        participation_rows.append(
            {
                "Year": int(year),
                "AfricanTeams": len(african_teams),
                "QualifiedTeams": qualified,
                "AfricaShare": len(african_teams) / qualified if qualified else np.nan,
                "Teams": ", ".join(african_teams),
                "Matches": int(len(year_africa)),
                "Wins": int(year_africa["Win"].sum()),
                "Draws": int(year_africa["Draw"].sum()),
                "Losses": int(year_africa["Loss"].sum()),
                "WinRate": float(year_africa["Win"].mean()) if len(year_africa) else 0.0,
                "PointsPerMatch": float(year_africa["Points"].mean()) if len(year_africa) else 0.0,
            }
        )
    participation = pd.DataFrame(participation_rows).sort_values("Year")
    participation.to_csv(OUTPUTS_DIR / "african_team_representation_by_year.csv", index=False)

    africa_team_performance = team_stats[team_stats["Team"].isin(CAF_TEAMS)].copy()
    max_stage = (
        african_matches.assign(StageRank=african_matches["StageFamily"].map(STAGE_RANK).fillna(1).astype(int))
        .sort_values(["Team", "StageRank"], ascending=[True, False])
        .groupby("Team", as_index=False)
        .first()[["Team", "StageRank", "StageFamily", "Year"]]
        .rename(columns={"StageRank": "BestStageRank", "StageFamily": "BestStage", "Year": "BestStageYear"})
    )
    africa_team_performance = africa_team_performance.merge(max_stage, on="Team", how="left")
    africa_team_performance["BestStageLabel"] = africa_team_performance["BestStageRank"].map(STAGE_LABEL)
    africa_team_performance = africa_team_performance.sort_values(
        ["BestStageRank", "Wins", "PointsPerMatch"], ascending=False
    )
    africa_team_performance.to_csv(OUTPUTS_DIR / "african_team_performance.csv", index=False)

    african_player_events = player_events[player_events["PlayerTeam"].isin(CAF_TEAMS)].copy()
    african_player_events["Appeared"] = african_player_events["Appeared"].astype(int)
    african_players = (
        african_player_events.groupby("Player Name", as_index=False)
        .agg(
            Teams=("PlayerTeam", lambda values: ", ".join(sorted(set(values)))),
            GoalEvents=("GoalEvents", "sum"),
            Appearances=("Appeared", "sum"),
            MatchWins=("PlayerMatchWin", "sum"),
            ListedMatches=("MatchID", "nunique"),
            Tournaments=("Year", "nunique"),
            YellowCards=("YellowCardEvents", "sum"),
            RedCards=("RedCardEvents", "sum"),
        )
        .query("Appearances > 0")
    )
    african_players["GoalsPerAppearance"] = african_players["GoalEvents"] / african_players["Appearances"]
    african_players["PlayerImpactScore"] = (
        african_players["GoalEvents"] * 3
        + african_players["MatchWins"] * 1.5
        + african_players["Appearances"] * 0.25
    )
    african_players = african_players.sort_values(
        ["GoalEvents", "PlayerImpactScore", "MatchWins"], ascending=False
    )
    african_players.to_csv(OUTPUTS_DIR / "key_african_players.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.lineplot(data=participation, x="Year", y="AfricanTeams", marker="o", linewidth=2.5, ax=ax)
    ax.set_title("African Team Representation by World Cup")
    ax.set_xlabel("World Cup year")
    ax.set_ylabel("African teams")
    ax.set_ylim(0, max(10, participation["AfricanTeams"].max() + 1))
    representation_figure = save_figure(fig, "20_african_team_representation.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_teams = africa_team_performance.head(12).copy()
    sns.barplot(data=plot_teams, x="Wins", y="Team", hue="BestStageLabel", dodge=False, ax=ax)
    ax.set_title("African Team Performance and Best Stage Reached")
    ax.set_xlabel("World Cup match wins")
    ax.set_ylabel("")
    ax.legend(title="Best stage", bbox_to_anchor=(1.02, 1), loc="upper left")
    performance_figure = save_figure(fig, "21_african_team_performance.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_players = african_players.head(15).copy()
    sns.barplot(data=plot_players, x="GoalEvents", y="Player Name", hue="Teams", dodge=False, ax=ax)
    ax.set_title("Key African Players by World Cup Goal Events")
    ax.set_xlabel("Goal events")
    ax.set_ylabel("")
    ax.legend(title="Team", bbox_to_anchor=(1.02, 1), loc="upper left")
    players_figure = save_figure(fig, "22_key_african_players.png")

    return (
        {
            "african_representation": participation,
            "african_team_performance": africa_team_performance,
            "key_african_players": african_players,
        },
        [representation_figure, performance_figure, players_figure],
    )


def build_2026_historical_field(team_stats: pd.DataFrame, feature_frame: pd.DataFrame) -> pd.DataFrame:
    final_elo = build_final_elo_table(feature_frame)
    teams = team_stats.merge(final_elo, on="Team", how="left").copy()
    teams["FinalElo"] = teams["FinalElo"].fillna(1500)
    teams["Confederation"] = teams["Team"].map(CONFEDERATION_MAP).fillna("Unknown")
    teams["ActiveForScenario"] = ~teams["Team"].isin(INACTIVE_2026_TEAMS)
    teams["ScenarioStrength"] = 1500 + 0.86 * (teams["FinalElo"] - 1500)
    teams["ScenarioStrength"] += 5 * teams["Titles"] + 1.5 * teams["TopFourFinishes"]
    eligible = teams[teams["ActiveForScenario"] & teams["Confederation"].ne("Unknown")].copy()

    selected_parts = []
    slot_targets = {"UEFA": 16, "CAF": 9, "AFC": 8, "CONMEBOL": 6, "CONCACAF": 6, "OFC": 1}
    hosts = eligible[eligible["Team"].isin(WORLD_CUP_2026_HOSTS)].copy()
    hosts["ScenarioQualificationPath"] = "Host auto-qualifier"
    selected_parts.append(hosts)
    selected_names = set(hosts["Team"])

    for confed, target in slot_targets.items():
        already = len(hosts[hosts["Confederation"].eq(confed)])
        needed = max(0, target - already)
        pool = eligible[
            eligible["Confederation"].eq(confed) & ~eligible["Team"].isin(selected_names)
        ].nlargest(needed, "ScenarioStrength")
        pool = pool.copy()
        pool["ScenarioQualificationPath"] = f"{confed} historical slot"
        selected_parts.append(pool)
        selected_names.update(pool["Team"])

    playoff_pool = eligible[
        eligible["Confederation"].isin(["AFC", "CAF", "CONMEBOL", "CONCACAF", "OFC"])
        & ~eligible["Team"].isin(selected_names)
    ].nlargest(2, "ScenarioStrength")
    playoff_pool = playoff_pool.copy()
    playoff_pool["ScenarioQualificationPath"] = "Historical play-off wildcard"
    selected_parts.append(playoff_pool)

    field = pd.concat(selected_parts, ignore_index=True).drop_duplicates("Team")
    field = field.nlargest(48, "ScenarioStrength").sort_values(["Confederation", "ScenarioStrength"], ascending=[True, False])
    field.to_csv(OUTPUTS_DIR / "worldcup_2026_historical_field.csv", index=False)
    return field


def simulate_worldcup_2026_historical(
    field: pd.DataFrame,
    n_simulations: int = 5000,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, Path]:
    rng = np.random.default_rng(random_seed + 2026)
    teams = field["Team"].to_numpy()
    strength = dict(zip(field["Team"], field["ScenarioStrength"]))
    confed = dict(zip(field["Team"], field["Confederation"]))
    stage_counts = {
        team: {
            "RoundOf32": 0,
            "RoundOf16": 0,
            "QuarterFinal": 0,
            "SemiFinal": 0,
            "Final": 0,
            "Champion": 0,
            "GroupPoints": 0.0,
        }
        for team in teams
    }
    draw_probability = 0.24

    def group_match(a: str, b: str) -> str:
        p_a = elo_probability(strength[a], strength[b])
        outcome = rng.choice(["A", "D", "B"], p=[(1 - draw_probability) * p_a, draw_probability, (1 - draw_probability) * (1 - p_a)])
        return str(outcome)

    def knockout_winner(a: str, b: str) -> str:
        p_a = elo_probability(strength[a], strength[b])
        return a if rng.random() < p_a else b

    for _ in range(n_simulations):
        shuffled = rng.permutation(teams)
        groups = shuffled.reshape(12, 4)
        qualified: list[str] = []
        third_place: list[tuple[str, float, float]] = []
        for group in groups:
            standings = {
                team: {"points": 0.0, "rating_tiebreaker": strength[team] + rng.normal(0, 18)}
                for team in group
            }
            for i in range(4):
                for j in range(i + 1, 4):
                    a, b = group[i], group[j]
                    outcome = group_match(a, b)
                    if outcome == "A":
                        standings[a]["points"] += 3
                    elif outcome == "B":
                        standings[b]["points"] += 3
                    else:
                        standings[a]["points"] += 1
                        standings[b]["points"] += 1
            ordered = sorted(
                standings,
                key=lambda team: (standings[team]["points"], standings[team]["rating_tiebreaker"]),
                reverse=True,
            )
            for team in group:
                stage_counts[team]["GroupPoints"] += standings[team]["points"]
            qualified.extend(ordered[:2])
            third_place.append((ordered[2], standings[ordered[2]]["points"], standings[ordered[2]]["rating_tiebreaker"]))

        third_place_sorted = sorted(third_place, key=lambda item: (item[1], item[2]), reverse=True)
        qualified.extend([team for team, _, _ in third_place_sorted[:8]])
        for team in qualified:
            stage_counts[team]["RoundOf32"] += 1

        bracket = list(rng.permutation(qualified))
        round_names = ["RoundOf16", "QuarterFinal", "SemiFinal", "Final", "Champion"]
        for round_name in round_names:
            next_round = []
            for i in range(0, len(bracket), 2):
                winner = knockout_winner(bracket[i], bracket[i + 1])
                next_round.append(winner)
            for team in next_round:
                stage_counts[team][round_name] += 1
            bracket = next_round

    rows = []
    for team, counts in stage_counts.items():
        rows.append(
            {
                "Team": team,
                "Confederation": confed[team],
                "AverageGroupPoints": counts["GroupPoints"] / n_simulations,
                "RoundOf32Probability": counts["RoundOf32"] / n_simulations,
                "RoundOf16Probability": counts["RoundOf16"] / n_simulations,
                "QuarterFinalProbability": counts["QuarterFinal"] / n_simulations,
                "SemiFinalProbability": counts["SemiFinal"] / n_simulations,
                "FinalProbability": counts["Final"] / n_simulations,
                "ChampionProbability": counts["Champion"] / n_simulations,
                "ScenarioStrength": strength[team],
            }
        )
    predictions = pd.DataFrame(rows).sort_values("ChampionProbability", ascending=False)
    predictions.to_csv(OUTPUTS_DIR / "worldcup_2026_historical_prediction.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_df = predictions.head(15).copy()
    sns.barplot(data=plot_df, x="ChampionProbability", y="Team", hue="Confederation", dodge=False, ax=ax)
    ax.set_title("Historical-Only 2026 World Cup Scenario")
    ax.set_xlabel("Champion probability")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.legend(title="Confederation", bbox_to_anchor=(1.02, 1), loc="upper left")
    figure_path = save_figure(fig, "23_worldcup_2026_historical_prediction.png")
    return predictions, figure_path


def write_africa_and_2026_report(
    africa_tables: dict[str, pd.DataFrame],
    prediction_2026: pd.DataFrame,
    field_2026: pd.DataFrame,
) -> Path:
    representation = africa_tables["african_representation"]
    performance = africa_tables["african_team_performance"]
    players = africa_tables["key_african_players"]
    latest = representation.sort_values("Year").iloc[-1]
    peak = representation.sort_values("AfricanTeams", ascending=False).iloc[0]
    top_african_2026 = prediction_2026[prediction_2026["Confederation"].eq("CAF")].head(10)
    field_caf = field_2026[field_2026["Confederation"].eq("CAF")].sort_values("ScenarioStrength", ascending=False)

    lines = [
        "# African Teams and 2026 Historical Predictor",
        "",
        "This report adds an Africa-focused analysis and a historical-only 2026 World Cup scenario. The current CSV data ends in 2014, so this report is honest about what the dataset can and cannot know.",
        "",
        "External format context: FIFA's 2026 tournament format has 48 teams, 12 groups of four, a Round of 32, and the top two teams plus eight best third-place teams advancing from the group stage. FIFA's allocation gives CAF nine direct slots plus one play-off tournament place.",
        "",
        "Source URLs: `https://gpcustomersupportfwc2026.tickets.fifa.com/hc/en-gb/articles/28784798873117-9-What-is-the-format-for-the-FIFA-World-Cup-2026-tournament` and `https://inside.fifa.com/organisation/media-releases/bureau-of-the-council-recommends-slot-allocation-for-the-2026-fifa-wor-2878254`.",
        "",
        "Important caveat: the current dataset misses the 2018 and 2022 World Cups. That means it does not include Morocco's 2022 semifinal run, which is the real current high-water mark for African men's World Cup performance.",
        "",
        "## Are African Teams More Or Less Present?",
        "",
        f"In the dataset's latest tournament, {int(latest.Year)}, there were {int(latest.AfricanTeams)} African teams out of {int(latest.QualifiedTeams)} qualified teams ({latest.AfricaShare:.1%}).",
        f"The highest African representation in this dataset was {int(peak.AfricanTeams)} teams in {int(peak.Year)}.",
        "",
        "The long-run story is growth: African representation moves from rare early appearances to a regular multi-team presence in the modern 32-team era. The 2026 format should increase representation further because CAF has nine direct slots plus one play-off path.",
        "",
        "Figure: `reports/figures/20_african_team_representation.png`",
        "Data: `outputs/african_team_representation_by_year.csv`",
        "",
        "## How Far Have African Teams Come In This Dataset?",
        "",
        "Best African team performances in the current files:",
    ]
    for row in performance.head(10).itertuples(index=False):
        lines.append(
            f"- {row.Team}: best stage {row.BestStageLabel} in {int(row.BestStageYear)}, {int(row.Wins)} total wins, {row.PointsPerMatch:.2f} points per match."
        )
    lines.extend(
        [
            "",
            "Dataset-only answer: Cameroon, Senegal, and Ghana are the major high-water marks because each reached the quarter-finals by 2014. With 2022 data added, Morocco would become the clear African peak because of its semifinal run.",
            "",
            "Figure: `reports/figures/21_african_team_performance.png`",
            "Data: `outputs/african_team_performance.csv`",
            "",
            "## Key African Players",
            "",
            "The player table has event strings, not full minutes or advanced player metrics. So key players here are identified by World Cup goal events, appearances, and match wins within the dataset.",
            "",
            "Top African players by goal events:",
        ]
    )
    for _, row in players.head(12).iterrows():
        lines.append(
            f"- {row['Player Name']}: {int(row['GoalEvents'])} goal events, {int(row['Appearances'])} appearances, teams: {row['Teams']}."
        )
    lines.extend(
        [
            "",
            "Figure: `reports/figures/22_key_african_players.png`",
            "Data: `outputs/key_african_players.csv`",
            "",
            "## What Does The Historical-Only Predictor Say About 2026?",
            "",
            "The predictor uses this project's historical Elo-style strength scores and simulates the official 2026 structure: 48 teams, 12 groups of four, Round of 32, and knockout rounds. It does not use live qualifiers, modern rosters, FIFA rankings, injuries, or 2018/2022 performance.",
            "",
            "Historical-only 2026 scenario favorites:",
        ]
    )
    for row in prediction_2026.head(12).itertuples(index=False):
        lines.append(
            f"- {row.Team}: champion probability {row.ChampionProbability:.1%}, quarter-final probability {row.QuarterFinalProbability:.1%}."
        )
    lines.extend(
        [
            "",
            "Top African teams in the 2026 historical scenario:",
        ]
    )
    for row in top_african_2026.itertuples(index=False):
        lines.append(
            f"- {row.Team}: champion probability {row.ChampionProbability:.1%}, Round of 32 probability {row.RoundOf32Probability:.1%}, quarter-final probability {row.QuarterFinalProbability:.1%}."
        )
    lines.extend(
        [
            "",
            "Scenario African field selected by historical strength:",
        ]
    )
    for row in field_caf.itertuples(index=False):
        lines.append(f"- {row.Team}: {row.ScenarioQualificationPath}, strength {row.ScenarioStrength:.1f}.")
    lines.extend(
        [
            "",
            "Figure: `reports/figures/23_worldcup_2026_historical_prediction.png`",
            "Data: `outputs/worldcup_2026_historical_prediction.csv`",
            "Field: `outputs/worldcup_2026_historical_field.csv`",
            "",
            "## What Enrichment Would Change",
            "",
            "To make the Africa and 2026 analysis stronger, the next data additions should be:",
            "",
            "- 2018 and 2022 World Cup matches and players.",
            "- 2026 qualified teams and actual draw.",
            "- FIFA rankings before each tournament.",
            "- Player ages, clubs, minutes, and market values.",
            "- Country-level GDP, population, football investment, and confederation strength.",
            "",
            "That would let the project move from historical pattern recognition to a modern forecast with stronger explanatory power.",
        ]
    )
    path = ROOT / "docs" / "africa_and_2026_prediction.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_africa_and_2026_analyses(
    cups: pd.DataFrame,
    team_matches: pd.DataFrame,
    team_stats: pd.DataFrame,
    player_events: pd.DataFrame,
    feature_frame: pd.DataFrame,
    n_simulations: int,
    random_seed: int,
) -> tuple[dict[str, pd.DataFrame], list[Path], Path]:
    africa_tables, africa_figures = analyze_african_teams(cups, team_matches, team_stats, player_events)
    field_2026 = build_2026_historical_field(team_stats, feature_frame)
    prediction_2026, prediction_figure = simulate_worldcup_2026_historical(
        field_2026,
        n_simulations=n_simulations,
        random_seed=random_seed,
    )
    report_path = write_africa_and_2026_report(africa_tables, prediction_2026, field_2026)
    tables = {
        **africa_tables,
        "worldcup_2026_historical_field": field_2026,
        "worldcup_2026_historical_prediction": prediction_2026,
    }
    return tables, [*africa_figures, prediction_figure], report_path


def normal_two_sided_p(z_score: float) -> float:
    return float(math.erfc(abs(z_score) / math.sqrt(2)))


def p_value_label(p_value: float | None) -> str:
    if p_value is None or pd.isna(p_value):
        return "not available"
    if p_value < 0.001:
        return "statistically significant at 0.1%"
    if p_value < 0.01:
        return "statistically significant at 1%"
    if p_value < 0.05:
        return "statistically significant at 5%"
    return "not statistically significant at 5%"


def two_proportion_z_test(success_a: float, n_a: float, success_b: float, n_b: float) -> tuple[float, float]:
    p_a = success_a / n_a
    p_b = success_b / n_b
    pooled = (success_a + success_b) / (n_a + n_b)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    if se == 0:
        return np.nan, np.nan
    z_score = (p_a - p_b) / se
    return float(z_score), normal_two_sided_p(z_score)


def cohens_d(group_a: pd.Series, group_b: pd.Series) -> float:
    a = group_a.dropna().astype(float)
    b = group_b.dropna().astype(float)
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled_var = ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)
    if pooled_var <= 0:
        return np.nan
    return float((b.mean() - a.mean()) / math.sqrt(pooled_var))


def cramers_v_from_table(table: pd.DataFrame) -> float:
    chi2, _, _, _ = chi2_contingency(table)
    n = table.to_numpy().sum()
    if n == 0:
        return np.nan
    rows, cols = table.shape
    denominator = n * (min(rows - 1, cols - 1))
    return float(math.sqrt(chi2 / denominator)) if denominator else np.nan


def exact_mcnemar_p_value(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = min(b, c)
    probability = sum(math.comb(n, i) * (0.5**n) for i in range(tail + 1))
    return float(min(1.0, 2 * probability))


def wilson_interval(probability: float, n: int, z_score: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return np.nan, np.nan
    center = (probability + z_score**2 / (2 * n)) / (1 + z_score**2 / n)
    margin = (
        z_score
        * math.sqrt((probability * (1 - probability) / n) + (z_score**2 / (4 * n**2)))
        / (1 + z_score**2 / n)
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def add_regression_test(
    rows: list[dict[str, Any]],
    df: pd.DataFrame,
    predictor: str,
    outcome: str,
    question: str,
) -> None:
    sample = df[[predictor, outcome]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sample) < 3:
        return
    result = stats.linregress(sample[predictor].astype(float), sample[outcome].astype(float))
    rows.append(
        {
            "Question": question,
            "Predictor": predictor,
            "Outcome": outcome,
            "N": int(len(sample)),
            "Slope": float(result.slope),
            "Intercept": float(result.intercept),
            "CorrelationR": float(result.rvalue),
            "RSquared": float(result.rvalue**2),
            "PValue": float(result.pvalue),
            "Significance": p_value_label(float(result.pvalue)),
        }
    )


def add_correlation_tests(
    rows: list[dict[str, Any]],
    df: pd.DataFrame,
    variable_a: str,
    variable_b: str,
    question: str,
) -> None:
    sample = df[[variable_a, variable_b]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sample) < 3:
        return
    pearson = stats.pearsonr(sample[variable_a].astype(float), sample[variable_b].astype(float))
    spearman = stats.spearmanr(sample[variable_a].astype(float), sample[variable_b].astype(float))
    for method, result in [("Pearson", pearson), ("Spearman", spearman)]:
        rows.append(
            {
                "Question": question,
                "VariableA": variable_a,
                "VariableB": variable_b,
                "Method": method,
                "N": int(len(sample)),
                "Coefficient": float(result.statistic),
                "PValue": float(result.pvalue),
                "Significance": p_value_label(float(result.pvalue)),
            }
        )


def build_african_representation_table(cups: pd.DataFrame, team_matches: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, group in team_matches.groupby("Year"):
        african_teams = sorted(set(group.loc[group["Team"].isin(CAF_TEAMS), "Team"]))
        qualified = int(cups.loc[cups["Year"].eq(year), "QualifiedTeams"].iloc[0])
        rows.append(
            {
                "Year": int(year),
                "AfricanTeams": len(african_teams),
                "QualifiedTeams": qualified,
                "AfricaShare": len(african_teams) / qualified if qualified else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("Year")


def run_advanced_statistical_tests(
    cups: pd.DataFrame,
    matches: pd.DataFrame,
    team_matches: pd.DataFrame,
    predictions: pd.DataFrame,
    prediction_2026: pd.DataFrame,
    simulations: int,
) -> tuple[dict[str, pd.DataFrame], list[Path], Path]:
    correlation_rows: list[dict[str, Any]] = []
    regression_rows: list[dict[str, Any]] = []
    hypothesis_rows: list[dict[str, Any]] = []

    tournament = cups.copy()
    tournament["LogAttendance"] = np.log(tournament["Attendance"].replace(0, np.nan))
    for variable in ["GoalsPerMatch", "GoalsScored", "QualifiedTeams", "MatchesPlayed", "Attendance"]:
        add_correlation_tests(
            correlation_rows,
            tournament,
            "Year",
            variable,
            f"Correlation between tournament year and {variable}.",
        )
    add_correlation_tests(
        correlation_rows,
        tournament,
        "QualifiedTeams",
        "GoalsPerMatch",
        "Correlation between tournament expansion and scoring rate.",
    )

    for outcome in ["GoalsPerMatch", "GoalsScored", "QualifiedTeams", "MatchesPlayed", "LogAttendance"]:
        add_regression_test(
            regression_rows,
            tournament,
            "Year",
            outcome,
            f"Linear trend for {outcome} over time.",
        )

    africa_representation = build_african_representation_table(cups, team_matches)
    add_regression_test(
        regression_rows,
        africa_representation,
        "Year",
        "AfricanTeams",
        "Trend in African team count over time.",
    )
    add_regression_test(
        regression_rows,
        africa_representation,
        "Year",
        "AfricaShare",
        "Trend in African share of qualified teams over time.",
    )

    host = team_matches[team_matches["IsHost"].astype(bool)].copy()
    non_host = team_matches[~team_matches["IsHost"].astype(bool)].copy()
    z_score, p_value = two_proportion_z_test(host["Win"].sum(), len(host), non_host["Win"].sum(), len(non_host))
    table = pd.crosstab(team_matches["IsHost"], team_matches["Win"])
    chi2, chi_p, _, _ = chi2_contingency(table)
    hypothesis_rows.append(
        {
            "Question": "Do host teams win more often?",
            "Test": "Two-proportion z-test",
            "GroupA": "Host",
            "GroupB": "Non-host",
            "Metric": "Win rate",
            "GroupAValue": float(host["Win"].mean()),
            "GroupBValue": float(non_host["Win"].mean()),
            "Effect": float(host["Win"].mean() - non_host["Win"].mean()),
            "Statistic": z_score,
            "PValue": p_value,
            "SecondaryStatistic": float(chi2),
            "SecondaryPValue": float(chi_p),
            "EffectSize": cramers_v_from_table(table),
            "Significance": p_value_label(p_value),
        }
    )
    host_t = ttest_ind(host["Points"], non_host["Points"], equal_var=False, nan_policy="omit")
    hypothesis_rows.append(
        {
            "Question": "Do host teams earn more points per match?",
            "Test": "Welch t-test",
            "GroupA": "Host",
            "GroupB": "Non-host",
            "Metric": "Points",
            "GroupAValue": float(host["Points"].mean()),
            "GroupBValue": float(non_host["Points"].mean()),
            "Effect": float(host["Points"].mean() - non_host["Points"].mean()),
            "Statistic": float(host_t.statistic),
            "PValue": float(host_t.pvalue),
            "SecondaryStatistic": np.nan,
            "SecondaryPValue": np.nan,
            "EffectSize": cohens_d(non_host["Points"], host["Points"]),
            "Significance": p_value_label(float(host_t.pvalue)),
        }
    )

    games = matches.copy()
    games["StageType"] = np.where(games["StageFamily"] == "Group", "Group", "Knockout")
    group_goals = games.loc[games["StageType"].eq("Group"), "TotalGoals"]
    knockout_goals = games.loc[games["StageType"].eq("Knockout"), "TotalGoals"]
    knockout_t = ttest_ind(group_goals, knockout_goals, equal_var=False, nan_policy="omit")
    knockout_u = stats.mannwhitneyu(group_goals, knockout_goals, alternative="two-sided")
    hypothesis_rows.append(
        {
            "Question": "Do knockout matches have different goal totals than group matches?",
            "Test": "Welch t-test plus Mann-Whitney U",
            "GroupA": "Group",
            "GroupB": "Knockout",
            "Metric": "Total goals",
            "GroupAValue": float(group_goals.mean()),
            "GroupBValue": float(knockout_goals.mean()),
            "Effect": float(knockout_goals.mean() - group_goals.mean()),
            "Statistic": float(knockout_t.statistic),
            "PValue": float(knockout_t.pvalue),
            "SecondaryStatistic": float(knockout_u.statistic),
            "SecondaryPValue": float(knockout_u.pvalue),
            "EffectSize": cohens_d(group_goals, knockout_goals),
            "Significance": p_value_label(float(knockout_t.pvalue)),
        }
    )

    modern = games[games["Year"].astype(int) >= 1998]
    modern_group = modern.loc[modern["StageType"].eq("Group"), "TotalGoals"]
    modern_knockout = modern.loc[modern["StageType"].eq("Knockout"), "TotalGoals"]
    modern_t = ttest_ind(modern_group, modern_knockout, equal_var=False, nan_policy="omit")
    hypothesis_rows.append(
        {
            "Question": "In the modern 32-team era, are knockout matches lower scoring?",
            "Test": "Welch t-test",
            "GroupA": "Modern group",
            "GroupB": "Modern knockout",
            "Metric": "Total goals",
            "GroupAValue": float(modern_group.mean()),
            "GroupBValue": float(modern_knockout.mean()),
            "Effect": float(modern_knockout.mean() - modern_group.mean()),
            "Statistic": float(modern_t.statistic),
            "PValue": float(modern_t.pvalue),
            "SecondaryStatistic": np.nan,
            "SecondaryPValue": np.nan,
            "EffectSize": cohens_d(modern_group, modern_knockout),
            "Significance": p_value_label(float(modern_t.pvalue)),
        }
    )

    africa_tm = team_matches.assign(IsAfrican=team_matches["Team"].isin(CAF_TEAMS))
    african = africa_tm[africa_tm["IsAfrican"]]
    non_african = africa_tm[~africa_tm["IsAfrican"]]
    z_score, p_value = two_proportion_z_test(
        african["Win"].sum(),
        len(african),
        non_african["Win"].sum(),
        len(non_african),
    )
    hypothesis_rows.append(
        {
            "Question": "Do African teams have a different historical match win rate?",
            "Test": "Two-proportion z-test",
            "GroupA": "African teams",
            "GroupB": "Non-African teams",
            "Metric": "Win rate",
            "GroupAValue": float(african["Win"].mean()),
            "GroupBValue": float(non_african["Win"].mean()),
            "Effect": float(african["Win"].mean() - non_african["Win"].mean()),
            "Statistic": z_score,
            "PValue": p_value,
            "SecondaryStatistic": np.nan,
            "SecondaryPValue": np.nan,
            "EffectSize": np.nan,
            "Significance": p_value_label(p_value),
        }
    )
    african_ppm_t = ttest_ind(african["Points"], non_african["Points"], equal_var=False, nan_policy="omit")
    hypothesis_rows.append(
        {
            "Question": "Do African teams have a different points-per-match distribution?",
            "Test": "Welch t-test",
            "GroupA": "African teams",
            "GroupB": "Non-African teams",
            "Metric": "Points",
            "GroupAValue": float(african["Points"].mean()),
            "GroupBValue": float(non_african["Points"].mean()),
            "Effect": float(african["Points"].mean() - non_african["Points"].mean()),
            "Statistic": float(african_ppm_t.statistic),
            "PValue": float(african_ppm_t.pvalue),
            "SecondaryStatistic": np.nan,
            "SecondaryPValue": np.nan,
            "EffectSize": cohens_d(non_african["Points"], african["Points"]),
            "Significance": p_value_label(float(african_ppm_t.pvalue)),
        }
    )

    early_africa = africa_representation[africa_representation["Year"] < 1998]["AfricaShare"]
    modern_africa = africa_representation[africa_representation["Year"] >= 1998]["AfricaShare"]
    africa_share_t = ttest_ind(early_africa, modern_africa, equal_var=False, nan_policy="omit")
    hypothesis_rows.append(
        {
            "Question": "Did African representation share increase in the modern era?",
            "Test": "Welch t-test",
            "GroupA": "Pre-1998 tournaments",
            "GroupB": "1998-2014 tournaments",
            "Metric": "Africa share",
            "GroupAValue": float(early_africa.mean()),
            "GroupBValue": float(modern_africa.mean()),
            "Effect": float(modern_africa.mean() - early_africa.mean()),
            "Statistic": float(africa_share_t.statistic),
            "PValue": float(africa_share_t.pvalue),
            "SecondaryStatistic": np.nan,
            "SecondaryPValue": np.nan,
            "EffectSize": cohens_d(early_africa, modern_africa),
            "Significance": p_value_label(float(africa_share_t.pvalue)),
        }
    )

    actual = predictions["GoalResult"]
    model_pred = predictions["BestModelPrediction"]
    baseline_class = actual.value_counts().idxmax()
    baseline_pred = pd.Series(np.repeat(baseline_class, len(actual)), index=actual.index)
    model_correct = model_pred.eq(actual)
    baseline_correct = baseline_pred.eq(actual)
    b = int((~baseline_correct & model_correct).sum())
    c = int((baseline_correct & ~model_correct).sum())
    mcnemar_p = exact_mcnemar_p_value(b, c)
    hypothesis_rows.append(
        {
            "Question": "Does the best ML model significantly beat the majority baseline?",
            "Test": "Exact McNemar test",
            "GroupA": "Best model",
            "GroupB": "Majority baseline",
            "Metric": "Paired correctness",
            "GroupAValue": float(model_correct.mean()),
            "GroupBValue": float(baseline_correct.mean()),
            "Effect": float(model_correct.mean() - baseline_correct.mean()),
            "Statistic": float(b - c),
            "PValue": mcnemar_p,
            "SecondaryStatistic": float(b + c),
            "SecondaryPValue": np.nan,
            "EffectSize": np.nan,
            "Significance": p_value_label(mcnemar_p),
        }
    )

    correlation_tests = pd.DataFrame(correlation_rows)
    regression_tests = pd.DataFrame(regression_rows)
    hypothesis_tests = pd.DataFrame(hypothesis_rows)

    probability_intervals = prediction_2026.copy()
    bounds = probability_intervals["ChampionProbability"].map(lambda probability: wilson_interval(probability, simulations))
    probability_intervals["ChampionProbabilityLower95"] = bounds.map(lambda item: item[0])
    probability_intervals["ChampionProbabilityUpper95"] = bounds.map(lambda item: item[1])
    probability_intervals.to_csv(OUTPUTS_DIR / "worldcup_2026_probability_intervals.csv", index=False)

    correlation_tests.to_csv(OUTPUTS_DIR / "statistical_correlation_tests.csv", index=False)
    regression_tests.to_csv(OUTPUTS_DIR / "statistical_regression_tests.csv", index=False)
    hypothesis_tests.to_csv(OUTPUTS_DIR / "statistical_hypothesis_tests.csv", index=False)

    corr_vars = ["Year", "GoalsScored", "GoalsPerMatch", "QualifiedTeams", "MatchesPlayed", "Attendance"]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(tournament[corr_vars].corr(), annot=True, cmap="vlag", center=0, fmt=".2f", ax=ax)
    ax.set_title("Tournament-Level Correlation Matrix")
    corr_figure = save_figure(fig, "24_tournament_correlation_heatmap.png")

    plot_tests = hypothesis_tests.copy()
    plot_tests["ShortQuestion"] = plot_tests["Question"].str.replace("Does the ", "", regex=False).str.replace(
        "Do ", "", regex=False
    )
    plot_tests["NegLog10P"] = -np.log10(plot_tests["PValue"].clip(lower=1e-12))
    fig, ax = plt.subplots(figsize=(11, 6.5))
    sns.barplot(data=plot_tests.sort_values("NegLog10P", ascending=False), x="NegLog10P", y="ShortQuestion", hue="Significance", dodge=False, ax=ax)
    ax.axvline(-math.log10(0.05), color="black", linestyle="--", linewidth=1)
    ax.set_title("Statistical Test Strength")
    ax.set_xlabel("-log10(p-value), larger means stronger evidence")
    ax.set_ylabel("")
    ax.legend(title="")
    pvalue_figure = save_figure(fig, "25_statistical_test_pvalues.png")

    top_probs = probability_intervals.head(12).copy()
    fig, ax = plt.subplots(figsize=(10, 6))
    y_positions = np.arange(len(top_probs))
    ax.barh(y_positions, top_probs["ChampionProbability"], color="#1f77b4")
    ax.errorbar(
        top_probs["ChampionProbability"],
        y_positions,
        xerr=[
            top_probs["ChampionProbability"] - top_probs["ChampionProbabilityLower95"],
            top_probs["ChampionProbabilityUpper95"] - top_probs["ChampionProbability"],
        ],
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    ax.set_yticks(y_positions)
    ax.set_yticklabels(top_probs["Team"])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.set_title("2026 Historical Scenario Champion Probabilities With 95% Intervals")
    ax.set_xlabel("Champion probability")
    interval_figure = save_figure(fig, "26_2026_probability_intervals.png")

    report_path = write_statistical_significance_report(
        correlation_tests,
        regression_tests,
        hypothesis_tests,
        probability_intervals,
    )
    tables = {
        "statistical_correlation_tests": correlation_tests,
        "statistical_regression_tests": regression_tests,
        "statistical_hypothesis_tests": hypothesis_tests,
        "worldcup_2026_probability_intervals": probability_intervals,
    }
    return tables, [corr_figure, pvalue_figure, interval_figure], report_path


def write_statistical_significance_report(
    correlation_tests: pd.DataFrame,
    regression_tests: pd.DataFrame,
    hypothesis_tests: pd.DataFrame,
    probability_intervals: pd.DataFrame,
) -> Path:
    def get_hypothesis(question: str) -> pd.Series:
        return hypothesis_tests[hypothesis_tests["Question"].eq(question)].iloc[0]

    goals_trend = regression_tests[regression_tests["Outcome"].eq("GoalsPerMatch")].iloc[0]
    africa_trend = regression_tests[regression_tests["Outcome"].eq("AfricanTeams")].iloc[0]
    host_win = get_hypothesis("Do host teams win more often?")
    knockout = get_hypothesis("Do knockout matches have different goal totals than group matches?")
    modern_knockout = get_hypothesis("In the modern 32-team era, are knockout matches lower scoring?")
    african_win = get_hypothesis("Do African teams have a different historical match win rate?")
    model_lift = get_hypothesis("Does the best ML model significantly beat the majority baseline?")

    strongest_correlations = (
        correlation_tests[correlation_tests["Method"].eq("Pearson")]
        .assign(AbsCoefficient=lambda df: df["Coefficient"].abs())
        .sort_values("AbsCoefficient", ascending=False)
        .head(6)
    )

    lines = [
        "# Statistical Significance Report",
        "",
        "This report adds formal statistical tests to the World Cup portfolio project. The goal is not just to report p-values, but to connect each test to a clear football question and include effect size where practical.",
        "",
        "## Methods Used",
        "",
        "- Pearson and Spearman correlation coefficients for tournament-level relationships.",
        "- Simple linear regression with slope, R-squared, and p-value for trends over time.",
        "- Two-proportion z-tests for win-rate comparisons.",
        "- Chi-square tests and Cramer's V for categorical association.",
        "- Welch t-tests for comparing means without assuming equal variance.",
        "- Mann-Whitney U as a non-parametric backup for group versus knockout goals.",
        "- Exact McNemar test for paired model-versus-baseline correctness.",
        "- Wilson 95% intervals for simulated 2026 champion probabilities.",
        "",
        "## Correlation Results",
        "",
        "Strongest tournament-level Pearson correlations:",
    ]
    for row in strongest_correlations.itertuples(index=False):
        lines.append(
            f"- {row.VariableA} vs {row.VariableB}: r={row.Coefficient:.3f}, p={row.PValue:.4f} ({row.Significance})."
        )
    lines.extend(
        [
            "",
            "Figure: `reports/figures/24_tournament_correlation_heatmap.png`",
            "Data: `outputs/statistical_correlation_tests.csv`",
            "",
            "## Regression Results",
            "",
            f"Goals per match changed by {goals_trend.Slope:.4f} per year, or {goals_trend.Slope * 10:.3f} goals per decade. The relationship has R-squared={goals_trend.RSquared:.3f} and p={goals_trend.PValue:.4f}, so the decline is statistically meaningful in this historical file.",
            f"African team count increased by {africa_trend.Slope:.4f} teams per year, or {africa_trend.Slope * 10:.2f} teams per decade. The trend has R-squared={africa_trend.RSquared:.3f} and p={africa_trend.PValue:.4f}.",
            "",
            "Data: `outputs/statistical_regression_tests.csv`",
            "",
            "## Hypothesis Tests",
            "",
            f"Host win-rate advantage: hosts won {host_win.GroupAValue:.1%} versus {host_win.GroupBValue:.1%} for non-hosts. Difference={host_win.Effect:.1%}, p={host_win.PValue:.4f}, effect size Cramer's V={host_win.EffectSize:.3f}.",
            f"Group vs knockout goals: group matches averaged {knockout.GroupAValue:.2f} goals and knockout matches averaged {knockout.GroupBValue:.2f}. Difference={knockout.Effect:.2f}, p={knockout.PValue:.4f}.",
            f"Modern era group vs knockout goals: modern group matches averaged {modern_knockout.GroupAValue:.2f}; modern knockout matches averaged {modern_knockout.GroupBValue:.2f}. Difference={modern_knockout.Effect:.2f}, p={modern_knockout.PValue:.4f}.",
            f"African team historical win rate: African teams won {african_win.GroupAValue:.1%} versus {african_win.GroupBValue:.1%} for non-African teams. Difference={african_win.Effect:.1%}, p={african_win.PValue:.4f}.",
            f"ML model lift over baseline: best model accuracy={model_lift.GroupAValue:.1%}, baseline accuracy={model_lift.GroupBValue:.1%}, paired McNemar p={model_lift.PValue:.4f}.",
            "",
            "Figure: `reports/figures/25_statistical_test_pvalues.png`",
            "Data: `outputs/statistical_hypothesis_tests.csv`",
            "",
            "## Probability Intervals",
            "",
            "The 2026 predictor uses Monte Carlo simulation. A simulated probability is an estimate, so the report includes Wilson 95% intervals.",
            "",
            "Top 2026 historical-scenario champion probability intervals:",
        ]
    )
    for row in probability_intervals.head(8).itertuples(index=False):
        lines.append(
            f"- {row.Team}: {row.ChampionProbability:.1%} estimated champion probability, 95% interval {row.ChampionProbabilityLower95:.1%}-{row.ChampionProbabilityUpper95:.1%}."
        )
    lines.extend(
        [
            "",
            "Figure: `reports/figures/26_2026_probability_intervals.png`",
            "Data: `outputs/worldcup_2026_probability_intervals.csv`",
            "",
            "## Interpretation Notes",
            "",
            "- Statistical significance does not automatically mean practical importance; effect sizes matter.",
            "- These tests use historical tournament data through 2014, so modern claims need updated 2018, 2022, and 2026 data.",
            "- Some tests have small sample sizes at the tournament level, especially era and representation tests.",
            "- The predictor's probability intervals capture Monte Carlo uncertainty, not missing-data uncertainty from outdated rosters or rankings.",
        ]
    )
    path = ROOT / "docs" / "statistical_significance_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export_sqlite(
    cups: pd.DataFrame,
    matches: pd.DataFrame,
    team_matches: pd.DataFrame,
    team_stats: pd.DataFrame,
    player_events: pd.DataFrame,
    cluster_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    predictions: pd.DataFrame,
    simulation: pd.DataFrame,
    portfolio_tables: dict[str, pd.DataFrame] | None = None,
) -> Path:
    db_path = PROCESSED_DIR / "fifa_worldcup.sqlite"
    with sqlite3.connect(db_path) as conn:
        cups.to_sql("world_cups_clean", conn, if_exists="replace", index=False)
        matches.drop(columns=["DatetimeParsed"], errors="ignore").to_sql(
            "matches_clean", conn, if_exists="replace", index=False
        )
        team_matches.to_sql("team_match_results", conn, if_exists="replace", index=False)
        team_stats.to_sql("team_stats", conn, if_exists="replace", index=False)
        player_events.to_sql("player_events", conn, if_exists="replace", index=False)
        cluster_df.to_sql("team_clusters", conn, if_exists="replace", index=False)
        metrics_df.to_sql("model_metrics", conn, if_exists="replace", index=False)
        predictions.to_sql("match_predictions", conn, if_exists="replace", index=False)
        simulation.to_sql("future_champion_simulation", conn, if_exists="replace", index=False)
        for table_name, table in (portfolio_tables or {}).items():
            table.to_sql(table_name, conn, if_exists="replace", index=False)
    return db_path


def write_sql_queries() -> Path:
    content = """-- Portfolio SQL questions for the FIFA World Cup project.
-- Run these against data/processed/fifa_worldcup.sqlite after running the Python pipeline.

-- 1. Which countries have the most titles?
SELECT Winner, COUNT(*) AS titles
FROM world_cups_clean
GROUP BY Winner
ORDER BY titles DESC, Winner;

-- 2. Does the even/odd year question reveal anything?
SELECT YearParity, COUNT(*) AS tournaments
FROM world_cups_clean
GROUP BY YearParity;

-- 3. Best teams by win rate, requiring a meaningful sample size.
SELECT Team, Matches, Wins, ROUND(WinRate, 3) AS win_rate,
       ROUND(GoalDifferencePerMatch, 3) AS goal_diff_per_match
FROM team_stats
WHERE Matches >= 20
ORDER BY WinRate DESC, GoalDifferencePerMatch DESC
LIMIT 15;

-- 4. Host-country performance by match.
SELECT IsHost, COUNT(*) AS team_match_rows,
       ROUND(AVG(Win), 3) AS win_rate,
       ROUND(AVG(Points), 3) AS points_per_match
FROM team_match_results
GROUP BY IsHost;

-- 5. Top player goal-event totals.
SELECT [Player Name] AS player_name,
       SUM(GoalEvents) AS goal_events,
       COUNT(DISTINCT MatchID) AS matches
FROM player_events
GROUP BY [Player Name]
HAVING goal_events > 0
ORDER BY goal_events DESC, matches ASC
LIMIT 20;

-- 6. Highest-scoring matches.
SELECT Year, Stage, [Home Team Name] AS home_team, [Away Team Name] AS away_team,
       [Home Team Goals] AS home_goals, [Away Team Goals] AS away_goals, TotalGoals
FROM matches_clean
ORDER BY TotalGoals DESC, Year
LIMIT 20;

-- 7. Simulation favorites from the historical-only Elo model.
SELECT Team, ROUND(ChampionProbability, 4) AS champion_probability, ROUND(SimulationElo, 1) AS simulation_elo
FROM future_champion_simulation
ORDER BY ChampionProbability DESC
LIMIT 15;

-- 8. Countries that overperformed pre-match Elo expectations.
SELECT Team, Matches, ROUND(PerformanceVsExpectation, 2) AS total_overperformance,
       ROUND(PerformancePerMatch, 3) AS overperformance_per_match
FROM overperformance_vs_elo_expectation
ORDER BY PerformanceVsExpectation DESC
LIMIT 15;

-- 9. Dynasty and contender archetypes.
SELECT Team, PortfolioArchetype, ROUND(DominanceIndex, 1) AS dominance_index,
       Titles, TopFourFinishes, Matches, ROUND(WinRate, 3) AS win_rate
FROM team_archetypes_dominance_index
ORDER BY DominanceIndex DESC
LIMIT 20;

-- 10. Biggest Elo upsets.
SELECT Year, StageFamily, Winner, Loser, ROUND(UpsetEloGap, 1) AS upset_elo_gap,
       ROUND(WinnerPreMatchProbability, 3) AS winner_probability
FROM biggest_elo_upsets
ORDER BY UpsetEloGap DESC
LIMIT 20;

-- 11. African team representation over time.
SELECT Year, AfricanTeams, QualifiedTeams, ROUND(AfricaShare, 3) AS africa_share, Teams
FROM african_representation
ORDER BY Year;

-- 12. Best African team performances.
SELECT Team, BestStageLabel, BestStageYear, Matches, Wins, ROUND(PointsPerMatch, 2) AS points_per_match
FROM african_team_performance
ORDER BY BestStageRank DESC, Wins DESC;

-- 13. Historical-only 2026 scenario favorites.
SELECT Team, Confederation, ROUND(ChampionProbability, 4) AS champion_probability,
       ROUND(QuarterFinalProbability, 4) AS quarter_final_probability
FROM worldcup_2026_historical_prediction
ORDER BY ChampionProbability DESC
LIMIT 20;

-- 14. Statistical hypothesis test summary.
SELECT Question, Test, ROUND(GroupAValue, 4) AS group_a_value,
       ROUND(GroupBValue, 4) AS group_b_value,
       ROUND(Effect, 4) AS effect,
       ROUND(PValue, 6) AS p_value,
       Significance
FROM statistical_hypothesis_tests
ORDER BY PValue;

-- 15. Regression trend summary.
SELECT Question, Predictor, Outcome, N, ROUND(Slope, 5) AS slope,
       ROUND(RSquared, 4) AS r_squared,
       ROUND(PValue, 6) AS p_value,
       Significance
FROM statistical_regression_tests
ORDER BY PValue;

-- 16. 2026 prediction intervals.
SELECT Team, ROUND(ChampionProbability, 4) AS champion_probability,
       ROUND(ChampionProbabilityLower95, 4) AS lower_95,
       ROUND(ChampionProbabilityUpper95, 4) AS upper_95
FROM worldcup_2026_probability_intervals
ORDER BY ChampionProbability DESC
LIMIT 15;
"""
    path = ROOT / "sql" / "portfolio_questions.sql"
    path.write_text(content, encoding="utf-8")
    return path


def write_research_questions() -> Path:
    content = """# Research Questions and Portfolio Expansion Ideas

These are the questions worth exploring as the project moves from strong starter analysis into a deeper data science portfolio piece.

## Questions We Can Answer With the Current Files

1. Which teams dominate by titles, win rate, goal differential, and consistency across eras?
2. Did scoring become more conservative over time, and does that differ between group and knockout stages?
3. Which teams are high-volume attackers versus efficient tournament teams?
4. Are host countries meaningfully more likely to win matches or finish in the top four?
5. Which World Cup eras had the biggest competitive imbalance?
6. How often do penalty shootouts decide knockout advancement, and has that increased?
7. Which players have the highest goal-event totals, and who scored at unusually high rates per match?
8. Does tournament expansion change total goals, average goals, and upset frequency?
9. Can historical strength features beat a naive baseline when predicting match outcomes?
10. Which teams cluster together as dynasties, contenders, spoilers, and occasional qualifiers?

## Questions That Need Enriched Data

1. Does player age affect scoring, cards, starts, or knockout success?
2. Does squad age balance matter more than star-player age?
3. Which countries overperform after adjusting for population, GDP, and football investment?
4. Do FIFA rankings, club market value, or confederation strength improve match prediction?
5. Do travel distance, climate, altitude, or continent-host effects shape results?
6. Can lineup continuity and manager tenure explain why some countries stay elite?
7. Are penalty shootout outcomes skill-based, experience-based, or mostly noise?
8. Can we forecast 2034, 2046, or 2074 under different growth scenarios?

## Portfolio Features To Build Next

1. Streamlit dashboard with tabs for EDA, SQL, ML, clustering, and simulation.
2. Player-age enrichment notebook once birth-date data is added.
3. Model card documenting features, leakage controls, validation strategy, and limitations.
4. PySpark/Databricks version after adding larger country, player, ranking, and economic tables.
5. Scenario simulator where users choose tournament teams and run Monte Carlo forecasts.
"""
    path = ROOT / "docs" / "research_questions.md"
    path.write_text(content, encoding="utf-8")
    return path


def write_executive_summary(
    data: dict[str, pd.DataFrame],
    team_stats: pd.DataFrame,
    stats_tests: dict[str, Any],
    cluster_metrics: dict[str, Any],
    model_metrics: dict[str, Any],
    simulation: pd.DataFrame,
    db_path: Path,
    figure_paths: list[Path],
) -> Path:
    cups = data["cups"]
    matches = data["matches"]
    players = data["players"]
    top_winners = cups["Winner"].value_counts().head(5)
    best_model = model_metrics["best_model"]
    top_sim = simulation.head(5)[["Team", "ChampionProbability"]]
    first_five_gpm = cups.nsmallest(5, "Year")["GoalsPerMatch"].mean()
    last_five_gpm = cups.nlargest(5, "Year")["GoalsPerMatch"].mean()

    lines = [
        "# FIFA World Cup Portfolio Analysis: Executive Summary",
        "",
        "## Data Readiness",
        f"- Tournaments: {len(cups):,} ({int(cups['Year'].min())}-{int(cups['Year'].max())}).",
        f"- Cleaned matches: {len(matches):,}; raw match rows included {int(matches['CleanedFromRows'].iloc[0]):,} rows with blanks/duplicates.",
        f"- Deduplicated player rows: {len(players):,}; no player age or date-of-birth fields are present in the current files.",
        f"- SQL database exported to `{db_path.relative_to(ROOT)}`.",
        "",
        "## Early Patterns",
        f"- Top title counts: {', '.join(f'{team} ({count})' for team, count in top_winners.items())}.",
        f"- Average goals per match moved from {first_five_gpm:.2f} in the first five tournaments to {last_five_gpm:.2f} in the five most recent tournaments in this dataset.",
        f"- Linear goals-per-match trend slope: {stats_tests['goals_per_match_linear_slope_per_decade']:.3f} goals per decade (R2={stats_tests['goals_per_match_linear_r2']:.3f}).",
        "- The even/odd-year question is a useful sanity check: every World Cup year in this historical file is even.",
        "",
        "## Modeling Starter Results",
        f"- Best first-pass match result model: `{best_model}` with {model_metrics['best_accuracy']:.1%} accuracy on 2010-2014 matches.",
        f"- Majority-class baseline accuracy on the same test period: {model_metrics['majority_baseline_accuracy']:.1%}.",
        f"- K-means team archetype silhouette score: {cluster_metrics['silhouette_score']:.3f}.",
        "",
        "## Simulation Snapshot",
        "- Historical-only Elo simulation top five champion probabilities:",
    ]
    for row in top_sim.itertuples(index=False):
        lines.append(f"  - {row.Team}: {row.ChampionProbability:.1%}")
    lines.extend(
        [
            "",
            "## Generated Figures",
        ]
    )
    for path in figure_paths:
        lines.append(f"- `{path.relative_to(ROOT)}`")
    lines.extend(
        [
            "",
            "## High-Value Next Questions",
            "- Add player birth dates so we can model whether age, position, and experience affect goals, cards, starts, and team performance.",
            "- Enrich country-level features such as population, GDP, FIFA ranking, confederation, club league strength, and player export volume to study why some countries dominate.",
            "- Upgrade match prediction from simple historical features to rolling Elo, FIFA ranking, squad value, injuries, and market/team composition when newer data is added.",
            "- Build a Databricks/PySpark version once the project has larger enriched tables; the current three CSVs are small enough that pandas is the right first tool.",
        ]
    )
    path = ROOT / "reports" / "executive_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_requirements() -> Path:
    content = """pandas>=2.2
numpy>=2.0
matplotlib>=3.9
seaborn>=0.13
scikit-learn>=1.7
scipy>=1.16
"""
    path = ROOT / "requirements.txt"
    path.write_text(content, encoding="utf-8")
    return path


def write_project_readme(model_metrics: dict[str, Any], simulation: pd.DataFrame) -> Path:
    top_sim = simulation.head(3)
    top_sim_text = ", ".join(
        f"{row.Team} ({row.ChampionProbability:.1%})" for row in top_sim.itertuples(index=False)
    )
    content = f"""# FIFA World Cup Data Science Portfolio Project

This project turns historical FIFA World Cup CSV files into a polished analytics and machine learning portfolio case study. It starts with clean exploratory data analysis, then adds supervised match-result prediction, unsupervised team archetype clustering, SQL analysis, and a simulation layer.

## What This Project Shows

- Data cleaning and validation on real-world messy CSV files.
- Executive-level visual storytelling with named, reproducible charts.
- SQL-ready analytics via a generated SQLite database.
- Supervised learning with time-aware train/test splitting.
- Unsupervised learning with K-means team archetypes and PCA visualization.
- A Monte Carlo simulation using historical Elo-style team strength.
- Clear documentation of what the current data can and cannot answer.

## Current Data

The workspace uses:

- `WorldCups.csv`: tournament-level outcomes, hosts, attendance, teams, goals.
- `WorldCupMatches.csv`: match-level scores, stages, locations, attendance, officials.
- `WorldCupPlayers.csv`: player lineups, shirt numbers, positions, coaches, match events.

Important limitation: the current player file does **not** include birth dates or ages, so player-age modeling requires an enrichment source.

## Quickstart

```bash
python src/worldcup_portfolio_pipeline.py
```

The pipeline creates:

- `reports/figures/`: named PNG charts.
- `reports/executive_summary.md`: high-level findings and caveats.
- `outputs/model_metrics.csv`: supervised model evaluation.
- `outputs/team_clusters.csv`: unsupervised cluster assignments.
- `outputs/simulated_future_champion_probabilities.csv`: historical-only simulation output.
- `data/processed/fifa_worldcup.sqlite`: SQL database.
- `sql/portfolio_questions.sql`: example SQL portfolio questions.
- `docs/research_questions.md`: next research questions and portfolio expansion ideas.
- `docs/analysis_walkthrough.md`: step-by-step order for reading the analysis.
- `docs/data_cleaning_journey.md`: documentation of the cleaning and preparation process.
- `docs/portfolio_questions_answered.md`: deeper portfolio questions answered with generated analysis.
- `docs/africa_and_2026_prediction.md`: African team analysis and historical-only 2026 scenario.
- `docs/statistical_significance_report.md`: formal tests, p-values, correlations, regressions, and probability intervals.

## First Modeling Results

The first-pass match-result model uses only information available before each match: rolling Elo, prior win rate, prior goal rates, experience, stage family, and host flags. The best initial model is `{model_metrics['best_model']}` with {model_metrics['best_accuracy']:.1%} accuracy on the 2010-2014 holdout period, compared with a {model_metrics['majority_baseline_accuracy']:.1%} majority-class baseline.

The simulation is intentionally framed as historical-only, not a betting model. In the neutral 32-team Monte Carlo setup, the top simulated favorites are: {top_sim_text}.

## Visuals Included

- Goals scored by tournament.
- Average goals per match over time.
- Most World Cup titles.
- Tournament attendance growth.
- Home-vs-away goal scatter plot.
- Best team win rates with minimum-match filter.
- Even/odd champion-year sanity check.
- Top player goal-event totals.
- K-means team archetype PCA map.
- Match prediction confusion matrix.
- Elo-based future champion simulation.
- Overperformance versus Elo expectation.
- Host advantage summary.
- Team dynasty and contender archetypes.
- Era competitiveness score.
- Player goal efficiency.
- Defense-first winning teams.
- Biggest historical Elo upsets.
- Group versus knockout scoring by era.
- African team representation.
- African team performance and key players.
- Historical-only 2026 expanded-format predictor.
- Tournament correlation heatmap.
- Statistical test p-value strength chart.
- 2026 prediction probability intervals.

## Roadmap

1. Add enriched player age data and test age-performance relationships.
2. Add country-level context: population, GDP, confederation, FIFA ranking, and squad market value.
3. Build a stronger prediction model with rolling features and tournament-aware validation.
4. Create a Streamlit dashboard for portfolio presentation.
5. Add a PySpark/Databricks notebook after enrichment increases the data volume and dimensionality.
6. Publish the project to `akabonge/fifaworldcup` with the cleaned outputs, visuals, and a polished narrative.
"""
    path = ROOT / "README.md"
    path.write_text(content, encoding="utf-8")
    return path


def write_gitignore() -> Path:
    content = """__pycache__/
.ipynb_checkpoints/
.venv/
*.pyc
.DS_Store
"""
    path = ROOT / ".gitignore"
    path.write_text(content, encoding="utf-8")
    return path


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    ensure_directories()
    data = load_and_clean_data()
    cups = data["cups"]
    matches = data["matches"]
    players = data["players"]
    team_matches = build_team_match_table(matches, cups)
    team_stats = build_team_stats(team_matches, cups)
    player_events = build_player_events(players, matches)

    figure_paths = create_eda_visuals(cups, matches, team_stats, player_events)
    cluster_df, cluster_metrics, cluster_figure = run_unsupervised_learning(team_stats)
    figure_paths.append(cluster_figure)
    feature_frame = build_temporal_features(matches, cups)
    metrics_df, predictions, model_metrics, model_figure = run_supervised_learning(feature_frame)
    figure_paths.append(model_figure)
    simulation, simulation_figure = simulate_future_tournament(
        feature_frame,
        team_stats,
        n_simulations=args.simulations,
        random_seed=args.random_seed,
    )
    figure_paths.append(simulation_figure)

    stats_tests = run_statistical_tests(cups, team_matches)
    portfolio_analyses, portfolio_figures, portfolio_report_path = run_portfolio_question_analyses(
        cups,
        matches,
        team_matches,
        team_stats,
        player_events,
        feature_frame,
        simulation,
        stats_tests,
    )
    figure_paths.extend(portfolio_figures)
    africa_2026_tables, africa_2026_figures, africa_2026_report_path = run_africa_and_2026_analyses(
        cups,
        team_matches,
        team_stats,
        player_events,
        feature_frame,
        n_simulations=args.simulations,
        random_seed=args.random_seed,
    )
    figure_paths.extend(africa_2026_figures)
    statistical_tables, statistical_figures, statistical_report_path = run_advanced_statistical_tests(
        cups,
        matches,
        team_matches,
        predictions,
        africa_2026_tables["worldcup_2026_historical_prediction"],
        args.simulations,
    )
    figure_paths.extend(statistical_figures)
    (OUTPUTS_DIR / "statistical_tests.json").write_text(
        json.dumps(stats_tests, indent=2),
        encoding="utf-8",
    )
    team_stats.to_csv(OUTPUTS_DIR / "team_stats.csv", index=False)
    team_matches.to_csv(OUTPUTS_DIR / "team_match_results.csv", index=False)
    player_events.to_csv(OUTPUTS_DIR / "player_events_enriched.csv", index=False)
    feature_frame.to_csv(OUTPUTS_DIR / "match_model_features.csv", index=False)

    db_path = export_sqlite(
        cups,
        matches,
        team_matches,
        team_stats,
        player_events,
        cluster_df,
        metrics_df,
        predictions,
        simulation,
        portfolio_tables={
            "overperformance_vs_elo_expectation": portfolio_analyses["overperformers"],
            "host_advantage_summary": portfolio_analyses["host_summary"],
            "team_archetypes_dominance_index": portfolio_analyses["archetypes"],
            "era_competitiveness": portfolio_analyses["era_competitiveness"],
            "player_goal_efficiency": portfolio_analyses["player_efficiency"],
            "defense_first_winners": portfolio_analyses["defense_first"],
            "biggest_elo_upsets": portfolio_analyses["upsets"],
            "knockout_vs_group_defense": portfolio_analyses["knockout_summary"],
            **africa_2026_tables,
            **statistical_tables,
        },
    )
    sql_path = write_sql_queries()
    research_questions_path = write_research_questions()
    requirements_path = write_requirements()
    gitignore_path = write_gitignore()
    readme_path = write_project_readme(model_metrics, simulation)
    summary_path = write_executive_summary(
        data,
        team_stats,
        stats_tests,
        cluster_metrics,
        model_metrics,
        simulation,
        db_path,
        figure_paths,
    )

    return {
        "figures": [str(path.relative_to(ROOT)) for path in figure_paths],
        "outputs": {
            "db": str(db_path.relative_to(ROOT)),
            "sql": str(sql_path.relative_to(ROOT)),
            "research_questions": str(research_questions_path.relative_to(ROOT)),
            "portfolio_questions_report": str(portfolio_report_path.relative_to(ROOT)),
            "africa_2026_report": str(africa_2026_report_path.relative_to(ROOT)),
            "statistical_significance_report": str(statistical_report_path.relative_to(ROOT)),
            "requirements": str(requirements_path.relative_to(ROOT)),
            "gitignore": str(gitignore_path.relative_to(ROOT)),
            "readme": str(readme_path.relative_to(ROOT)),
            "summary": str(summary_path.relative_to(ROOT)),
        },
        "model_metrics": model_metrics,
        "cluster_metrics": cluster_metrics,
        "simulation_top_5": simulation.head(5)[["Team", "ChampionProbability"]].to_dict(orient="records"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the FIFA World Cup portfolio analysis pipeline.")
    parser.add_argument("--simulations", type=int, default=5000, help="Monte Carlo tournament simulations.")
    parser.add_argument("--random-seed", type=int, default=42, help="Random seed for reproducibility.")
    return parser.parse_args()


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    result = run_pipeline(parse_args())
    print(json.dumps(result, indent=2))
