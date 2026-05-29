# Data Cleaning Journey

This project started with three World Cup CSV files that looked simple at first:

- `WorldCups.csv`: tournament-level results.
- `WorldCupMatches.csv`: match-level results.
- `WorldCupPlayers.csv`: player lineups and events.

The real work began when we inspected the shape and quality of each file. The most important lesson from this phase is that the data science did not start with machine learning. It started with making the data trustworthy enough that the analysis, visuals, SQL, and models could mean something.

## The Raw Data Problem

The biggest surprise was in `WorldCupMatches.csv`.

The file had `4,572` raw rows, but only `836` usable match rows after removing blank rows and duplicate rows. That mattered a lot. If we built visuals or models directly from the raw file, the project would have counted thousands of empty or repeated rows as real football history.

So the first major cleaning step was:

1. Drop rows with missing `Year` and `MatchID`.
2. Remove duplicate match rows.
3. Preserve the cleaned match table as the foundation for later analysis.

## Standardizing Team Names

The team names also needed cleaning. Some countries appeared in older historical forms, alternate naming conventions, or corrupted strings.

Examples:

- `Germany FR` and `FR Germany` were standardized to `Germany`.
- `IR Iran` was standardized to `Iran`.
- `rn">Bosnia and Herzegovina` was cleaned to `Bosnia and Herzegovina`.
- `rn">Republic of Ireland` was cleaned to `Republic of Ireland`.
- `rn">Trinidad and Tobago` was cleaned to `Trinidad and Tobago`.

This step was important because team-level analysis depends on consistent labels. Without standardization, Germany's history would be split across multiple team names, and the win-rate, title, and simulation outputs would be less reliable.

## Fixing Attendance Values

The attendance column in `WorldCups.csv` was stored as text with periods used as thousands separators.

Example:

```text
1.045.246
```

That needed to become a real numeric value:

```text
1045246
```

Once cleaned, attendance could be used for trend analysis and visualizations like tournament attendance growth over time.

## Parsing Match Results

The match file included regulation score columns, but some knockout matches were decided by extra time or penalties. To make match-level modeling possible, we created clear result fields:

- `GoalResult`: home win, draw, or away win based on the score.
- `WinnerTeam`: the actual advancing or winning team when penalties or extra time applied.
- `WinnerSide`: whether the home side, away side, or neither won.

This helped the project distinguish between a score draw and a knockout match where one team advanced on penalties.

## Building A Team-Match Table

Raw match data has one row per match. For team analytics, that is not enough.

We transformed each match into two team-level rows:

- One row for the home team.
- One row for the away team.

That created `team_match_results.csv`, where every country has its own match record with:

- goals for,
- goals against,
- goal difference,
- win/draw/loss,
- points,
- stage,
- opponent,
- host flag.

This table powers the team rankings, win rates, SQL questions, and future modeling.

## Working With Player Events

`WorldCupPlayers.csv` had useful player information, but it also had limitations.

The useful parts:

- player name,
- team initials,
- coach,
- lineup status,
- shirt number,
- position,
- event strings.

The difficult part was that player events were compressed into short codes.

Examples:

```text
G43' G87'
Y85' W88'
I62'
```

These needed to be parsed into usable features:

- goal events,
- own goal events,
- yellow cards,
- red cards,
- substitutions in,
- substitutions out.

That produced the enriched player table used for player scoring and appearance questions.

## What We Could Not Answer Yet

One question we wanted to answer was whether player age affects World Cup performance.

The current player file does not include:

- player birth date,
- player age,
- club,
- market value,
- minutes played.

So we documented this as a data limitation instead of pretending the dataset could answer it. To do age-performance analysis properly, we need an enriched player dataset with birth dates or age by tournament.

## Modeling Preparation

After cleaning, we created a modeling feature table using only information that would have been known before each match.

Features included:

- rolling Elo-style team strength,
- previous match experience,
- previous win rate,
- prior goals for per match,
- prior goals against per match,
- stage family,
- host-team flag.

This was important because using future information would create data leakage and make the model look smarter than it really is.

## Final Clean Outputs

The cleaning process produced several reusable assets:

- `outputs/team_stats.csv`
- `outputs/team_match_results.csv`
- `outputs/player_events_enriched.csv`
- `outputs/match_model_features.csv`
- `data/processed/fifa_worldcup.sqlite`

These files make the project easier to analyze with Python, SQL, dashboards, and future machine learning experiments.

## Why This Matters

This cleaning process is the backbone of the portfolio project.

The project is not just a set of graphs. It shows a realistic data science workflow:

1. Inspect the raw data.
2. Find quality issues.
3. Clean and standardize key fields.
4. Build analysis-ready tables.
5. Document limitations honestly.
6. Create visuals, SQL outputs, models, and simulations from trusted data.

That is the difference between a basic notebook and a serious data science project.
