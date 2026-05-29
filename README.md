# FIFA World Cup Data Science Portfolio Project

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

The first-pass match-result model uses only information available before each match: rolling Elo, prior win rate, prior goal rates, experience, stage family, and host flags. The best initial model is `random_forest` with 46.1% accuracy on the 2010-2014 holdout period, compared with a 39.8% majority-class baseline.

The simulation is intentionally framed as historical-only, not a betting model. In the neutral 32-team Monte Carlo setup, the top simulated favorites are: Germany (32.6%), Netherlands (17.3%), Brazil (11.4%).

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
