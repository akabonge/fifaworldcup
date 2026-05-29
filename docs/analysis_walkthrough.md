# Analysis Walkthrough

Use this file when you want to review the project slowly, in order, like a portfolio story.

## 1. Start With The Executive Summary

Open `reports/executive_summary.md`.

This gives the high-level findings:

- 20 tournaments from 1930 to 2014.
- 836 cleaned matches after removing blank and duplicate rows.
- Brazil leads with 5 titles.
- Goals per match declined over the historical period.
- Player age analysis needs enriched birth-date data.

## 2. Review The Visuals In Order

Open the PNG files in `reports/figures/`.

Suggested order:

1. `01_goals_scored_by_tournament.png`
2. `02_average_goals_per_match_trend.png`
3. `03_most_world_cup_titles.png`
4. `04_tournament_attendance_growth.png`
5. `05_home_vs_away_goal_scatter.png`
6. `06_best_team_win_rates_min_20_matches.png`
7. `07_even_odd_year_champion_check.png`
8. `08_top_player_goal_events.png`
9. `09_team_clusters_kmeans_pca.png`
10. `10_match_prediction_confusion_matrix.png`
11. `11_simulated_future_champion_probabilities.png`
12. `12_overperformance_vs_elo_expectation.png`
13. `13_host_advantage_summary.png`
14. `14_team_archetypes_dominance_index.png`
15. `15_era_competitiveness_score.png`
16. `16_player_goal_efficiency.png`
17. `17_defense_first_winners.png`
18. `18_biggest_elo_upsets.png`
19. `19_knockout_vs_group_goals_by_era.png`
20. `20_african_team_representation.png`
21. `21_african_team_performance.png`
22. `22_key_african_players.png`
23. `23_worldcup_2026_historical_prediction.png`
24. `24_tournament_correlation_heatmap.png`
25. `25_statistical_test_pvalues.png`
26. `26_2026_probability_intervals.png`

These are numbered so the story moves from simple EDA to machine learning and simulation.

## 3. Look At The Clean Tables

Open the CSV files in `outputs/`.

Best first tables to inspect:

- `team_stats.csv`: country-level wins, losses, goals, win rate, titles.
- `player_events_enriched.csv`: player match events joined to match context.
- `model_metrics.csv`: baseline versus ML model performance.
- `team_clusters.csv`: unsupervised team archetype clusters.
- `simulated_future_champion_probabilities.csv`: simulation output.
- `statistical_hypothesis_tests.csv`: p-values, test statistics, and effect sizes.
- `statistical_regression_tests.csv`: slopes, R-squared values, and regression p-values.
- `statistical_correlation_tests.csv`: Pearson and Spearman coefficients.
- `worldcup_2026_probability_intervals.csv`: simulated probabilities with 95% intervals.

## 4. Run SQL Questions

Use `data/processed/fifa_worldcup.sqlite` with the queries in `sql/portfolio_questions.sql`.

Good first SQL questions:

- Which teams have the most titles?
- Which teams have the highest win rate with at least 20 matches?
- Do host teams perform better?
- Who has the most player goal events?
- What are the highest-scoring matches?

## 5. Run The Whole Pipeline Again

From the project folder:

```bash
python src/worldcup_portfolio_pipeline.py
```

This rebuilds the charts, outputs, SQLite database, README summary numbers, and simulation.

## Current Interesting Answers

For formal statistical testing, open `docs/statistical_significance_report.md`.

### Player With The Most World Cup Match Wins

Using actual appearances, defined as starters plus players subbed in:

- Ronaldo: 18 appearance wins.
- Klose: 18 appearance wins.
- Cafu: 17 appearance wins.
- Lahm: 16 appearance wins.
- Schweinsteiger: 16 appearance wins.

If counting every match-squad row in the source file, Ronaldo leads with 24 listed match wins, but that is a looser definition because the file includes non-starters.

### Countries With The Least World Cup Match Wins

Several countries have 0 wins in the current dataset.

Among teams with at least 5 matches:

- Honduras: 9 matches, 0 wins.
- Bolivia: 6 matches, 0 wins.
- El Salvador: 6 matches, 0 wins.
- New Zealand: 6 matches, 0 wins.

If counting every team, Dutch East Indies has 1 match and 0 wins.

### Correlations Worth Talking About

Correlation with tournament year:

- Goals per match: -0.78, meaning scoring per match declined over time in this dataset.
- Attendance: 0.95, meaning total attendance grew strongly over time.
- Matches played: 0.97, mostly because tournament size expanded.
- Qualified teams: 0.90, also reflecting tournament expansion.

These correlations are strong portfolio talking points, but they need interpretation. For example, attendance growth is partly caused by tournament expansion, not just popularity.

## Next Analyses To Build

1. Host advantage model: compare host win rate, goals, and top-four finishes.
2. Upset analysis: use Elo differences to identify surprising wins.
3. Era analysis: split tournaments into early, expansion, and modern eras.
4. Player goal efficiency: goals per appearance for players with enough matches.
5. Knockout pressure: compare cards, goals, extra time, and penalties by stage.
6. Country dominance index: combine titles, finals, top-four finishes, win rate, and goal differential.
7. Player age analysis after enriching birth dates.
8. Streamlit dashboard so the project becomes interactive.
