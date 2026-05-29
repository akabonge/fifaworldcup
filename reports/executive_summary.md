# FIFA World Cup Portfolio Analysis: Executive Summary

## Data Readiness
- Tournaments: 20 (1930-2014).
- Cleaned matches: 836; raw match rows included 4,572 rows with blanks/duplicates.
- Deduplicated player rows: 37,048; no player age or date-of-birth fields are present in the current files.
- SQL database exported to `data\processed\fifa_worldcup.sqlite`.

## Early Patterns
- Top title counts: Brazil (5), Italy (4), Germany (4), Uruguay (2), Argentina (2).
- Average goals per match moved from 4.41 in the first five tournaments to 2.48 in the five most recent tournaments in this dataset.
- Linear goals-per-match trend slope: -0.267 goals per decade (R2=0.614).
- The even/odd-year question is a useful sanity check: every World Cup year in this historical file is even.

## Modeling Starter Results
- Best first-pass match result model: `random_forest` with 46.1% accuracy on 2010-2014 matches.
- Majority-class baseline accuracy on the same test period: 39.8%.
- K-means team archetype silhouette score: 0.294.

## Simulation Snapshot
- Historical-only Elo simulation top five champion probabilities:
  - Germany: 32.6%
  - Netherlands: 17.3%
  - Brazil: 11.4%
  - Argentina: 10.8%
  - France: 4.3%

## Generated Figures
- `reports\figures\01_goals_scored_by_tournament.png`
- `reports\figures\02_average_goals_per_match_trend.png`
- `reports\figures\03_most_world_cup_titles.png`
- `reports\figures\04_tournament_attendance_growth.png`
- `reports\figures\05_home_vs_away_goal_scatter.png`
- `reports\figures\06_best_team_win_rates_min_20_matches.png`
- `reports\figures\07_even_odd_year_champion_check.png`
- `reports\figures\08_top_player_goal_events.png`
- `reports\figures\09_team_clusters_kmeans_pca.png`
- `reports\figures\10_match_prediction_confusion_matrix.png`
- `reports\figures\11_simulated_future_champion_probabilities.png`
- `reports\figures\12_overperformance_vs_elo_expectation.png`
- `reports\figures\13_host_advantage_summary.png`
- `reports\figures\14_team_archetypes_dominance_index.png`
- `reports\figures\15_era_competitiveness_score.png`
- `reports\figures\16_player_goal_efficiency.png`
- `reports\figures\17_defense_first_winners.png`
- `reports\figures\18_biggest_elo_upsets.png`
- `reports\figures\19_knockout_vs_group_goals_by_era.png`
- `reports\figures\20_african_team_representation.png`
- `reports\figures\21_african_team_performance.png`
- `reports\figures\22_key_african_players.png`
- `reports\figures\23_worldcup_2026_historical_prediction.png`
- `reports\figures\24_tournament_correlation_heatmap.png`
- `reports\figures\25_statistical_test_pvalues.png`
- `reports\figures\26_2026_probability_intervals.png`

## High-Value Next Questions
- Add player birth dates so we can model whether age, position, and experience affect goals, cards, starts, and team performance.
- Enrich country-level features such as population, GDP, FIFA ranking, confederation, club league strength, and player export volume to study why some countries dominate.
- Upgrade match prediction from simple historical features to rolling Elo, FIFA ranking, squad value, injuries, and market/team composition when newer data is added.
- Build a Databricks/PySpark version once the project has larger enriched tables; the current three CSVs are small enough that pandas is the right first tool.
