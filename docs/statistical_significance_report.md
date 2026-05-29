# Statistical Significance Report

This report adds formal statistical tests to the World Cup portfolio project. The goal is not just to report p-values, but to connect each test to a clear football question and include effect size where practical.

## Methods Used

- Pearson and Spearman correlation coefficients for tournament-level relationships.
- Simple linear regression with slope, R-squared, and p-value for trends over time.
- Two-proportion z-tests for win-rate comparisons.
- Chi-square tests and Cramer's V for categorical association.
- Welch t-tests for comparing means without assuming equal variance.
- Mann-Whitney U as a non-parametric backup for group versus knockout goals.
- Exact McNemar test for paired model-versus-baseline correctness.
- Wilson 95% intervals for simulated 2026 champion probabilities.

## Correlation Results

Strongest tournament-level Pearson correlations:
- Year vs MatchesPlayed: r=0.972, p=0.0000 (statistically significant at 0.1%).
- Year vs Attendance: r=0.953, p=0.0000 (statistically significant at 0.1%).
- Year vs QualifiedTeams: r=0.896, p=0.0000 (statistically significant at 0.1%).
- Year vs GoalsScored: r=0.830, p=0.0000 (statistically significant at 0.1%).
- Year vs GoalsPerMatch: r=-0.784, p=0.0000 (statistically significant at 0.1%).
- QualifiedTeams vs GoalsPerMatch: r=-0.610, p=0.0043 (statistically significant at 1%).

Figure: `reports/figures/24_tournament_correlation_heatmap.png`
Data: `outputs/statistical_correlation_tests.csv`

## Regression Results

Goals per match changed by -0.0267 per year, or -0.267 goals per decade. The relationship has R-squared=0.614 and p=0.0000, so the decline is statistically meaningful in this historical file.
African team count increased by 0.0721 teams per year, or 0.72 teams per decade. The trend has R-squared=0.761 and p=0.0000.

Data: `outputs/statistical_regression_tests.csv`

## Hypothesis Tests

Host win-rate advantage: hosts won 67.3% versus 38.5% for non-hosts. Difference=28.8%, p=0.0000, effect size Cramer's V=0.145.
Group vs knockout goals: group matches averaged 2.72 goals and knockout matches averaged 3.21. Difference=0.50, p=0.0026.
Modern era group vs knockout goals: modern group matches averaged 2.54; modern knockout matches averaged 2.31. Difference=-0.23, p=0.2538.
African team historical win rate: African teams won 20.5% versus 42.1% for non-African teams. Difference=-21.6%, p=0.0000.
ML model lift over baseline: best model accuracy=46.1%, baseline accuracy=39.8%, paired McNemar p=0.3891.

Figure: `reports/figures/25_statistical_test_pvalues.png`
Data: `outputs/statistical_hypothesis_tests.csv`

## Probability Intervals

The 2026 predictor uses Monte Carlo simulation. A simulated probability is an estimate, so the report includes Wilson 95% intervals.

Top 2026 historical-scenario champion probability intervals:
- Germany: 36.2% estimated champion probability, 95% interval 34.9%-37.6%.
- Netherlands: 15.8% estimated champion probability, 95% interval 14.8%-16.8%.
- Brazil: 13.5% estimated champion probability, 95% interval 12.5%-14.4%.
- Argentina: 10.3% estimated champion probability, 95% interval 9.5%-11.2%.
- France: 4.5% estimated champion probability, 95% interval 4.0%-5.1%.
- Italy: 3.3% estimated champion probability, 95% interval 2.8%-3.8%.
- Spain: 3.2% estimated champion probability, 95% interval 2.8%-3.7%.
- Portugal: 1.6% estimated champion probability, 95% interval 1.3%-2.0%.

Figure: `reports/figures/26_2026_probability_intervals.png`
Data: `outputs/worldcup_2026_probability_intervals.csv`

## Interpretation Notes

- Statistical significance does not automatically mean practical importance; effect sizes matter.
- These tests use historical tournament data through 2014, so modern claims need updated 2018, 2022, and 2026 data.
- Some tests have small sample sizes at the tournament level, especially era and representation tests.
- The predictor's probability intervals capture Monte Carlo uncertainty, not missing-data uncertainty from outdated rosters or rankings.
