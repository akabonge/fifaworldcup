-- Portfolio SQL questions for the FIFA World Cup project.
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
