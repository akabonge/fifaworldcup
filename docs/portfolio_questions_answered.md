# Portfolio Questions Answered

This report answers the next layer of portfolio questions using reproducible analysis from `src/worldcup_portfolio_pipeline.py`. Each answer is backed by a CSV output in `outputs/` and a numbered figure in `reports/figures/`.

## 1. Which Countries Overperform Relative To History?

Definition: for each match, a rolling Elo-style rating estimates the expected score before kickoff. A team overperforms when actual score minus expected score is positive.

Top overperformers by total performance above expectation:
- Argentina: 4.86 above expected score across 77 matches.
- Germany: 4.65 above expected score across 106 matches.
- Netherlands: 3.95 above expected score across 50 matches.
- Mexico: 2.34 above expected score across 53 matches.
- Spain: 2.29 above expected score across 59 matches.
- Belgium: 2.05 above expected score across 41 matches.
- Brazil: 1.85 above expected score across 104 matches.
- Portugal: 1.70 above expected score across 26 matches.

Figure: `reports/figures/12_overperformance_vs_elo_expectation.png`
Data: `outputs/overperformance_vs_elo_expectation.csv`

## 2. Do Host Countries Have A Measurable Advantage?

Host teams won 67.3% of their team-match rows and averaged 2.14 points per match.
Non-host teams won 38.5% and averaged 1.35 points per match.
The chi-square test p-value for host status versus match win is 0.0000.

Interpretation: host teams show a meaningful advantage in this historical dataset, but the sample is smaller than the non-host sample and includes unusually strong host nations.

Figure: `reports/figures/13_host_advantage_summary.png`
Data: `outputs/host_advantage_summary.csv`

## 3. Which Teams Are Dynasties Versus Occasional Contenders?

Definition: the dominance index combines titles, top-four finishes, win rate, points per match, and goal difference per match.

Top dominance-index teams:
- Brazil: Dynasty, dominance index 96.9.
- Germany: Dynasty, dominance index 91.8.
- Italy: Dynasty, dominance index 78.5.
- Argentina: Perennial contender, dominance index 63.4.
- Uruguay: Perennial contender, dominance index 54.1.
- France: Perennial contender, dominance index 53.2.
- Netherlands: Perennial contender, dominance index 50.3.
- Spain: Perennial contender, dominance index 48.4.
- England: Competitive regular, dominance index 44.7.
- Portugal: Competitive regular, dominance index 43.8.

Figure: `reports/figures/14_team_archetypes_dominance_index.png`
Data: `outputs/team_archetypes_dominance_index.csv`

## 4. Which World Cup Era Was Most Competitive?

Definition: competitiveness combines close-game rate, draw rate, winner diversity, top-four diversity, and lower average goal difference.

The top era by this composite score is 1982-1994 Expansion era, with a competitiveness score of 4.99.

Era ranking:
- 1982-1994 Expansion era: score 4.99, close-game rate 66.8%, average goal difference 1.35.
- 1998-2014 Modern 32-team era: score 3.92, close-game rate 66.6%, average goal difference 1.33.
- 1958-1978 Classic era: score 3.33, close-game rate 57.5%, average goal difference 1.55.
- 1930-1954 Early formation: score 0.00, close-game rate 40.6%, average goal difference 2.38.

Figure: `reports/figures/15_era_competitiveness_score.png`
Data: `outputs/era_competitiveness.csv`

## 5. Which Players Were Most Efficient?

Definition: player goal efficiency is goal events per actual appearance, where an appearance means a starter or a player subbed in. A minimum of 5 appearances and 3 goal events is required.

Top efficient scorers:
- Sandor KOCSIS: 2.20 goals per appearance, 11 goal events in 5 appearances.
- Just FONTAINE: 2.17 goals per appearance, 13 goal events in 6 appearances.
- LEONIDAS: 1.60 goals per appearance, 8 goal events in 5 appearances.
- EUSEBIO (Eusebio da Silva Ferreira): 1.50 goals per appearance, 9 goal events in 6 appearances.
- ADEMIR: 1.33 goals per appearance, 8 goal events in 6 appearances.
- Erich PROBST: 1.20 goals per appearance, 6 goal events in 5 appearances.
- Gyorgy SAROSI: 1.20 goals per appearance, 6 goal events in 5 appearances.
- Max MORLOCK: 1.20 goals per appearance, 6 goal events in 5 appearances.
- Oldrich NEJEDLY: 1.17 goals per appearance, 7 goal events in 6 appearances.
- Oscar MIGUEZ: 1.14 goals per appearance, 8 goal events in 7 appearances.

Figure: `reports/figures/16_player_goal_efficiency.png`
Data: `outputs/player_goal_efficiency.csv`

## 6. Which Teams Win Despite Scoring Less?

Definition: a simple regression estimates expected points per match from goals for per match. Teams with positive residuals earn more points than their scoring volume predicts.

Top teams by points residual versus scoring volume:
- Italy: 1.87 points per match, 1.54 goals for per match, residual 0.41.
- Brazil: 2.23 points per match, 2.12 goals for per match, residual 0.34.
- Argentina: 1.91 points per match, 1.70 goals for per match, residual 0.33.
- England: 1.53 points per match, 1.27 goals for per match, residual 0.27.
- Netherlands: 1.86 points per match, 1.72 goals for per match, residual 0.27.
- Germany: 2.13 points per match, 2.11 goals for per match, residual 0.25.
- Poland: 1.61 points per match, 1.42 goals for per match, residual 0.24.
- Spain: 1.68 points per match, 1.56 goals for per match, residual 0.20.
- Portugal: 1.73 points per match, 1.65 goals for per match, residual 0.19.
- Paraguay: 1.22 points per match, 1.11 goals for per match, residual 0.08.

Figure: `reports/figures/17_defense_first_winners.png`
Data: `outputs/defense_first_winners.csv`

## 7. Which Matches Were The Biggest Upsets?

Definition: an upset is a win by the team with the lower pre-match Elo rating. Upset size is the winner's pre-match Elo disadvantage.

Biggest upset: 1994 Bulgaria over Argentina, with the winner starting 393.4 Elo points behind.

Top upsets:
- 1994 Bulgaria over Argentina: 393.4 Elo gap, pre-match win probability 9.4%.
- 1998 Norway over Brazil: 376.1 Elo gap, pre-match win probability 10.3%.
- 2002 Korea Republic over Italy: 359.3 Elo gap, pre-match win probability 11.2%.
- 1994 Bulgaria over Germany: 346.4 Elo gap, pre-match win probability 12.0%.
- 2010 Serbia over Germany: 329.9 Elo gap, pre-match win probability 13.0%.
- 2002 Senegal over France: 318.8 Elo gap, pre-match win probability 13.8%.
- 2002 Korea Republic over Poland: 311.1 Elo gap, pre-match win probability 14.3%.
- 2010 Slovakia over Italy: 304.8 Elo gap, pre-match win probability 14.7%.
- 1974 German DR over Germany: 303.6 Elo gap, pre-match win probability 14.8%.
- 1982 Belgium over Argentina: 288.2 Elo gap, pre-match win probability 16.0%.

Figure: `reports/figures/18_biggest_elo_upsets.png`
Data: `outputs/biggest_elo_upsets.csv`

## 8. Do Knockout Games Become More Defensive?

Group matches averaged 2.72 goals. Knockout matches averaged 3.21 goals.
The knockout-minus-group difference is 0.50 goals per match, with a Welch t-test p-value of 0.0026.

Interpretation: overall, this dataset does not support the simple claim that knockout matches are always more defensive. Early-era knockout games were high scoring, while the modern 32-team era shows lower knockout scoring than group scoring.

Figure: `reports/figures/19_knockout_vs_group_goals_by_era.png`
Data: `outputs/knockout_vs_group_defense.csv`

## 9. Which Teams Are Most Likely To Win A Future Simulated Tournament?

Definition: the simulation uses historical-only Elo strength from this dataset, shrunk toward average, in a neutral 32-team tournament. This is not a modern prediction because the dataset ends in 2014.

Top simulated champion probabilities:
- Germany: 32.6%.
- Netherlands: 17.3%.
- Brazil: 11.4%.
- Argentina: 10.8%.
- France: 4.3%.
- Spain: 3.9%.
- Italy: 2.9%.
- Portugal: 2.1%.
- England: 1.4%.
- Soviet Union: 1.2%.

Figure: `reports/figures/11_simulated_future_champion_probabilities.png`
Data: `outputs/simulated_future_champion_probabilities.csv`

## 10. What Changes After Enrichment?

The current files support strong historical analysis, but they do not contain player age, FIFA rankings, GDP, population, squad value, club strength, injuries, or minutes played.

After enrichment, the project can answer deeper causal and predictive questions:

- Player age: test whether prime-age squads score more, concede less, or advance farther.
- FIFA rankings: improve match prediction with pre-tournament team strength.
- GDP and population: identify countries that overperform relative to national resources.
- Squad value: compare market talent against actual tournament outcomes.
- Confederation and travel: test whether geography, climate, and host continent shape performance.

This is the next big portfolio upgrade: moving from historical event analysis to explanatory sports analytics.
