# African Teams and 2026 Historical Predictor

This report adds an Africa-focused analysis and a historical-only 2026 World Cup scenario. The current CSV data ends in 2014, so this report is honest about what the dataset can and cannot know.

External format context: FIFA's 2026 tournament format has 48 teams, 12 groups of four, a Round of 32, and the top two teams plus eight best third-place teams advancing from the group stage. FIFA's allocation gives CAF nine direct slots plus one play-off tournament place.

Source URLs: `https://gpcustomersupportfwc2026.tickets.fifa.com/hc/en-gb/articles/28784798873117-9-What-is-the-format-for-the-FIFA-World-Cup-2026-tournament` and `https://inside.fifa.com/organisation/media-releases/bureau-of-the-council-recommends-slot-allocation-for-the-2026-fifa-wor-2878254`.

Important caveat: the current dataset misses the 2018 and 2022 World Cups. That means it does not include Morocco's 2022 semifinal run, which is the real current high-water mark for African men's World Cup performance.

## Are African Teams More Or Less Present?

In the dataset's latest tournament, 2014, there were 5 African teams out of 32 qualified teams (15.6%).
The highest African representation in this dataset was 6 teams in 2010.

The long-run story is growth: African representation moves from rare early appearances to a regular multi-team presence in the modern 32-team era. The 2026 format should increase representation further because CAF has nine direct slots plus one play-off path.

Figure: `reports/figures/20_african_team_representation.png`
Data: `outputs/african_team_representation_by_year.csv`

## How Far Have African Teams Come In This Dataset?

Best African team performances in the current files:
- Ghana: best stage Quarter-finals in 2010, 4 total wins, 1.17 points per match.
- Cameroon: best stage Quarter-finals in 1990, 4 total wins, 0.83 points per match.
- Senegal: best stage Quarter-finals in 2002, 2 total wins, 1.60 points per match.
- Nigeria: best stage Round of 16 / Play-off in 1994, 5 total wins, 1.00 points per match.
- Algeria: best stage Round of 16 / Play-off in 2014, 3 total wins, 0.92 points per match.
- Morocco: best stage Round of 16 / Play-off in 1986, 2 total wins, 0.77 points per match.
- Cote d'Ivoire: best stage Group stage in 2006, 3 total wins, 1.11 points per match.
- South Africa: best stage Group stage in 1998, 2 total wins, 1.11 points per match.
- Tunisia: best stage Group stage in 1978, 1 total wins, 0.58 points per match.
- Angola: best stage Group stage in 2006, 0 total wins, 0.67 points per match.

Dataset-only answer: Cameroon, Senegal, and Ghana are the major high-water marks because each reached the quarter-finals by 2014. With 2022 data added, Morocco would become the clear African peak because of its semifinal run.

Figure: `reports/figures/21_african_team_performance.png`
Data: `outputs/african_team_performance.csv`

## Key African Players

The player table has event strings, not full minutes or advanced player metrics. So key players here are identified by World Cup goal events, appearances, and match wins within the dataset.

Top African players by goal events:
- Roger MILLA: 5 goal events, 9 appearances, teams: Cameroon.
- A. GYAN: 5 goal events, 8 appearances, teams: Ghana.
- BOUBA DIOP: 3 goal events, 5 appearances, teams: Senegal.
- KALOU: 2 goal events, 8 appearances, teams: Cote d'Ivoire.
- MUNTARI: 2 goal events, 9 appearances, teams: Ghana.
- DROGBA: 2 goal events, 8 appearances, teams: Cote d'Ivoire.
- A. AYEW: 2 goal events, 7 appearances, teams: Ghana.
- DINDANE: 2 goal events, 6 appearances, teams: Cote d'Ivoire.
- GERVINHO: 2 goal events, 6 appearances, teams: Cote d'Ivoire.
- UCHE: 2 goal events, 6 appearances, teams: Nigeria.
- Salah ASSAD: 2 goal events, 5 appearances, teams: Algeria.
- AMOKACHI: 2 goal events, 4 appearances, teams: Nigeria.

Figure: `reports/figures/22_key_african_players.png`
Data: `outputs/key_african_players.csv`

## What Does The Historical-Only Predictor Say About 2026?

The predictor uses this project's historical Elo-style strength scores and simulates the official 2026 structure: 48 teams, 12 groups of four, Round of 32, and knockout rounds. It does not use live qualifiers, modern rosters, FIFA rankings, injuries, or 2018/2022 performance.

Historical-only 2026 scenario favorites:
- Germany: champion probability 36.2%, quarter-final probability 71.8%.
- Netherlands: champion probability 15.8%, quarter-final probability 57.3%.
- Brazil: champion probability 13.5%, quarter-final probability 54.7%.
- Argentina: champion probability 10.3%, quarter-final probability 50.0%.
- France: champion probability 4.5%, quarter-final probability 37.4%.
- Italy: champion probability 3.3%, quarter-final probability 35.4%.
- Spain: champion probability 3.2%, quarter-final probability 34.7%.
- Portugal: champion probability 1.6%, quarter-final probability 25.4%.
- England: champion probability 1.3%, quarter-final probability 23.6%.
- Sweden: champion probability 0.9%, quarter-final probability 22.3%.
- Belgium: champion probability 0.7%, quarter-final probability 18.2%.
- Turkey: champion probability 0.7%, quarter-final probability 18.4%.

Top African teams in the 2026 historical scenario:
- Senegal: champion probability 0.5%, Round of 32 probability 73.8%, quarter-final probability 14.9%.
- Cote d'Ivoire: champion probability 0.2%, Round of 32 probability 59.0%, quarter-final probability 9.1%.
- Ghana: champion probability 0.1%, Round of 32 probability 63.5%, quarter-final probability 10.3%.
- South Africa: champion probability 0.1%, Round of 32 probability 62.0%, quarter-final probability 9.7%.
- Angola: champion probability 0.1%, Round of 32 probability 58.7%, quarter-final probability 8.7%.
- Morocco: champion probability 0.1%, Round of 32 probability 56.3%, quarter-final probability 7.2%.
- Nigeria: champion probability 0.1%, Round of 32 probability 50.5%, quarter-final probability 5.9%.
- Algeria: champion probability 0.1%, Round of 32 probability 50.1%, quarter-final probability 5.1%.
- Egypt: champion probability 0.1%, Round of 32 probability 55.5%, quarter-final probability 7.6%.

Scenario African field selected by historical strength:
- Senegal: CAF historical slot, strength 1539.1.
- Ghana: CAF historical slot, strength 1494.5.
- South Africa: CAF historical slot, strength 1492.7.
- Cote d'Ivoire: CAF historical slot, strength 1483.1.
- Angola: CAF historical slot, strength 1478.4.
- Morocco: CAF historical slot, strength 1468.3.
- Egypt: CAF historical slot, strength 1467.0.
- Algeria: CAF historical slot, strength 1448.0.
- Nigeria: CAF historical slot, strength 1446.3.

Figure: `reports/figures/23_worldcup_2026_historical_prediction.png`
Data: `outputs/worldcup_2026_historical_prediction.csv`
Field: `outputs/worldcup_2026_historical_field.csv`

## What Enrichment Would Change

To make the Africa and 2026 analysis stronger, the next data additions should be:

- 2018 and 2022 World Cup matches and players.
- 2026 qualified teams and actual draw.
- FIFA rankings before each tournament.
- Player ages, clubs, minutes, and market values.
- Country-level GDP, population, football investment, and confederation strength.

That would let the project move from historical pattern recognition to a modern forecast with stronger explanatory power.
