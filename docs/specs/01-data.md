# 01 Data fetching

## Goal
Download NBA regular-season player game logs for the five seasons from 21-22 to 25-26 and cache them locally.

## Requirements
- Use LeagueGameLog from nba_api (player level, Regular Season), one request per season
- Save one CSV per season in data/raw/; do not download it again if it already exists
- Leave an interval between requests and retry on failure; if retries still fail, exit with an error
- Keep every column the API returns and do not modify the raw data
- Read and write GAME_ID as a string; the leading zeros must not be lost
- Add data/ to .gitignore

## Required fields
- Identifiers: PLAYER_ID, PLAYER_NAME, TEAM_ID, TEAM_ABBREVIATION, GAME_ID, GAME_DATE
- Home/away and opponent: MATCHUP ("vs." is home, "@" is away)
- Win/loss: WL
- Player stats: MIN, PTS, FGM, FGA, FG3M, FG3A, FTM, FTA, REB, AST, TOV

## Acceptance criteria (written as pytest, checked for every season)
1. All required fields are present
2. 30 teams in total, 82 games per team, 1230 games league-wide
3. Every game has exactly 2 teams, one win and one loss, one home and one away. Exception: for the 10 neutral-site games below, the API gives both teams an "@" MATCHUP; both sides must be "@" and name each other as the opponent. The list must match the data exactly; one game more or one game fewer is a failure:
   - 2024-25: 0022400147, 0022400621, 0022400633, 0022401229, 0022401230
   - 2025-26: 0022500147, 0022500578, 0022500602, 0022501229, 0022501230
4. Each combination of PLAYER_ID and GAME_ID appears in only one row
5. Every row satisfies PTS = 2*FGM + FG3M + FTM
6. GAME_DATE can be parsed as a date and falls within that season's range
7. The second run makes no network requests

If any criterion fails, stop and report exactly which rows; do not change the tests or the data to make it pass.

## Do not
- Do not compute features, normalize, or split the dataset
- Do not delete, fill, or deduplicate any data
- Do not write an API or a web page
- Do not add dependencies beyond the requirements
- Do not commit to git automatically
