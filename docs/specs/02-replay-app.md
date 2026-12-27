# 02 Season replay app

## Goal
A FastAPI app with one web page that replays the 2025-26 test season: pick a date and compare predictions with actual points.

## Requirements
- Read results/predictions_2025-26.csv once at startup. Do not train or run any model.
- GET /api/dates returns all available dates, sorted.
- GET /api/predictions?date=YYYY-MM-DD returns the rows for that date and the day's MAE for LSTM, linear regression and season average.
- Each row has player_name, matchup, actual, lstm, linear and season_avg.
- GET / serves one static HTML page: plain HTML, CSS and JavaScript, no framework, build step or CDN.
- The page has a date picker with previous and next buttons, a player name filter, a table sorted by actual points, and the day's three MAE values.
- The page states that this is a historical replay, not live predictions, and that the LSTM column comes from one seed.
- All code and page text in English.

## Acceptance criteria (pytest with FastAPI TestClient)
1. /api/dates matches the unique dates in the CSV and is sorted
2. For several dates, /api/predictions returns exactly the CSV rows for that date
3. The day's MAE values match an independent calculation from the CSV
4. A valid date with no games returns 404
5. A badly formatted or missing date returns 422
6. GET / returns 200 and contains the replay notice

## Do not
- Do not change any existing Python file, test or result
- Do not add betting, odds or profit content
- Do not add dependencies other than fastapi, uvicorn and httpx
- Do not commit to git
