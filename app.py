"""Replay the 2025-26 test season: saved predictions next to actual points.

Run: python -m uvicorn app:app
Then open http://127.0.0.1:8000
"""
from datetime import date as Date
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import AfterValidator

ROOT = Path(__file__).resolve().parent
PREDICTIONS = ROOT / "results" / "predictions_2025-26.csv"
PAGE = ROOT / "static" / "index.html"

MODELS = ["lstm", "linear", "season_avg"]
COLUMNS = {
    "PLAYER_NAME": "player_name",
    "MATCHUP": "matchup",
    "PTS": "actual",
    "lstm_0": "lstm",
    "linear": "linear",
    "pts_season_avg": "season_avg",
}


def load_days(path):
    """Build the full response for every date, keyed by YYYY-MM-DD."""
    df = pd.read_csv(path).rename(columns=COLUMNS)
    df = df.sort_values(["actual", "player_name"], ascending=[False, True])
    days = {}
    for day, rows in df.groupby("GAME_DATE"):  # groupby sorts the dates
        days[day] = {
            "date": day,
            "mae": {model: float((rows[model] - rows["actual"]).abs().mean()) for model in MODELS},
            "rows": rows[list(COLUMNS.values())].to_dict("records"),
        }
    return days


def check_date(value):
    # fromisoformat also accepts forms like 20251220, so require the exact format back
    if Date.fromisoformat(value).isoformat() != value:
        raise ValueError("date must be YYYY-MM-DD")
    return value


DAYS = load_days(PREDICTIONS)
app = FastAPI(title="NBA season replay")


@app.get("/api/dates")
def get_dates() -> list[str]:
    return list(DAYS)


@app.get("/api/predictions")
def get_predictions(date: Annotated[str, Query(description="YYYY-MM-DD"), AfterValidator(check_date)]):
    if date not in DAYS:
        raise HTTPException(404, f"No games on {date}")
    return DAYS[date]


@app.get("/")
def get_page():
    return FileResponse(PAGE)
