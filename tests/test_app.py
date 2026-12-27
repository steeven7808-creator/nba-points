"""Acceptance criteria for docs/specs/02-replay-app.md.

Expected values are read from the CSV with the csv module, independently of app.py.
"""

import csv
from collections import defaultdict
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import app

CSV_PATH = Path(__file__).resolve().parent.parent / "results" / "predictions_2025-26.csv"

# first date, fewest rows and last date are derived below; these two are fixed
CHRISTMAS = "2025-12-25"
NEUTRAL_SITE = "2026-01-15"


def read_csv_by_date():
    by_date = defaultdict(list)
    with CSV_PATH.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            by_date[row["GAME_DATE"]].append({
                "player_name": row["PLAYER_NAME"],
                "matchup": row["MATCHUP"],
                "actual": float(row["PTS"]),
                "lstm": float(row["lstm_0"]),
                "linear": float(row["linear"]),
                "season_avg": float(row["pts_season_avg"]),
            })
    return dict(by_date)


EXPECTED = read_csv_by_date()
SAMPLE_DATES = sorted({
    min(EXPECTED),
    max(EXPECTED),
    min(EXPECTED, key=lambda d: len(EXPECTED[d])),
    max(EXPECTED, key=lambda d: len(EXPECTED[d])),
    CHRISTMAS,
    NEUTRAL_SITE,
})


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as client:
        yield client


def get_day(client, date):
    response = client.get("/api/predictions", params={"date": date})
    assert response.status_code == 200, response.text
    return response.json()


def test_dates_match_csv(client):
    response = client.get("/api/dates")
    assert response.status_code == 200
    assert response.json() == sorted(EXPECTED)


@pytest.mark.parametrize("date", SAMPLE_DATES)
def test_predictions_match_csv_rows(client, date):
    day = get_day(client, date)
    assert day["date"] == date
    # highest actual points first, ties by player name
    expected = sorted(EXPECTED[date], key=lambda r: (-r["actual"], r["player_name"]))
    assert day["rows"] == expected


@pytest.mark.parametrize("date", SAMPLE_DATES)
def test_mae_matches_csv(client, date):
    rows = EXPECTED[date]
    expected = {
        model: sum(abs(r[model] - r["actual"]) for r in rows) / len(rows)
        for model in ("lstm", "linear", "season_avg")
    }
    assert get_day(client, date)["mae"] == pytest.approx(expected)


@pytest.mark.parametrize("date", ["2025-12-24", "2026-02-15", "2024-01-01"])
def test_date_without_games_returns_404(client, date):
    assert date not in EXPECTED
    assert client.get("/api/predictions", params={"date": date}).status_code == 404


@pytest.mark.parametrize("date", [
    "", "abc", "12/20/2025", "2025-2-3", "20251220", "2025-02-30", "1766188800", "2025-12-20T00:00:00", "2025-12-20 ",
])
def test_bad_date_returns_422(client, date):
    assert client.get("/api/predictions", params={"date": date}).status_code == 422


def test_missing_date_returns_422(client):
    assert client.get("/api/predictions").status_code == 422


def test_page_has_replay_notice(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "This is a historical replay, not live predictions." in response.text
    assert "The LSTM column comes from one seed" in response.text
