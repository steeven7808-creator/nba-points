"""Download NBA regular-season player game logs, cached as data/raw/<season>.csv.

Usage: python fetch_data.py
Seasons already on disk are skipped; to download one again, delete its CSV first.
"""

import sys
import time
from pathlib import Path

import pandas as pd
import requests
from nba_api.stats.endpoints import leaguegamelog

SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"

REQUEST_INTERVAL = 3  # seconds between two seasons
RETRY_WAITS = [5, 10]  # seconds to wait after each failure, so at most 3 attempts
TIMEOUT = 60


def csv_path(season):
    return RAW_DIR / f"{season}.csv"


def load_season(season):
    """Read a cached season. IDs are read as strings to keep the leading zeros of GAME_ID."""
    return pd.read_csv(csv_path(season), dtype={"GAME_ID": str, "SEASON_ID": str})


def request_season(season):
    log = leaguegamelog.LeagueGameLog(
        season=season,
        season_type_all_star="Regular Season",
        player_or_team_abbreviation="P",
        timeout=TIMEOUT,
    )
    df = log.league_game_log.get_data_frame()
    if df.empty:
        raise ValueError("the API returned 0 rows")
    return df


def fetch_season(season):
    """Request one season, retrying on failure; re-raise the original error if the last attempt fails."""
    for wait in [*RETRY_WAITS, None]:
        try:
            return request_season(season)
        # ValueError: the response is not JSON or has no rows; KeyError: it has no result set
        except (requests.RequestException, ValueError, KeyError) as error:
            if wait is None:
                raise
            print(f"{season}: request failed ({error!r}), retrying in {wait} seconds", file=sys.stderr)
            time.sleep(wait)


def save_season(df, season):
    # Write to a temporary file, then rename, so an interruption never leaves a partial cache
    path = csv_path(season)
    partial = path.with_suffix(".csv.tmp")
    df.to_csv(partial, index=False)
    partial.replace(path)


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    requested = False
    for season in SEASONS:
        if csv_path(season).exists():
            print(f"{season}: already exists, skipped")
            continue
        if requested:
            time.sleep(REQUEST_INTERVAL)
        requested = True
        try:
            df = fetch_season(season)
        except (requests.RequestException, ValueError, KeyError) as error:
            sys.exit(f"{season}: still failing after retries, stopped: {error!r}")
        save_season(df, season)
        print(f"{season}: saved {len(df)} rows")


if __name__ == "__main__":
    main()
