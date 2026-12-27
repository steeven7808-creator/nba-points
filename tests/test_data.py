"""Acceptance criteria 1-6: check the real data in data/raw/. Run python fetch_data.py first."""

import pandas as pd
import pytest

import fetch_data

REQUIRED_COLUMNS = [
    "PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE",
    "MATCHUP", "WL",
    "MIN", "PTS", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "REB", "AST", "TOV",
]

# First and last day of each regular season (inclusive)
SEASON_DATES = {
    "2021-22": ("2021-10-19", "2022-04-10"),
    "2022-23": ("2022-10-18", "2023-04-09"),
    "2023-24": ("2023-10-24", "2024-04-14"),
    "2024-25": ("2024-10-22", "2025-04-13"),
    "2025-26": ("2025-10-21", "2026-04-12"),
}

# Neutral-site games where the API gives both teams an "@" MATCHUP.
# Listed in docs/specs/01-data.md, criterion 3.
NEUTRAL_GAMES = {
    "2024-25": {"0022400147", "0022400621", "0022400633", "0022401229", "0022401230"},
    "2025-26": {"0022500147", "0022500578", "0022500602", "0022501229", "0022501230"},
}


@pytest.fixture(scope="module", params=list(SEASON_DATES))
def season(request):
    return request.param


@pytest.fixture(scope="module")
def df(season):
    path = fetch_data.csv_path(season)
    if not path.exists():
        pytest.fail(f"{path} is missing, run python fetch_data.py first")
    return fetch_data.load_season(season)


def assert_no_rows(bad, message):
    assert bad.empty, f"{message}, {len(bad)} rows:\n{bad.to_string()}"


def test_required_columns(df):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    assert not missing, f"missing columns: {missing}"


def test_team_and_game_counts(df):
    games_per_team = df.groupby(["TEAM_ID", "TEAM_ABBREVIATION"])["GAME_ID"].nunique()
    wrong = games_per_team[games_per_team != 82]
    assert wrong.empty, f"teams without exactly 82 games:\n{wrong.to_string()}"
    assert df["TEAM_ID"].nunique() == 30
    assert df["GAME_ID"].nunique() == 1230


def test_two_teams_win_loss_home_away(season, df):
    columns = ["GAME_ID", "GAME_DATE", "TEAM_ID", "TEAM_ABBREVIATION", "MATCHUP", "WL"]
    teams = df[columns].drop_duplicates().sort_values(["GAME_ID", "TEAM_ID"])
    home = teams["MATCHUP"].str.contains(" vs. ", regex=False, na=False)
    away = teams["MATCHUP"].str.contains(" @ ", regex=False, na=False)

    def per_game(mask):
        return mask.groupby(teams["GAME_ID"]).transform("sum")

    two_teams = (teams.groupby("GAME_ID")["TEAM_ID"].transform("size") == 2) & (
        teams.groupby("GAME_ID")["TEAM_ID"].transform("nunique") == 2
    )
    assert_no_rows(teams[~two_teams], "not exactly 2 teams")

    win_loss = (per_game(teams["WL"] == "W") == 1) & (per_game(teams["WL"] == "L") == 1)
    assert_no_rows(teams[~win_loss], "not one win and one loss")

    neutral = NEUTRAL_GAMES.get(season, set())
    one_home_one_away = (per_game(home) == 1) & (per_game(away) == 1)
    irregular = teams[~one_home_one_away]
    assert_no_rows(irregular[~irregular["GAME_ID"].isin(neutral)], "games outside the list are not one home and one away")
    missing = neutral - set(irregular["GAME_ID"])
    assert not missing, f"listed games are absent or are now one home and one away: {sorted(missing)}"

    # Listed games: both sides are "@" and name each other as the opponent
    exceptions = teams[teams["GAME_ID"].isin(neutral)]
    opponent = exceptions.groupby("GAME_ID")["TEAM_ABBREVIATION"].transform(lambda s: s.iloc[::-1].values)
    expected = exceptions["TEAM_ABBREVIATION"] + " @ " + opponent
    assert_no_rows(exceptions[exceptions["MATCHUP"] != expected], "unexpected MATCHUP in a neutral-site game")


def test_no_duplicate_player_game(df):
    duplicated = df[df.duplicated(["PLAYER_ID", "GAME_ID"], keep=False)]
    assert_no_rows(duplicated, "duplicate PLAYER_ID + GAME_ID")


def test_points_formula(df):
    bad = df[df["PTS"] != 2 * df["FGM"] + df["FG3M"] + df["FTM"]]
    columns = ["PLAYER_ID", "PLAYER_NAME", "GAME_ID", "PTS", "FGM", "FG3M", "FTM"]
    assert_no_rows(bad[columns], "PTS does not equal 2*FGM + FG3M + FTM")


def test_game_dates_in_season(season, df):
    dates = pd.to_datetime(df["GAME_DATE"], format="%Y-%m-%d", errors="coerce")
    columns = ["PLAYER_ID", "PLAYER_NAME", "GAME_ID", "GAME_DATE"]
    assert_no_rows(df.loc[dates.isna(), columns], "GAME_DATE cannot be parsed")
    first, last = SEASON_DATES[season]
    assert_no_rows(df.loc[~dates.between(first, last), columns], f"GAME_DATE is not between {first} and {last}")
