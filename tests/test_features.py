import pandas as pd
import pytest

from features import FEATURES, add_features, load_games

CUTOFF = pd.Timestamp("2024-01-15")


@pytest.fixture(scope="module")
def games():
    return load_games()


def features_until_cutoff(games):
    df = add_features(games)
    df = df[df["GAME_DATE"] <= CUTOFF]
    return df.set_index(["PLAYER_ID", "GAME_ID"])[FEATURES]


def test_features_ignore_current_and_future_games(games):
    corrupted = games.copy()
    future = corrupted["GAME_DATE"] >= CUTOFF
    for col in ["PTS", "MIN", "FGA", "FTA"]:
        corrupted.loc[future, col] = 999
    corrupted.loc[future, "WL"] = corrupted.loc[future, "WL"].map({"W": "L", "L": "W"})
    pd.testing.assert_frame_equal(features_until_cutoff(games), features_until_cutoff(corrupted))


def test_known_values(games):
    df = add_features(games)
    row = df[(df["PLAYER_NAME"] == "Jayson Tatum") & (df["GAME_DATE"] == "2023-11-15")].iloc[0]
    assert row["pts_last"] == 35
    assert row["pts_avg10"] == pytest.approx(28.4)


def test_no_missing_features(games):
    assert add_features(games)[FEATURES].notna().all().all()
