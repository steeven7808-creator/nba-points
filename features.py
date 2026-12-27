import pandas as pd

from fetch_data import SEASONS, load_season

FEATURES = [
    "pts_last", "pts_avg10", "pts_season_avg", "min_avg10", "fga_avg10", "fta_avg10",
    "is_home", "rest_days", "opp_allowed10", "opp_win10",
]


def load_games():
    frames = [load_season(s).assign(season=s) for s in SEASONS]
    df = pd.concat(frames, ignore_index=True)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    return df.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)


def opponent_features(df):
    """One row per team per game: how that team defended and won before this game."""
    keys = ["GAME_ID", "TEAM_ID", "season", "GAME_DATE"]
    teams = df.groupby(keys).agg(scored=("PTS", "sum"), won=("WL", "first")).reset_index()
    teams["won"] = (teams["won"] == "W").astype(float)
    teams["allowed"] = teams.groupby("GAME_ID")["scored"].transform("sum") - teams["scored"]
    teams = teams.sort_values(["TEAM_ID", "GAME_DATE"])
    groups = teams.groupby(["TEAM_ID", "season"])
    for source, name in [("allowed", "opp_allowed10"), ("won", "opp_win10")]:
        teams[name] = groups[source].transform(
            lambda s: s.shift(1).rolling(10, min_periods=5).mean()
        )
    return teams[["GAME_ID", "TEAM_ID", "opp_allowed10", "opp_win10"]].rename(columns={"TEAM_ID": "OPP_ID"})


def add_features(df):
    df = df.copy()
    groups = df.groupby(["PLAYER_ID", "season"])

    # Form: only games before the current one
    df["pts_last"] = groups["PTS"].transform(lambda s: s.shift(1))
    df["pts_season_avg"] = groups["PTS"].transform(lambda s: s.shift(1).expanding().mean())
    for col in ["PTS", "MIN", "FGA", "FTA"]:
        df[f"{col.lower()}_avg10"] = groups[col].transform(lambda s: s.shift(1).rolling(10).mean())

    # Schedule: known before tip-off
    df["is_home"] = df["MATCHUP"].str.contains("vs.", regex=False).astype(int)
    df["rest_days"] = groups["GAME_DATE"].transform(lambda s: s.diff().dt.days).clip(upper=10)

    # Opponent: the two team IDs in a game sum to a constant, so subtract our own
    game_teams = df[["GAME_ID", "TEAM_ID"]].drop_duplicates().groupby("GAME_ID")["TEAM_ID"].sum()
    df["OPP_ID"] = df["GAME_ID"].map(game_teams) - df["TEAM_ID"]
    df = df.merge(opponent_features(df), on=["GAME_ID", "OPP_ID"], how="left", validate="many_to_one")

    return df.dropna(subset=["pts_avg10"]).reset_index(drop=True)
