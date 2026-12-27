import pandas as pd

from fetch_data import SEASONS, load_season


def load_games():
    frames = [load_season(s).assign(season=s) for s in SEASONS]
    df = pd.concat(frames, ignore_index=True)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    return df.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)


def add_features(df):
    pts = df.groupby(["PLAYER_ID", "season"])["PTS"]
    df["pts_last"] = pts.transform(lambda s: s.shift(1))
    df["pts_avg10"] = pts.transform(lambda s: s.shift(1).rolling(10).mean())
    df["pts_season_avg"] = pts.transform(lambda s: s.shift(1).expanding().mean())
    return df.dropna(subset=["pts_avg10"]).reset_index(drop=True)


if __name__ == "__main__":
    df = add_features(load_games())
    print(df.shape)
    tatum = df[(df["PLAYER_NAME"] == "Jayson Tatum") & (df["season"] == "2023-24")]
    print(tatum[["GAME_DATE", "MATCHUP", "PTS", "pts_last", "pts_avg10"]].head(3))
