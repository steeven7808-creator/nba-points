import pandas as pd

from fetch_data import SEASONS, load_season


def load_games():
    frames = [load_season(s).assign(season=s) for s in SEASONS]
    df = pd.concat(frames, ignore_index=True)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    return df.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)


def add_features(df):
    groups = df.groupby(["PLAYER_ID", "season"])

    # Form: only games before the current one
    df["pts_last"] = groups["PTS"].transform(lambda s: s.shift(1))
    df["pts_season_avg"] = groups["PTS"].transform(lambda s: s.shift(1).expanding().mean())
    for col in ["PTS", "MIN", "FGA", "FTA"]:
        df[f"{col.lower()}_avg10"] = groups[col].transform(lambda s: s.shift(1).rolling(10).mean())

    # Schedule: known before tip-off
    df["is_home"] = df["MATCHUP"].str.contains("vs.", regex=False).astype(int)
    df["rest_days"] = groups["GAME_DATE"].transform(lambda s: s.diff().dt.days).clip(upper=10)

    return df.dropna(subset=["pts_avg10"]).reset_index(drop=True)
