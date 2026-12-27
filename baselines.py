import numpy as np

from features import add_features, load_games

VAL_SEASON = "2024-25"
BASELINES = ["pts_last", "pts_avg10", "pts_season_avg"]


def mae(actual, predicted):
    return (actual - predicted).abs().mean()


def rmse(actual, predicted):
    return np.sqrt(((actual - predicted) ** 2).mean())


if __name__ == "__main__":
    df = add_features(load_games())
    val = df[df["season"] == VAL_SEASON]
    print(f"validation rows: {len(val)}")
    for name in BASELINES:
        print(f"{name:15} MAE {mae(val['PTS'], val[name]):.3f}  RMSE {rmse(val['PTS'], val[name]):.3f}")
