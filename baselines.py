import numpy as np
from sklearn.linear_model import LinearRegression

from features import add_features, load_games

TRAIN_SEASONS = ["2021-22", "2022-23", "2023-24"]
VAL_SEASON = "2024-25"
BASELINES = ["pts_last", "pts_avg10", "pts_season_avg"]
FEATURES = [
    "pts_last", "pts_avg10", "pts_season_avg", "min_avg10", "fga_avg10", "fta_avg10",
    "is_home", "rest_days",
]


def mae(actual, predicted):
    return (actual - predicted).abs().mean()


def rmse(actual, predicted):
    return np.sqrt(((actual - predicted) ** 2).mean())


def report(name, actual, predicted):
    print(f"{name:18} MAE {mae(actual, predicted):.3f}  RMSE {rmse(actual, predicted):.3f}")


if __name__ == "__main__":
    df = add_features(load_games())
    train = df[df["season"].isin(TRAIN_SEASONS)]
    val = df[df["season"] == VAL_SEASON]
    print(f"train rows: {len(train)}, validation rows: {len(val)}")

    for name in BASELINES:
        report(name, val["PTS"], val[name])

    model = LinearRegression().fit(train[FEATURES], train["PTS"])
    report("linear_regression", val["PTS"], model.predict(val[FEATURES]))
    for name, weight in zip(FEATURES, model.coef_):
        print(f"  {name:15} {weight:+.3f}")
