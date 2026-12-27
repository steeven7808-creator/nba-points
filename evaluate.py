"""Final comparison of all models on one season.

python evaluate.py          validation season (2024-25)
python evaluate.py --test   test season (2025-26), run once after all choices are fixed
"""
import contextlib
import io
import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.linear_model import LinearRegression

from baselines import TRAIN_SEASONS, VAL_SEASON, mae, rmse
from dataset import add_lags, fit_scaler, scale, to_arrays
from features import add_features, load_games
from linear_check import flatten
from train import SEEDS, predict, train_model

TEST_SEASON = "2025-26"
RESULTS = Path(__file__).resolve().parent / "results"
MINUTE_GROUPS = {"under 15 min": (0, 15), "15 to 25 min": (15, 25), "25+ min": (25, 100)}


def to_tensors(df, scaler):
    seq, context, target = to_arrays(df)
    return [torch.tensor(a, dtype=torch.float32) for a in (*scale(seq, context, scaler), target)]


def add_predictions(df, season):
    """Fit on the training seasons only and predict every game of one season."""
    train_df = df[df["season"].isin(TRAIN_SEASONS)]
    scaler = fit_scaler(*to_arrays(train_df)[:2])
    train = to_tensors(train_df, scaler)
    val = to_tensors(df[df["season"] == VAL_SEASON], scaler)

    out = df[df["season"] == season].copy()
    data = to_tensors(out, scaler)
    linear = LinearRegression().fit(flatten(train), train[2].numpy())
    out["linear"] = linear.predict(flatten(data))
    for seed in SEEDS:
        with contextlib.redirect_stdout(io.StringIO()):
            model, _ = train_model(train, val, seed)  # early stopping always uses validation
        out[f"lstm_{seed}"] = predict(model, data[0], data[1]).numpy()
    return out


def score(df):
    actual = df["PTS"]
    rows = {name: (mae(actual, df[col]), rmse(actual, df[col])) for name, col in {
        "last game": "pts_last", "last 10 average": "pts_avg10",
        "season average": "pts_season_avg", "linear regression": "linear"}.items()}
    lstm = pd.DataFrame([(mae(actual, df[f"lstm_{s}"]), rmse(actual, df[f"lstm_{s}"])) for s in SEEDS])
    rows["LSTM (mean of 3 seeds)"] = tuple(lstm.mean())
    table = pd.DataFrame(rows, index=["MAE", "RMSE"]).T
    table["MAE std"] = float("nan")
    table.loc["LSTM (mean of 3 seeds)", "MAE std"] = lstm[0].std()
    return table


def score_by_minutes(df):
    """Group by average minutes in the previous 10 games, which is known before tip-off."""
    rows = {}
    for name, (low, high) in MINUTE_GROUPS.items():
        group = df[(df["min_avg10"] >= low) & (df["min_avg10"] < high)]
        rows[name] = {"games": len(group), "avg points": group["PTS"].mean(), **score(group)["MAE"].drop("last game")}
    return pd.DataFrame(rows).T.astype({"games": int})


if __name__ == "__main__":
    season = TEST_SEASON if "--test" in sys.argv else VAL_SEASON
    df = add_predictions(add_features(add_lags(load_games())), season)
    overall, groups = score(df).round(3), score_by_minutes(df).round(3)
    print(f"season {season}, {len(df)} rows\n\n{overall.to_string()}\n\nMAE by recent minutes\n{groups.to_string()}")

    RESULTS.mkdir(exist_ok=True)
    overall.to_csv(RESULTS / f"metrics_{season}.csv", index_label="model")
    groups.to_csv(RESULTS / f"minutes_{season}.csv", index_label="group")
    columns = ["GAME_DATE", "GAME_ID", "PLAYER_ID", "PLAYER_NAME", "MATCHUP", "PTS", "pts_season_avg", "linear", "lstm_0"]
    df[columns].round({"pts_season_avg": 2, "linear": 2, "lstm_0": 2}).to_csv(RESULTS / f"predictions_{season}.csv", index=False)
