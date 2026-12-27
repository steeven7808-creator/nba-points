"""Ablations on the validation season. Each variant changes one thing."""
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression

from baselines import mae, rmse
from dataset import CONTEXT_COLS
from linear_check import flatten
from train import SEEDS, load_split, predict, train_model

RESULTS = Path(__file__).resolve().parent / "results"


def last_games(split, window):
    seq, context, target = split
    return [seq[:, -window:, :], context, target]


def drop_context(split, names):
    seq, context, target = split
    keep = [i for i, name in enumerate(CONTEXT_COLS) if name not in names]
    return [seq, context[:, keep], target]


def shuffle_games(split, seed=0):
    """Same 10 games for every sample, in random order."""
    seq, context, target = split
    generator = torch.Generator().manual_seed(seed)
    order = torch.rand(seq.shape[:2], generator=generator).argsort(dim=1)
    return [seq.gather(1, order.unsqueeze(2).expand_as(seq)), context, target]


VARIANTS = {
    "full (10 games)": lambda split: split,
    "last 5 games only": lambda split: last_games(split, 5),
    "no opponent or rest": lambda split: drop_context(split, ["rest_days", "opp_allowed10", "opp_win10"]),
    "shuffled game order": shuffle_games,
}


def evaluate(train, val):
    linear = LinearRegression().fit(flatten(train), train[2].numpy())
    linear_prediction = torch.tensor(linear.predict(flatten(val)))
    lstm = []
    for seed in SEEDS:
        with contextlib.redirect_stdout(io.StringIO()):
            model, _ = train_model(train, val, seed)
        prediction = predict(model, val[0], val[1])
        lstm.append((mae(val[2], prediction).item(), rmse(val[2], prediction).item()))
    lstm = np.array(lstm)
    return {
        "linear MAE": mae(val[2], linear_prediction).item(),
        "LSTM MAE": lstm[:, 0].mean(), "LSTM MAE std": lstm[:, 0].std(ddof=1),
        "linear RMSE": rmse(val[2], linear_prediction).item(), "LSTM RMSE": lstm[:, 1].mean(),
    }


if __name__ == "__main__":
    train, val = load_split()
    rows = {}
    for name, change in VARIANTS.items():
        rows[name] = evaluate(change(train), change(val))
        print(f"done: {name}")
    table = pd.DataFrame(rows).T.round(3)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "ablation.csv", index_label="variant")
    print(table.to_string())
