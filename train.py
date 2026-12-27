import copy

import numpy as np
import torch
from torch import nn

from baselines import TRAIN_SEASONS, VAL_SEASON, mae, rmse
from dataset import add_lags, fit_scaler, scale, to_arrays
from features import add_features, load_games
from model import PointsLSTM

SEEDS = [0, 1, 2]
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
MAX_EPOCHS = 30
PATIENCE = 5


def load_split():
    df = add_features(add_lags(load_games()))
    seq, context, target = to_arrays(df[df["season"].isin(TRAIN_SEASONS)])
    val_seq, val_context, val_target = to_arrays(df[df["season"] == VAL_SEASON])
    scaler = fit_scaler(seq, context)
    train = (*scale(seq, context, scaler), target)
    val = (*scale(val_seq, val_context, scaler), val_target)
    return [[torch.tensor(a, dtype=torch.float32) for a in split] for split in (train, val)]


def predict(model, seq, context):
    model.eval()
    with torch.no_grad():
        return model(seq, context)


def train_model(train, val, seed):
    torch.manual_seed(seed)
    seq, context, target = train
    val_seq, val_context, val_target = val
    model = PointsLSTM(n_stats=seq.shape[2], n_context=context.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    best_loss, best_state, best_epoch = float("inf"), None, 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(target)).split(BATCH_SIZE):
            loss = loss_fn(model(seq[batch], context[batch]), target[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)

        train_loss = total / len(target)
        val_loss = loss_fn(predict(model, val_seq, val_context), val_target).item()
        print(f"seed {seed} epoch {epoch:2}  train {train_loss:.3f}  val {val_loss:.3f}")
        if val_loss < best_loss:
            best_loss, best_state, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_state)
    return model, best_epoch


if __name__ == "__main__":
    train, val = load_split()
    scores = []
    for seed in SEEDS:
        model, best_epoch = train_model(train, val, seed)
        predicted = predict(model, val[0], val[1])
        scores.append((mae(val[2], predicted).item(), rmse(val[2], predicted).item()))
        print(f"seed {seed}: best epoch {best_epoch}  MAE {scores[-1][0]:.3f}  RMSE {scores[-1][1]:.3f}\n")

    mean, std = np.mean(scores, axis=0), np.std(scores, axis=0, ddof=1)
    print(f"LSTM over {len(SEEDS)} seeds: MAE {mean[0]:.3f} ± {std[0]:.3f}  RMSE {mean[1]:.3f} ± {std[1]:.3f}")
