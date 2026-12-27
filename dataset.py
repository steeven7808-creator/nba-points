import numpy as np

from baselines import TRAIN_SEASONS, VAL_SEASON
from features import add_features, load_games

SEQ_COLS = ["PTS", "MIN", "FGA", "FTA"]
CONTEXT_COLS = ["pts_season_avg", "is_home", "rest_days", "opp_allowed10", "opp_win10"]
WINDOW = 10


def add_lags(df):
    """PTS_lag1 is the previous game, PTS_lag2 the one before that, and so on."""
    groups = df.groupby(["PLAYER_ID", "season"])
    lags = {f"{col}_lag{k}": groups[col].shift(k) for col in SEQ_COLS for k in range(1, WINDOW + 1)}
    return df.assign(**lags)


def to_arrays(df, window=WINDOW):
    """Return sequences (rows, games, stats) from oldest to newest, context and target."""
    order = range(window, 0, -1)
    seq = np.stack([df[[f"{col}_lag{k}" for k in order]].to_numpy() for col in SEQ_COLS], axis=2)
    context = df[CONTEXT_COLS].to_numpy(dtype=float)
    return seq, context, df["PTS"].to_numpy(dtype=float)


def fit_scaler(seq, context):
    """Mean and standard deviation. Call this on training data only."""
    return {
        "seq_mean": seq.mean(axis=(0, 1)), "seq_std": seq.std(axis=(0, 1)),
        "context_mean": context.mean(axis=0), "context_std": context.std(axis=0),
    }


def scale(seq, context, scaler):
    return (
        (seq - scaler["seq_mean"]) / scaler["seq_std"],
        (context - scaler["context_mean"]) / scaler["context_std"],
    )


if __name__ == "__main__":
    df = add_features(add_lags(load_games()))
    train = df[df["season"].isin(TRAIN_SEASONS)]
    val = df[df["season"] == VAL_SEASON]

    seq, context, target = to_arrays(train)
    val_seq, val_context, val_target = to_arrays(val)
    print("train:", seq.shape, context.shape, target.shape)
    print("val:  ", val_seq.shape, val_context.shape, val_target.shape)
    print("matches pts_avg10:", np.allclose(seq[:, :, 0].mean(axis=1), train["pts_avg10"]))

    is_tatum = (train["PLAYER_NAME"] == "Jayson Tatum") & (train["GAME_DATE"] == "2023-11-15")
    print("Tatum, last 10 games (PTS MIN FGA FTA):")
    print(seq[is_tatum.to_numpy()][0].astype(int))
    print("target:", target[is_tatum.to_numpy()][0])

    scaler = fit_scaler(seq, context)
    seq, context = scale(seq, context, scaler)
    val_seq, val_context = scale(val_seq, val_context, scaler)
    print("train mean after scaling:", seq.mean(axis=(0, 1)).round(3))
    print("val mean after scaling:  ", val_seq.mean(axis=(0, 1)).round(3))
