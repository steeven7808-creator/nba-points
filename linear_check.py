"""Fair comparison: give linear regression exactly the inputs the LSTM gets."""
import numpy as np
from sklearn.linear_model import LinearRegression

from train import load_split


def flatten(split):
    seq, context, _ = split
    return np.hstack([seq.numpy().reshape(len(seq), -1), context.numpy()])


if __name__ == "__main__":
    train, val = load_split()
    model = LinearRegression().fit(flatten(train), train[2].numpy())
    error = val[2].numpy() - model.predict(flatten(val))
    print(f"inputs: {flatten(train).shape[1]}")
    print(f"linear, same inputs as LSTM: MAE {np.abs(error).mean():.3f}  RMSE {np.sqrt((error**2).mean()):.3f}")
