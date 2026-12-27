"""Sanity check: a working model and training loop can memorize 64 samples."""
import torch
from torch import nn

from baselines import TRAIN_SEASONS
from dataset import add_lags, fit_scaler, scale, to_arrays
from features import add_features, load_games
from model import PointsLSTM

torch.manual_seed(0)

df = add_features(add_lags(load_games()))
train = df[df["season"].isin(TRAIN_SEASONS)]
seq, context, target = to_arrays(train)
seq, context = scale(seq, context, fit_scaler(seq, context))

pick = torch.randperm(len(target))[:64]
seq = torch.tensor(seq, dtype=torch.float32)[pick]
context = torch.tensor(context, dtype=torch.float32)[pick]
target = torch.tensor(target, dtype=torch.float32)[pick]

model = PointsLSTM(n_stats=seq.shape[2], n_context=context.shape[1])
print("parameters:", sum(p.numel() for p in model.parameters()))
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

for step in range(1001):
    prediction = model(seq, context)
    loss = loss_fn(prediction, target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 200 == 0:
        print(f"step {step:4}  loss {loss.item():8.3f}")

print("actual:   ", target[:6].tolist())
print("predicted:", [round(x, 1) for x in model(seq, context)[:6].tolist()])
