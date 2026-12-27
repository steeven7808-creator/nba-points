import torch
from torch import nn


class PointsLSTM(nn.Module):
    def __init__(self, n_stats, n_context, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(n_stats, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + n_context, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, seq, context):
        _, (last_hidden, _) = self.lstm(seq)
        features = torch.cat([last_hidden[-1], context], dim=1)
        return self.head(features).squeeze(1)
