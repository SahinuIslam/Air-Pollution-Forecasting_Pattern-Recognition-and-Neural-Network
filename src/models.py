"""Prophet baseline and the two residual LSTMs."""
import logging

import pandas as pd
import torch
import torch.nn as nn

from .config import DROPOUT, NUM_HEADS, NUM_LAYERS

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


def fit_prophet(daily, train_end):
    """Fit trend + weekly seasonality on training days only; predict every day."""
    from prophet import Prophet

    model = Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False)
    model.fit(pd.DataFrame({"ds": daily.index[:train_end], "y": daily["y"].iloc[:train_end]}))
    forecast = model.predict(pd.DataFrame({"ds": daily.index}))
    return model, forecast


class ResidualLSTM(nn.Module):
    """Two-layer LSTM, optionally followed by multi-head self-attention."""

    def __init__(self, hidden_size=64, attention=False):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden_size, NUM_LAYERS, batch_first=True, dropout=DROPOUT)
        self.attention = (
            nn.MultiheadAttention(hidden_size, NUM_HEADS, dropout=DROPOUT, batch_first=True)
            if attention else None
        )
        self.fc = nn.Linear(hidden_size, 1)
        self.last_weights = None

    def forward(self, x):
        out, _ = self.lstm(x)
        if self.attention is not None:
            out, self.last_weights = self.attention(out, out, out)
        return self.fc(out[:, -1, :])
