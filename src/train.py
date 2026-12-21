"""Training loop with early stopping, identical for every neural model."""
import copy

import numpy as np
import torch
import torch.nn as nn

from .config import BATCH_SIZE, LR, MAX_EPOCHS, PATIENCE
from .models import ResidualLSTM


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_model(train_set, val_set, hidden, attention, seed, max_epochs=MAX_EPOCHS):
    """Return (best model, history, best validation MSE)."""
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr, ytr, Xv, yv = (torch.from_numpy(a).to(device) for a in (*train_set, *val_set))
    model = ResidualLSTM(hidden, attention).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    best, best_state, wait = float("inf"), None, 0
    history = {"train": [], "val": []}
    for _ in range(max_epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(Xtr)).split(BATCH_SIZE):
            optimizer.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(Xv), yv).item()
        history["train"].append(total / len(Xtr))
        history["val"].append(val)
        if val < best:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history, best


def predict(model, X):
    device = next(model.parameters()).device
    with torch.no_grad():
        return model(torch.from_numpy(X).to(device)).cpu().numpy().ravel()
