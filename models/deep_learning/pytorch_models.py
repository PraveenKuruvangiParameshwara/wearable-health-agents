"""PyTorch deep learning: a BiLSTM+attention sequence classifier for sleep
stage scoring, and a small Transformer encoder for multi-step HR/HRV
forecasting over a rolling window of daily vitals.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class Attention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = torch.softmax(self.attn(x).squeeze(-1), dim=1)
        context = torch.bmm(weights.unsqueeze(1), x).squeeze(1)
        return context, weights


class SleepStageBiLSTM(nn.Module):
    """BiLSTM + attention over a sequence of per-epoch physiological
    features (HR, motion, HRV) -> 4-class sleep stage (Awake/REM/Core/Deep).
    """

    def __init__(self, input_dim: int = 4, hidden_dim: int = 32, n_classes: int = 4, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=0.2)
        self.attention = Attention(hidden_dim * 2)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim * 2, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        context, _ = self.attention(lstm_out)
        return self.classifier(context)


class HRVTransformerForecaster(nn.Module):
    """Transformer encoder over the last `seq_len` days of (RHR, HRV,
    sleep_score, exercise_minutes) to forecast the next `horizon` days of
    HRV — captures longer-range dependencies than the LSTM baseline.
    """

    def __init__(self, input_dim: int = 4, d_model: int = 32, nhead: int = 4, num_layers: int = 2, horizon: int = 3):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, 60, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.Linear(d_model, 32), nn.ReLU(), nn.Linear(32, horizon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        h = self.input_proj(x) + self.pos_embedding[:, :seq_len, :]
        h = self.encoder(h)
        pooled = h.mean(dim=1)
        return self.head(pooled)


def train_regression_model(model: nn.Module, X: np.ndarray, y: np.ndarray, epochs: int = 30, lr: float = 1e-3, batch_size: int = 16) -> dict:
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)
    dataset = torch.utils.data.TensorDataset(X_t, y_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    history = []
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        history.append(epoch_loss / len(dataset))
    return {"final_loss": history[-1], "history": history}


def train_classification_model(model: nn.Module, X: np.ndarray, y: np.ndarray, epochs: int = 30, lr: float = 1e-3, batch_size: int = 16) -> dict:
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    dataset = torch.utils.data.TensorDataset(X_t, y_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    model.train()
    for epoch in range(epochs):
        epoch_loss, correct = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(dim=1) == yb).sum().item()
        history.append({"loss": epoch_loss / len(dataset), "acc": correct / len(dataset)})
    return {"final": history[-1], "history": history}
