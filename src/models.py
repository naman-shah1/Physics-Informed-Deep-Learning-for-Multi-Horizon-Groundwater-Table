"""
Neural Network Architectures for Groundwater Forecasting.
Implements:
  - BiLSTM Backbone (2-layer Bidirectional LSTM, 64 units/direction) [Section 2.5]
  - TCN Backbone (Temporal Convolutional Network) [Section 2.5]
  - CNN-LSTM Benchmark (B0, Seo & Lee 2021 style) [Section 2.9]
  - Persistence Baseline [Section 2.7]
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Optional


class BiLSTMForecaster(nn.Module):
    """
    Proposed Sequence Backbone:
    Two-layer Bidirectional LSTM with 64 units per direction (total hidden size = 128),
    followed by a residual multi-horizon linear prediction head for t+1, t+7, t+30.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_horizons: int = 3,
        depth_idx: int = -1
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_horizons = num_horizons
        self.depth_idx = depth_idx
        
        # Bidirectional LSTM: 64 per direction -> output is 128
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Dense residual prediction head (predicts Delta h relative to last observed depth)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_horizons)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, seq_len, input_dim)
        h_prev = x[:, -1, self.depth_idx].unsqueeze(1)  # (batch_size, 1)
        lstm_out, _ = self.lstm(x)  # (batch_size, seq_len, hidden_dim * 2)
        last_step = lstm_out[:, -1, :]  # (batch_size, hidden_dim * 2)
        delta = self.fc(last_step)      # (batch_size, num_horizons)
        return h_prev + delta


class ChausalConv1dBlock(nn.Module):
    """Causal dilated convolution block with residual connection for TCN."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float = 0.2):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, padding=self.padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, dilation=dilation, padding=self.padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, seq_len)
        res = x if self.downsample is None else self.downsample(x)
        out = self.conv1(x)
        out = out[:, :, :-self.padding] if self.padding > 0 else out
        out = self.dropout1(self.relu1(out))
        
        out = self.conv2(out)
        out = out[:, :, :-self.padding] if self.padding > 0 else out
        out = self.dropout2(self.relu2(out))
        return self.relu(out + res)


class TCNForecaster(nn.Module):
    """
    Temporal Convolutional Network alternative backbone (with residual depth skip).
    """
    def __init__(
        self,
        input_dim: int,
        num_channels: List[int] = [64, 64, 64],
        kernel_size: int = 3,
        dropout: float = 0.2,
        num_horizons: int = 3,
        depth_idx: int = -1
    ):
        super().__init__()
        self.depth_idx = depth_idx
        layers = []
        in_c = input_dim
        for i, out_c in enumerate(num_channels):
            dilation = 2 ** i
            layers.append(ChausalConv1dBlock(in_c, out_c, kernel_size, dilation, dropout))
            in_c = out_c
        self.network = nn.Sequential(*layers)
        self.fc = nn.Linear(num_channels[-1], num_horizons)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_prev = x[:, -1, self.depth_idx].unsqueeze(1)
        x_trans = x.transpose(1, 2)
        feat = self.network(x_trans)
        last_step = feat[:, :, -1]
        return h_prev + self.fc(last_step)


class CNNLSTMForecaster(nn.Module):
    """
    B0 Baseline in the style of Seo & Lee (2021):
    1D CNN feature extractor followed by LSTM and residual dense prediction.
    """
    def __init__(
        self,
        input_dim: int,
        cnn_filters: int = 64,
        lstm_units: int = 64,
        num_horizons: int = 3,
        dropout: float = 0.2,
        depth_idx: int = -1
    ):
        super().__init__()
        self.depth_idx = depth_idx
        self.conv1 = nn.Conv1d(input_dim, cnn_filters, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        
        self.lstm = nn.LSTM(
            input_size=cnn_filters,
            hidden_size=lstm_units,
            num_layers=1,
            batch_first=True
        )
        self.fc = nn.Sequential(
            nn.Linear(lstm_units, 32),
            nn.ReLU(),
            nn.Linear(32, num_horizons)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_prev = x[:, -1, self.depth_idx].unsqueeze(1)
        x_trans = x.transpose(1, 2)
        feat = self.pool(self.relu(self.conv1(x_trans)))  # (batch, cnn_filters, seq_len / 2)
        feat = feat.transpose(1, 2)                      # (batch, seq_len / 2, cnn_filters)
        lstm_out, _ = self.lstm(feat)
        delta = self.fc(lstm_out[:, -1, :])
        return h_prev + delta


def persistence_forecast(h_prev: np.ndarray, num_horizons: int = 3) -> np.ndarray:
    """
    Persistence benchmark forecast: predicts that water table remains at yesterday's level
    for all future horizons: h_{t+k} = h_{t-1}.
    """
    return np.repeat(h_prev[:, np.newaxis], num_horizons, axis=1)


class GBTForecaster:
    """
    Gradient-Boosted Trees benchmark (Section 2.9) using HistGradientBoostingRegressor
    over flattened lookback windows, predicting residual Delta h relative to h_{t-1}.
    """
    def __init__(self, depth_idx: int = -1, random_state: int = 42, max_iter: int = 200):
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.multioutput import MultiOutputRegressor
        self.depth_idx = depth_idx
        self.model = MultiOutputRegressor(
            HistGradientBoostingRegressor(
                max_iter=max_iter,
                learning_rate=0.05,
                max_depth=4,
                min_samples_leaf=10,
                l2_regularization=1.0,
                random_state=random_state,
            )
        )

    def _featurize(self, X: np.ndarray) -> np.ndarray:
        # X: (N, W, F) -> summary + recent lags so tabular trees handle W=30 cleanly
        last = X[:, -1, :]
        mean_w = np.mean(X, axis=1)
        std_w = np.std(X, axis=1)
        lag7 = X[:, -7, :] if X.shape[1] >= 7 else last
        lag14 = X[:, -14, :] if X.shape[1] >= 14 else last
        return np.concatenate([last, lag7, lag14, mean_w, std_w], axis=1)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        h_prev = X[:, -1, self.depth_idx : self.depth_idx + 1]
        y_delta = y - h_prev
        self.model.fit(self._featurize(X), y_delta)

    def predict(self, X: np.ndarray) -> np.ndarray:
        h_prev = X[:, -1, self.depth_idx : self.depth_idx + 1]
        return h_prev + self.model.predict(self._featurize(X))
