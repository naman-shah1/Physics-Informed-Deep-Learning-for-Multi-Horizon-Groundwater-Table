"""
Dataset Handling, Akima Spline Imputation, and Feature Preparation.
Implements:
  - Akima 1D spline imputation for isolated gaps <= 3 days (Akima, 1970)
  - Truncation of long missing segments (> 3 days)
  - Chronological 70% / 15% / 15% split
  - RobustScaler fit strictly on training split
  - Sliding-window multi-horizon tensor construction (horizons: t+1, t+7, t+30; lookback W=30d)
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from scipy.interpolate import Akima1DInterpolator
from sklearn.preprocessing import RobustScaler
from typing import Tuple, Dict, List, Optional


def fill_short_gaps_akima(series: pd.Series, max_gap: int = 3) -> pd.Series:
    """
    Interpolates isolated missing gaps of length <= max_gap (default 3 days)
    using Akima splines. Gaps longer than max_gap are preserved as NaN.
    """
    s = series.copy()
    is_na = s.isna()
    if not is_na.any():
        return s
    
    # Identify contiguous blocks of NaNs
    blocks = (~is_na).cumsum()
    nan_blocks = blocks[is_na]
    gap_lengths = nan_blocks.value_counts()
    
    # Valid indices for Akima spline fit
    valid_mask = ~is_na
    x_valid = np.where(valid_mask)[0]
    y_valid = s.iloc[x_valid].values
    
    if len(x_valid) < 5:
        # Fallback to linear if too few points for Akima
        return s.interpolate(method='linear', limit=max_gap)
        
    akima = Akima1DInterpolator(x_valid, y_valid)
    
    # Impute only for blocks with length <= max_gap
    for block_id, length in gap_lengths.items():
        if length <= max_gap:
            block_indices = nan_blocks[nan_blocks == block_id].index
            pos_indices = [s.index.get_loc(idx) for idx in block_indices]
            s.loc[block_indices] = akima(pos_indices)
            
    return s


def split_continuous_segments(df: pd.DataFrame, max_allowed_nan: int = 0) -> List[pd.DataFrame]:
    """
    Breaks a DataFrame into contiguous valid sub-segments where target depth has no NaNs.
    """
    valid_mask = ~df['depth_mbgl'].isna()
    segment_ids = (~valid_mask).cumsum()
    segments = []
    for _, group in df[valid_mask].groupby(segment_ids[valid_mask]):
        if len(group) >= 90:  # Require at least 90 continuous days for training windows
            segments.append(group)
    return segments


class GroundwaterTimeSeriesDataset(Dataset):
    """
    PyTorch Dataset yielding:
      - x: Input sequence tensor of shape (W, num_features)
      - y: Multi-horizon target tensor of shape (3,) for [t+1, t+7, t+30]
      - phys_meta: Dictionary containing unscaled physical variables required for PI-Loss:
          - h_prev: unscaled depth at t-1 (m)
          - h_t_minus_W: unscaled depth at t-W (m)
          - delta_vadose: vadose moisture deficit at forecast origin
          - B_net_water: cumulative net water input over [t-W-L, t] in mm
          - scaler_center: RobustScaler center for depth
          - scaler_scale: RobustScaler scale (IQR) for depth
    """
    def __init__(
        self,
        X_windows: np.ndarray,
        y_windows: np.ndarray,
        phys_meta: Dict[str, np.ndarray]
    ):
        self.X = torch.tensor(X_windows, dtype=torch.float32)
        self.y = torch.tensor(y_windows, dtype=torch.float32)
        self.phys_meta = {
            k: torch.tensor(v, dtype=torch.int64 if v.dtype == np.int64 else torch.float32)
            for k, v in phys_meta.items()
        }

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        meta_sample = {k: v[idx] for k, v in self.phys_meta.items()}
        return self.X[idx], self.y[idx], meta_sample


def create_sliding_windows(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = 'depth_mbgl',
    lookback_w: int = 30,
    horizons: List[int] = [1, 7, 30],
    max_kernel_lag_L: int = 60,
    theta_fc: float = 0.25,
    scaler_center_depth: float = 0.0,
    scaler_scale_depth: float = 1.0
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    Generates causal sliding windows across time series dataframe.
    """
    X_list, y_list = [], []
    h_prev_list = []
    h_t_minus_W_list = []
    delta_vadose_list = []
    delta_vadose_hor_list = []
    b_net_list = []
    theta_prev_list = []
    theta_horizon_max_list = []
    dates_list = []
    
    max_h = max(horizons)
    N = len(df)
    
    # Extract arrays (use preserved unscaled arrays for physical constraints!)
    feat_arr = df[feature_cols].values
    target_arr = df[target_col].values
    unscaled_target = df['depth_mbgl_unscaled'].values if 'depth_mbgl_unscaled' in df.columns else target_arr
    p_arr = df['rainfall_mm_unscaled'].values if 'rainfall_mm_unscaled' in df.columns else (
        df['rainfall_mm'].values if 'rainfall_mm' in df.columns else np.zeros(N)
    )
    eta_arr = df['eta_mm'].values if 'eta_mm' in df.columns else np.zeros(N)
    if 'theta_vadose_unscaled' in df.columns:
        theta_vadose = df['theta_vadose_unscaled'].values
    else:
        theta_vadose = (
            0.07 * df['theta_layer1'].values
            + 0.21 * df['theta_layer2'].values
            + 0.72 * df['theta_layer3'].values
        )
    if 'date' in df.columns:
        date_arr = (pd.to_datetime(df['date']) - pd.Timestamp('1970-01-01')).dt.total_seconds().astype('int64').values
    else:
        date_arr = np.arange(N, dtype=np.int64)
    
    start_idx = max(lookback_w, lookback_w + max_kernel_lag_L)
    end_idx = N - max_h
    
    for t in range(start_idx, end_idx):
        # Input window: [t - lookback_w, t)
        x_win = feat_arr[t - lookback_w : t, :]
        
        # Targets at t + 1, t + 7, t + 30 (0-indexed from t: t, t+6, t+29)
        y_targets = [target_arr[t + h - 1] for h in horizons]
        
        # Physical variables:
        # h_{t-1} unscaled (last observed day before forecast)
        h_prev = unscaled_target[t - 1]
        # h_{t-W} unscaled
        h_t_minus_W = unscaled_target[t - lookback_w]
        
        # Strict validation: skip window if any missing observation exists
        if np.isnan(x_win).any() or np.isnan(y_targets).any() or np.isnan(h_prev) or np.isnan(h_t_minus_W):
            continue
        
        # Vadose moisture deficit at day t-1 (strictly causal unscaled 0-100 cm profile):
        th_t = theta_vadose[t - 1]
        delta_v = max(0.0, (theta_fc - th_t) / max(theta_fc, 1e-4))
        # Max vadose moisture across [t-1, t+h-2] for horizon-specific dry-period PCM and L_vadose
        th_h_max = [float(np.max(theta_vadose[t - 1 : t + h - 1])) if h > 1 else float(th_t) for h in horizons]
        dv_h = [max(0.0, (theta_fc - thm) / max(theta_fc, 1e-4)) for thm in th_h_max]
        
        # Cumulative net water input B_t over [t - lookback_w - L, t - 1]:
        tau_start = t - lookback_w - max_kernel_lag_L
        p_window = p_arr[tau_start:t]
        eta_window = eta_arr[tau_start:t]
        b_net = np.sum(p_window - eta_window)
        
        X_list.append(x_win)
        y_list.append(y_targets)
        h_prev_list.append(h_prev)
        h_t_minus_W_list.append(h_t_minus_W)
        delta_vadose_list.append(delta_v)
        delta_vadose_hor_list.append(dv_h)
        b_net_list.append(b_net)
        theta_prev_list.append(th_t)
        theta_horizon_max_list.append(th_h_max)
        dates_list.append(date_arr[t])
        
    X_arr = np.array(X_list, dtype=np.float32)
    y_arr = np.array(y_list, dtype=np.float32)
    
    meta = {
        'h_prev': np.array(h_prev_list, dtype=np.float32),
        'h_t_minus_W': np.array(h_t_minus_W_list, dtype=np.float32),
        'delta_vadose': np.array(delta_vadose_list, dtype=np.float32),
        'delta_vadose_horizons': np.array(delta_vadose_hor_list, dtype=np.float32),
        'B_net_water': np.array(b_net_list, dtype=np.float32),
        'theta_prev': np.array(theta_prev_list, dtype=np.float32),
        'theta_horizon_max': np.array(theta_horizon_max_list, dtype=np.float32),
        'origin_unix': np.array(dates_list, dtype=np.int64),
        'scaler_center': np.full(len(h_prev_list), scaler_center_depth, dtype=np.float32),
        'scaler_scale': np.full(len(h_prev_list), scaler_scale_depth, dtype=np.float32)
    }
    return X_arr, y_arr, meta


def prepare_basin_splits(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = 'depth_mbgl',
    lookback_w: int = 30,
    horizons: List[int] = [1, 7, 30],
    theta_fc: float = 0.25,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15
) -> Tuple[GroundwaterTimeSeriesDataset, GroundwaterTimeSeriesDataset, GroundwaterTimeSeriesDataset, RobustScaler]:
    """
    Performs chronological 70% / 15% / 15% split, fits RobustScaler strictly on train split,
    and returns PyTorch Datasets for Train, Val, and Test without boundary starvation.
    """
    df = df.copy()
    N = len(df)
    n_train = int(N * train_ratio)
    
    # Preserve unscaled physical variables for constraint and PCM calculations
    df['depth_mbgl_unscaled'] = df[target_col].values
    if 'rainfall_mm' in df.columns:
        df['rainfall_mm_unscaled'] = df['rainfall_mm'].values
    df['theta_vadose_unscaled'] = (
        0.07 * df['theta_layer1'].values
        + 0.21 * df['theta_layer2'].values
        + 0.72 * df['theta_layer3'].values
    )
    
    # Fit RobustScaler strictly on training set only (zero data leakage)
    cols_to_scale = [c for c in feature_cols if c in df.columns]
    if target_col not in cols_to_scale:
        cols_to_scale.append(target_col)
        
    scaler = RobustScaler()
    scaler.fit(df.iloc[:n_train][cols_to_scale])
    
    # Transform entire series with train-fitted scaler
    df[cols_to_scale] = scaler.transform(df[cols_to_scale])
    
    # Extract depth scaler parameters for de-normalization in PI-Loss
    target_idx = cols_to_scale.index(target_col)
    scaler_center_depth = float(scaler.center_[target_idx])
    scaler_scale_depth = float(scaler.scale_[target_idx])
    
    # Create windows across continuous series
    X_all, y_all, meta_all = create_sliding_windows(
        df, feature_cols, target_col, lookback_w, horizons, theta_fc=theta_fc,
        scaler_center_depth=scaler_center_depth, scaler_scale_depth=scaler_scale_depth
    )
    
    total_windows = len(X_all)
    if total_windows < 10:
        raise ValueError(f"Insufficient valid windows ({total_windows}) in dataset.")
        
    n_tr_win = int(total_windows * train_ratio)
    n_val_win = int(total_windows * val_ratio)
    
    # Slice windows chronologically
    X_tr = X_all[:n_tr_win]
    y_tr = y_all[:n_tr_win]
    meta_tr = {k: v[:n_tr_win] for k, v in meta_all.items()}
    
    X_val = X_all[n_tr_win : n_tr_win + n_val_win]
    y_val = y_all[n_tr_win : n_tr_win + n_val_win]
    meta_val = {k: v[n_tr_win : n_tr_win + n_val_win] for k, v in meta_all.items()}
    
    X_te = X_all[n_tr_win + n_val_win:]
    y_te = y_all[n_tr_win + n_val_win:]
    meta_te = {k: v[n_tr_win + n_val_win:] for k, v in meta_all.items()}
    
    ds_train = GroundwaterTimeSeriesDataset(X_tr, y_tr, meta_tr)
    ds_val = GroundwaterTimeSeriesDataset(X_val, y_val, meta_val)
    ds_test = GroundwaterTimeSeriesDataset(X_te, y_te, meta_te)
    
    return ds_train, ds_val, ds_test, scaler
