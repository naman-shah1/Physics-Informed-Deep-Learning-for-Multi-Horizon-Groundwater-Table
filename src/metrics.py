"""
Hydrological & Physical Evaluation Metrics.
Implements:
  - Nash-Sutcliffe Efficiency (NSE) [Equation 10]
  - Kling-Gupta Efficiency (KGE)
  - Root Mean Squared Error (RMSE) & Mean Absolute Error (MAE)
  - Persistence Skill Score (SS) [Section 2.7]
  - Physical Consistency Metric (PCM) & PCM_obs [Equation 11]
  - Moving-Block Bootstrap for Paired Confidence Intervals [Section 2.10]
"""

import numpy as np
from typing import Dict, Tuple, Optional


def compute_nse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Nash-Sutcliffe Efficiency (NSE, Equation 10).
    NSE = 1 - sum((y_true - y_pred)^2) / sum((y_true - mean(y_true))^2)
    """
    denom = np.sum((y_true - np.mean(y_true)) ** 2)
    if denom == 0:
        return 0.0
    numer = np.sum((y_true - y_pred) ** 2)
    return float(1.0 - (numer / denom))


def compute_kge(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Kling-Gupta Efficiency (KGE, Gupta et al., 2009).
    KGE = 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2)
      r: Pearson correlation coefficient
      alpha: ratio of standard deviations (sigma_pred / sigma_true)
      beta: ratio of means (mu_pred / mu_true)
    """
    std_true = np.std(y_true)
    std_pred = np.std(y_pred)
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    
    if std_true == 0 or std_pred == 0:
        return 0.0
        
    r = np.corrcoef(y_true, y_pred)[0, 1]
    if np.isnan(r):
        r = 0.0
        
    alpha = std_pred / std_true
    beta = mean_pred / (mean_true if mean_true != 0 else 1e-6)
    
    kge = 1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)
    return float(kge)


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_skill_score(mse_model: float, mse_persistence: float) -> float:
    """
    Skill score relative to persistence forecast (Section 2.7):
    SS = 1 - MSE_model / MSE_persistence
    """
    if mse_persistence == 0:
        return 0.0
    return float(1.0 - (mse_model / mse_persistence))


def compute_pcm(
    delta_h: np.ndarray,
    theta_profile: np.ndarray,
    theta_fc: float,
    eps_h: float = 0.01
) -> Tuple[float, int, int]:
    """
    Physical Consistency Metric (PCM, Equation 11):
    PCM = 100 * sum( 1[ delta_h < -eps_h and theta < theta_fc ] ) / N_dry
    
    Parameters:
      delta_h: daily change in water table depth (m). Rise is negative (depth decreases).
      theta_profile: vadose moisture series (m^3/m^3).
      theta_fc: field capacity threshold.
      eps_h: sensor noise tolerance (m, default 0.01).
      
    Returns:
      pcm_percent: percentage of inadmissible rises under dry conditions
      viol_count: number of violations
      n_dry: total number of dry days (theta < theta_fc)
    """
    dry_mask = theta_profile < theta_fc
    n_dry = int(np.sum(dry_mask))
    if n_dry == 0:
        return 0.0, 0, 0
        
    rise_mask = delta_h < -eps_h
    violation_mask = rise_mask & dry_mask
    viol_count = int(np.sum(violation_mask))
    pcm_percent = float(100.0 * viol_count / n_dry)
    return pcm_percent, viol_count, n_dry


def moving_block_bootstrap_diff(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    metric_fn,
    block_len: int = 30,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42
) -> Tuple[float, float, float]:
    """
    Moving-block bootstrap (Künsch, 1989) over test time series for paired metric difference
    (metric(b) - metric(a), e.g., Delta NSE or Delta PCM).
    Returns (point_diff, ci_lower, ci_upper).
    """
    rng = np.random.RandomState(seed)
    N = len(y_true)
    diff_point = float(metric_fn(y_true, y_pred_b) - metric_fn(y_true, y_pred_a))
    if N <= block_len:
        return diff_point, diff_point, diff_point

    num_blocks = int(np.ceil(N / block_len))
    max_start = N - block_len
    diff_samples = []

    for _ in range(n_resamples):
        starts = rng.randint(0, max_start + 1, size=num_blocks)
        indices = np.concatenate([np.arange(s, s + block_len) for s in starts])[:N]
        if np.var(y_true[indices]) < 1e-6:
            continue
        m_a = metric_fn(y_true[indices], y_pred_a[indices])
        m_b = metric_fn(y_true[indices], y_pred_b[indices])
        diff_samples.append(m_b - m_a)

    if not diff_samples:
        return diff_point, diff_point, diff_point
    diff_samples = np.array(diff_samples)
    ci_lower = float(np.percentile(diff_samples, 100.0 * (alpha / 2.0)))
    ci_upper = float(np.percentile(diff_samples, 100.0 * (1.0 - alpha / 2.0)))
    return diff_point, ci_lower, ci_upper


def moving_block_bootstrap_pcm_diff(
    delta_h_a: np.ndarray,
    delta_h_b: np.ndarray,
    theta_profile: np.ndarray,
    theta_fc: float,
    eps_h: float = 0.01,
    block_len: int = 30,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42
) -> Tuple[float, float, float]:
    """
    Moving-block bootstrap 95% CI for Delta PCM = PCM(b) - PCM(a).
    """
    rng = np.random.RandomState(seed)
    N = len(delta_h_a)
    pa0, _, _ = compute_pcm(delta_h_a, theta_profile, theta_fc, eps_h)
    pb0, _, _ = compute_pcm(delta_h_b, theta_profile, theta_fc, eps_h)
    diff_point = float(pb0 - pa0)
    if N <= block_len:
        return diff_point, diff_point, diff_point

    num_blocks = int(np.ceil(N / block_len))
    max_start = N - block_len
    diff_samples = []

    for _ in range(n_resamples):
        starts = rng.randint(0, max_start + 1, size=num_blocks)
        indices = np.concatenate([np.arange(s, s + block_len) for s in starts])[:N]
        pa, _, _ = compute_pcm(delta_h_a[indices], theta_profile[indices], theta_fc, eps_h)
        pb, _, _ = compute_pcm(delta_h_b[indices], theta_profile[indices], theta_fc, eps_h)
        diff_samples.append(pb - pa)

    diff_samples = np.array(diff_samples)
    return (
        diff_point,
        float(np.percentile(diff_samples, 100.0 * (alpha / 2.0))),
        float(np.percentile(diff_samples, 100.0 * (1.0 - alpha / 2.0)))
    )


def evaluate_forecasts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    h_prev: np.ndarray,
    theta_dry: np.ndarray,
    theta_fc: float,
    eps_h: float = 0.01,
    persistence_pred: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Computes all test metrics for a multi-horizon forecast.
    theta_dry can be shape (N,) or (N, 3) for horizon-specific dry checks.
    """
    res = {}
    horizons = [1, 7, 30]
    
    # Global metrics across all horizon predictions
    res['overall_nse'] = compute_nse(y_true.flatten(), y_pred.flatten())
    res['overall_kge'] = compute_kge(y_true.flatten(), y_pred.flatten())
    res['overall_rmse'] = compute_rmse(y_true.flatten(), y_pred.flatten())
    res['overall_mae'] = compute_mae(y_true.flatten(), y_pred.flatten())
    
    # Horizon-specific metrics (including per-horizon PCM and Skill vs persistence)
    for idx, h in enumerate(horizons):
        yt = y_true[:, idx]
        yp = y_pred[:, idx]
        res[f'nse_t+{h}'] = compute_nse(yt, yp)
        res[f'kge_t+{h}'] = compute_kge(yt, yp)
        res[f'rmse_t+{h}'] = compute_rmse(yt, yp)
        res[f'mae_t+{h}'] = compute_mae(yt, yp)
        
        th_h = theta_dry[:, idx] if theta_dry.ndim == 2 else theta_dry
        pcm_h, _, _ = compute_pcm(yp - h_prev, th_h, theta_fc, eps_h)
        pcm_obs_h, _, _ = compute_pcm(yt - h_prev, th_h, theta_fc, eps_h)
        res[f'pcm_t+{h}'] = pcm_h
        res[f'pcm_obs_t+{h}'] = pcm_obs_h
        
        if persistence_pred is not None:
            mse_h = float(np.mean((yt - yp) ** 2))
            mse_pers_h = float(np.mean((yt - persistence_pred[:, idx]) ** 2))
            res[f'skill_vs_persistence_t+{h}'] = compute_skill_score(mse_h, mse_pers_h)
            
    res['pcm_percent'] = res['pcm_t+1']
    res['pcm_obs_percent'] = res['pcm_obs_t+1']
    if persistence_pred is not None:
        mse_pred = float(np.mean((y_true - y_pred) ** 2))
        mse_pers = float(np.mean((y_true - persistence_pred) ** 2))
        res['skill_vs_persistence'] = res['skill_vs_persistence_t+1']
        res['overall_skill_vs_persistence'] = compute_skill_score(mse_pred, mse_pers)
        
    return res
