"""
Main Experiment Runner: 2x2 Ablation Study (M1 - M4) and Cross-Basin Evaluation.
Reproduces:
  - Table 2: 2x2 design over Loss (LMSE vs Ltotal) and Feature Space (Raw vs Physics)
  - Table 3: t+1 horizon performance (NSE, KGE, RMSE, MAE, PCM, Skill vs Persistence)
  - Table 4: Multi-horizon breakdown (t+1, t+7, t+30)
  - Statistical significance via Moving-Block Bootstrap (95% CI)
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple

# Add package root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.dataset import fill_short_gaps_akima, prepare_basin_splits
from src.data_fetcher import generate_benchmark_basin_data, build_real_basin_dataset
from src.models import BiLSTMForecaster, CNNLSTMForecaster, TCNForecaster, GBTForecaster, persistence_forecast
from src.losses import PhysicsInformedHydrologicalLoss
from src.metrics import evaluate_forecasts, moving_block_bootstrap_diff, moving_block_bootstrap_pcm_diff, compute_nse
from src.physics import saxton_rawls_pedotransfer, compute_idc_rainfall, compute_transit_time


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float, float, float]:
    model.train()
    total_loss_accum = 0.0
    mse_accum = 0.0
    vadose_accum = 0.0
    mass_accum = 0.0
    count = 0
    
    for batch_x, batch_y, phys_meta in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        meta_device = {k: v.to(device) for k, v in phys_meta.items()}
        
        optimizer.zero_grad()
        preds = model(batch_x)
        
        loss, mse_l, vad_l, mass_l = criterion(preds, batch_y, meta_device)
        loss.backward()
        
        # Gradient norm clipping at 1.0 (Section 2.5)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        batch_size = batch_x.size(0)
        total_loss_accum += loss.item() * batch_size
        mse_accum += mse_l.item() * batch_size
        vadose_accum += vad_l.item() * batch_size
        mass_accum += mass_l.item() * batch_size
        count += batch_size
        
    return (
        total_loss_accum / count,
        mse_accum / count,
        vadose_accum / count,
        mass_accum / count
    )


def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> float:
    model.eval()
    val_loss = 0.0
    count = 0
    with torch.no_grad():
        for batch_x, batch_y, phys_meta in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            meta_device = {k: v.to(device) for k, v in phys_meta.items()}
            
            preds = model(batch_x)
            loss, _, _, _ = criterion(preds, batch_y, meta_device)
            val_loss += loss.item() * batch_x.size(0)
            count += batch_x.size(0)
    return val_loss / count if count > 0 else 0.0


def run_single_model(
    model_name: str,
    feature_set: str,
    loss_type: str,
    basin_df: pd.DataFrame,
    basin_params: Dict[str, float],
    device: torch.device,
    seed: int = 42,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1e-3,
    lambda1: float = 0.05,
    lambda2: float = 0.02,
    lookback_w: int = 30,
    eval_split: str = "test"
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    set_seed(seed)
    
    # Define features based on 2x2 ablation design
    raw_features = [
        'rainfall_mm', 'temp_c', 'rh_percent',
        'theta_layer1', 'theta_layer2', 'theta_layer3', 'theta_layer4',
        'depth_mbgl'
    ]
    physics_features = [
        'vpd_kpa', 'idc_delayed_rain', 'sand_fraction', 'clay_fraction',
        'theta_layer1', 'theta_layer2', 'theta_layer3', 'theta_layer4',
        'depth_mbgl'
    ]
    
    active_features = raw_features if feature_set == "raw" else physics_features
    depth_idx = active_features.index('depth_mbgl')
    
    # 1. Fill isolated gaps in depth using Akima 1D splines
    clean_df = basin_df.copy()
    clean_df['depth_mbgl'] = fill_short_gaps_akima(clean_df['depth_mbgl'], max_gap=3)
    
    # 2. Chronological 70/15/15 split & RobustScaler
    ds_train, ds_val, ds_test, scaler = prepare_basin_splits(
        clean_df,
        feature_cols=active_features,
        target_col='depth_mbgl',
        lookback_w=lookback_w,
        horizons=[1, 7, 30],
        theta_fc=basin_params['theta_fc']
    )
    
    eval_ds = ds_val if eval_split == "val" else ds_test
    
    # Extract unscaled eval arrays
    target_idx = active_features.index('depth_mbgl')
    scale = scaler.scale_[target_idx]
    center = scaler.center_[target_idx]
    y_true_mbgl = eval_ds.y.numpy() * scale + center
    h_prev_unscaled = eval_ds.phys_meta['h_prev'].numpy()
    theta_horizon_max = eval_ds.phys_meta['theta_horizon_max'].numpy()
    pers_pred_mbgl = persistence_forecast(h_prev_unscaled, num_horizons=3)
    eval_meta = {
        'h_prev': h_prev_unscaled,
        'theta_horizon_max': theta_horizon_max,
        'origin_unix': eval_ds.phys_meta['origin_unix'].numpy(),
        'ds_train': ds_train,
        'ds_eval': eval_ds,
        'scaler': scaler,
        'active_features': active_features
    }
    
    if model_name == "Persistence":
        metrics = evaluate_forecasts(
            y_true=y_true_mbgl, y_pred=pers_pred_mbgl, h_prev=h_prev_unscaled,
            theta_dry=theta_horizon_max, theta_fc=basin_params['theta_fc'],
            eps_h=0.01, persistence_pred=pers_pred_mbgl
        )
        return metrics, y_true_mbgl, pers_pred_mbgl, eval_meta

    if model_name == "GBT":
        gbt = GBTForecaster(depth_idx=depth_idx, random_state=seed)
        gbt.fit(ds_train.X.numpy(), ds_train.y.numpy())
        preds_scaled = gbt.predict(eval_ds.X.numpy())
        y_pred_mbgl = preds_scaled * scale + center
        metrics = evaluate_forecasts(
            y_true=y_true_mbgl, y_pred=y_pred_mbgl, h_prev=h_prev_unscaled,
            theta_dry=theta_horizon_max, theta_fc=basin_params['theta_fc'],
            eps_h=0.01, persistence_pred=pers_pred_mbgl
        )
        return metrics, y_true_mbgl, y_pred_mbgl, eval_meta

    train_loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(ds_val, batch_size=batch_size, shuffle=False)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False)
    
    input_dim = len(active_features)
    
    # Instantiate Model Backbone
    if model_name == "B0_CNNLSTM":
        model = CNNLSTMForecaster(input_dim=input_dim, depth_idx=depth_idx).to(device)
    elif model_name == "TCN":
        model = TCNForecaster(input_dim=input_dim, depth_idx=depth_idx).to(device)
    else:
        model = BiLSTMForecaster(input_dim=input_dim, hidden_dim=64, num_layers=2, depth_idx=depth_idx).to(device)
        
    l1 = lambda1 if loss_type == "PI_Loss" else 0.0
    l2 = lambda2 if loss_type == "PI_Loss" else 0.0
    criterion = PhysicsInformedHydrologicalLoss(
        lambda1=l1, lambda2=l2, eps_h=0.01, eps_s=20.0, Sy=basin_params['Sy']
    )
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    
    best_val_loss = float('inf')
    best_weights = None
    patience, patience_cnt = 12, 0
    
    for epoch in range(1, epochs + 1):
        train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device)
        scheduler.step()
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                break
                
    if best_weights is not None:
        model.load_state_dict(best_weights)
        
    model.eval()
    eval_preds_list = []
    with torch.no_grad():
        for bx, _, _ in eval_loader:
            eval_preds_list.append(model(bx.to(device)).cpu().numpy())
            
    eval_preds_scaled = np.concatenate(eval_preds_list, axis=0)
    y_pred_mbgl = eval_preds_scaled * scale + center
    
    metrics = evaluate_forecasts(
        y_true=y_true_mbgl,
        y_pred=y_pred_mbgl,
        h_prev=h_prev_unscaled,
        theta_dry=theta_horizon_max,
        theta_fc=basin_params['theta_fc'],
        eps_h=0.01,
        persistence_pred=pers_pred_mbgl
    )
    eval_meta['model'] = model
    return metrics, y_true_mbgl, y_pred_mbgl, eval_meta


def _load_cached_basin(cache_path: str, station_name: str, district: str, state: str, Sy: float) -> Tuple[pd.DataFrame, Dict[str, float]]:
    df = pd.read_csv(cache_path)
    df["date"] = pd.to_datetime(df["date"])
    sand = float(df["sand_fraction"].iloc[0])
    clay = float(df["clay_fraction"].iloc[0])
    silt = float(df["silt_fraction"].iloc[0])
    bd = float(df["bulk_density"].iloc[0])
    theta_s, theta_fc, ksat = saxton_rawls_pedotransfer(sand, clay, bd)
    params = {
        "station_name": station_name, "district": district, "state": state,
        "sand_fraction": sand, "clay_fraction": clay, "silt_fraction": silt,
        "bulk_density": bd, "theta_s": theta_s, "theta_fc": theta_fc,
        "ksat_mm_day": ksat, "Sy": Sy
    }
    return df, params


def _apply_idc_params(df: pd.DataFrame, params: Dict[str, float], alpha: float, eta: float, kappa: float) -> pd.DataFrame:
    out = df.copy()
    tv = (0.07 * out["theta_layer1"].values + 0.21 * out["theta_layer2"].values + 0.72 * out["theta_layer3"].values)
    depth_filled = out["depth_mbgl"].ffill().bfill().values
    out["idc_delayed_rain"] = compute_idc_rainfall(
        out["rainfall_mm"].values, depth_filled, tv,
        params["theta_s"], params["ksat_mm_day"],
        alpha=alpha, eta=eta, kappa=kappa, max_lag=60
    )
    return out


def main():
    parser = argparse.ArgumentParser(description="Physics-Informed Groundwater Forecasting Ablation")
    parser.add_argument("--epochs", type=int, default=35, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--seeds", type=int, default=5, help="Number of random seeds")
    parser.add_argument("--lambda1", type=float, default=0.50, help="Vadose penalty weight")
    parser.add_argument("--lambda2", type=float, default=0.01, help="Mass balance penalty weight")
    parser.add_argument("--lookback_w", type=int, default=30, help="Look-back window W")
    parser.add_argument("--alpha", type=float, default=2.0, help="IDC gamma shape alpha")
    parser.add_argument("--eta", type=float, default=2.0, help="Brooks-Corey exponent eta")
    parser.add_argument("--kappa", type=float, default=50.0, help="Field conductivity multiplier kappa")
    parser.add_argument("--data_mode", type=str, choices=["real", "benchmark"], default="real",
                        help="Data source: 'real' or 'benchmark'")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=======================================================")
    print(f" PHYSICS-INFORMED GROUNDWATER FORECASTING EXPERIMENT")
    print(f" Device: {device} | Epochs: {args.epochs} | Seeds: {args.seeds} | W={args.lookback_w}")
    print(f" IDC: alpha={args.alpha}, eta={args.eta}, kappa={args.kappa} | lambda1={args.lambda1}, lambda2={args.lambda2}")
    print(f"=======================================================\n")
    
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)
    
    if args.data_mode == "real":
        print("[1/3] Loading Observational Datasets (NWIC, NASA POWER, ERA5-Land, SoilGrids)...")
        cache_b = os.path.join(data_dir, "basin_b_maharashtra.csv")
        if os.path.exists(cache_b):
            print(f"  -> Loading cached Basin B from: {cache_b}")
            df_basin_b, params_b = _load_cached_basin(cache_b, "Achalpur_1", "Amravati", "Maharashtra", 0.025)
        else:
            df_basin_b, params_b = build_real_basin_dataset(
                station_name="Achalpur_1", district="Amravati", state="Maharashtra",
                resource_ids=["5b0a8a48-83cf-4ffd-8cf2-5e299e51dc60", "7a821ef4-b73b-4243-9a42-4f1a6f300230"],
                Sy=0.025, basin_label="Basin B (Maharashtra Clayey Basalt)"
            )
            df_basin_b.to_csv(cache_b, index=False)
            
        cache_a = os.path.join(data_dir, "basin_a_uttar_pradesh.csv")
        if os.path.exists(cache_a):
            print(f"  -> Loading cached Basin A from: {cache_a}")
            df_basin_a, params_a = _load_cached_basin(cache_a, "750523- Kakalpur PMS -Medium", "VARANASI", "Uttar Pradesh", 0.150)
        else:
            df_basin_a, params_a = build_real_basin_dataset(
                station_name="750523- Kakalpur PMS -Medium", district="VARANASI", state="Uttar Pradesh",
                resource_ids=["84bfda45-8ead-436d-9c8e-f7a93ee57522", "31c66a49-e110-405d-bcf0-a0ea0d9c8b0c"],
                Sy=0.150, basin_label="Basin A (UP Sandy Alluvium)"
            )
            df_basin_a.to_csv(cache_a, index=False)
    else:
        print("[1/3] Generating synthetic benchmark data for Basin A (Sand) and Basin B (Clay)...")
        df_basin_a, params_a = generate_benchmark_basin_data(basin_type="A", n_days=1826, seed=42)
        df_basin_b, params_b = generate_benchmark_basin_data(basin_type="B", n_days=1826, seed=99)

    df_basin_a = _apply_idc_params(df_basin_a, params_a, args.alpha, args.eta, args.kappa)
    df_basin_b = _apply_idc_params(df_basin_b, params_b, args.alpha, args.eta, args.kappa)
    
    print(f"  -> Basin A: Sand={params_a['sand_fraction']*100:.1f}%, Clay={params_a['clay_fraction']*100:.1f}%, theta_s={params_a['theta_s']:.3f}, theta_fc={params_a['theta_fc']:.3f}, Ksat={params_a['ksat_mm_day']:.1f} mm/d, Sy={params_a['Sy']}")
    print(f"  -> Basin B: Sand={params_b['sand_fraction']*100:.1f}%, Clay={params_b['clay_fraction']*100:.1f}%, theta_s={params_b['theta_s']:.3f}, theta_fc={params_b['theta_fc']:.3f}, Ksat={params_b['ksat_mm_day']:.1f} mm/d, Sy={params_b['Sy']}")
    
    configs = [
        {"name": "Persistence", "features": "raw", "loss": "LMSE", "model": "Persistence"},
        {"name": "B0 (CNN-LSTM)", "features": "raw", "loss": "LMSE", "model": "B0_CNNLSTM"},
        {"name": "GBT (HistGBR)", "features": "raw", "loss": "LMSE", "model": "GBT"},
        {"name": "TCN", "features": "raw", "loss": "LMSE", "model": "TCN"},
        {"name": "M1 (Baseline)", "features": "raw", "loss": "LMSE", "model": "BiLSTM"},
        {"name": "M2 (+Features)", "features": "physics", "loss": "LMSE", "model": "BiLSTM"},
        {"name": "M3 (+PI-Loss)", "features": "raw", "loss": "PI_Loss", "model": "BiLSTM"},
        {"name": "M4 (Proposed)", "features": "physics", "loss": "PI_Loss", "model": "BiLSTM"}
    ]
    
    basins = [("Basin A (UP Alluvium)", df_basin_a, params_a),
              ("Basin B (Maharashtra Clayey Basalt)", df_basin_b, params_b)]
    
    all_results = []
    bootstrap_rows = []
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)
    
    for basin_idx, (basin_label, b_df, b_params) in enumerate(basins):
        print(f"\n=======================================================")
        print(f" Running Experiments on: {basin_label}")
        print(f"=======================================================")
        
        mean_preds_by_model = {}
        shared_eval_meta = None
        y_true_ref = None
        
        for cfg in configs:
            print(f"  Training {cfg['name']} (Features={cfg['features']}, Loss={cfg['loss']})...")
            seed_metrics = []
            seed_preds = []
            n_seeds = 1 if cfg["model"] in ("Persistence", "GBT") else args.seeds
            
            for s in range(n_seeds):
                m, yt, yp, emeta = run_single_model(
                    model_name=cfg["model"],
                    feature_set=cfg["features"],
                    loss_type=cfg["loss"],
                    basin_df=b_df,
                    basin_params=b_params,
                    device=device,
                    seed=42 + s,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    lambda1=args.lambda1,
                    lambda2=args.lambda2,
                    lookback_w=args.lookback_w
                )
                seed_metrics.append(m)
                seed_preds.append(yp)
                y_true_ref = yt
                shared_eval_meta = emeta
                
            mean_preds_by_model[cfg["name"]] = np.mean(seed_preds, axis=0)
            
            keys = seed_metrics[0].keys()
            summary = {"Basin": basin_label, "Model": cfg["name"]}
            for k in keys:
                vals = [sm[k] for sm in seed_metrics]
                summary[f"{k}_mean"] = float(np.mean(vals))
                summary[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                
            all_results.append(summary)
            
            print(f"    --> t+1: NSE={summary['nse_t+1_mean']:.3f} ± {summary['nse_t+1_std']:.3f} | "
                  f"PCM={summary['pcm_t+1_mean']:.1f}% (Obs={summary['pcm_obs_t+1_mean']:.1f}%) | "
                  f"Skill={summary['skill_vs_persistence_t+1_mean']:.3f}")
            print(f"    --> t+7: NSE={summary['nse_t+7_mean']:.3f}, PCM={summary['pcm_t+7_mean']:.1f}% | "
                  f"t+30: NSE={summary['nse_t+30_mean']:.3f}, PCM={summary['pcm_t+30_mean']:.1f}%")

        # Paired Moving-Block Bootstrap 95% CIs vs M1 (Baseline)
        m1_preds = mean_preds_by_model["M1 (Baseline)"]
        h_prev = shared_eval_meta["h_prev"]
        th_hor = shared_eval_meta["theta_horizon_max"]
        for comp_name in ["M2 (+Features)", "M3 (+PI-Loss)", "M4 (Proposed)"]:
            comp_preds = mean_preds_by_model[comp_name]
            for h_idx, h in enumerate([1, 7, 30]):
                dnse, dnse_lo, dnse_hi = moving_block_bootstrap_diff(
                    y_true_ref[:, h_idx], m1_preds[:, h_idx], comp_preds[:, h_idx],
                    metric_fn=compute_nse, block_len=30, n_resamples=1000, seed=42
                )
                dpcm, dpcm_lo, dpcm_hi = moving_block_bootstrap_pcm_diff(
                    m1_preds[:, h_idx] - h_prev, comp_preds[:, h_idx] - h_prev,
                    th_hor[:, h_idx], b_params["theta_fc"], eps_h=0.01,
                    block_len=30, n_resamples=1000, seed=42
                )
                bootstrap_rows.append({
                    "Basin": basin_label, "Comparison": f"{comp_name} vs M1", "Horizon": f"t+{h}",
                    "delta_nse_mean": dnse, "delta_nse_ci_low": dnse_lo, "delta_nse_ci_high": dnse_hi,
                    "delta_pcm_mean": dpcm, "delta_pcm_ci_low": dpcm_lo, "delta_pcm_ci_high": dpcm_hi
                })

        # Save test predictions for plotting real hydrographs (Fig. 5)
        tag = "basin_a" if basin_idx == 0 else "basin_b"
        np.savez(
            os.path.join(out_dir, f"test_predictions_{tag}.npz"),
            y_true=y_true_ref,
            h_prev=h_prev,
            theta_horizon_max=th_hor,
            origin_unix=shared_eval_meta["origin_unix"],
            theta_fc=np.array([b_params["theta_fc"]]),
            **{k.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus").replace("-", "_"): v
               for k, v in mean_preds_by_model.items()}
        )

    res_df = pd.DataFrame(all_results)
    boot_df = pd.DataFrame(bootstrap_rows)
    
    print("\n\n" + "="*80)
    print(" TABLE 3: TEST-PERIOD RESULTS AT t+1 DAY HORIZON (Mean ± Std over Seeds)")
    print("="*80)
    table3_cols = ["Basin", "Model", "nse_t+1_mean", "rmse_t+1_mean", "mae_t+1_mean", "pcm_t+1_mean", "skill_vs_persistence_t+1_mean"]
    print(res_df[table3_cols].to_string(index=False))
    
    print("\n\n" + "="*80)
    print(" TABLE 4: MULTI-HORIZON BREAKDOWN (NSE & PCM across Horizons)")
    print("="*80)
    table4_cols = ["Basin", "Model", "nse_t+1_mean", "nse_t+7_mean", "nse_t+30_mean", "pcm_t+1_mean", "pcm_t+7_mean", "pcm_t+30_mean"]
    print(res_df[table4_cols].to_string(index=False))
    
    out_csv = os.path.join(out_dir, "ablation_results.csv")
    boot_csv = os.path.join(out_dir, "bootstrap_cis.csv")
    res_df.to_csv(out_csv, index=False)
    boot_df.to_csv(boot_csv, index=False)
    print(f"\n[OK] Results exported to: {out_csv} and {boot_csv}")


if __name__ == "__main__":
    main()
