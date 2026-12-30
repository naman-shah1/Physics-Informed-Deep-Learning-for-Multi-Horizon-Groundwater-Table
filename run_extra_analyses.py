"""
Runs the supplementary analyses required for the paper:
  1. 60-day look-back (W=60) sensitivity across M1-M4 (5 seeds) -> results/lookback_w60_results.csv
  2. Validation hyperparameter sensitivity grid including lambda2=0.01 -> results/sensitivity_grid.csv
  3. Real SHAP temporal & depth attribution analysis (M3 and M4, Basin A vs Basin B)
     with bootstrap 95% CIs and p-values for ALC and DAI -> results/shap_profiles.csv, results/shap_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import shap

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(ROOT_DIR)
from run_experiment import _load_cached_basin, _apply_idc_params, run_single_model


def bootstrap_alc_dai(attr_rain: np.ndarray, attr_sm: np.ndarray, n_boot: int = 1000, seed: int = 42):
    rng = np.random.RandomState(seed)
    N, W = attr_rain.shape
    lags = np.arange(1, W + 1, dtype=np.float64)

    def _calc(idx):
        ar = attr_rain[idx].mean(axis=0)
        alc = float(np.sum(lags * ar) / np.maximum(np.sum(ar), 1e-12))
        sm = attr_sm[idx].sum(axis=1).mean(axis=0)
        dai = float((sm[2] + sm[3]) / np.maximum(np.sum(sm), 1e-12))
        return alc, dai

    alc_pt, dai_pt = _calc(np.arange(N))
    alc_samples = np.empty(n_boot, dtype=np.float64)
    dai_samples = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.randint(0, N, size=N)
        alc_samples[b], dai_samples[b] = _calc(idx)
    return alc_pt, dai_pt, alc_samples, dai_samples


def compute_shap_for_model(model: torch.nn.Module, X_train: np.ndarray, X_test: np.ndarray, seed: int = 42):
    model_cpu = model.cpu().eval()
    rng = np.random.RandomState(seed)
    bg_n = min(64, len(X_train))
    bg_idx = rng.choice(len(X_train), size=bg_n, replace=False)
    bg = torch.tensor(X_train[bg_idx], dtype=torch.float32)
    xt = torch.tensor(X_test, dtype=torch.float32)

    class Horizon0Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, x):
            return self.m(x)[:, 0:1]

    wrapped = Horizon0Wrapper(model_cpu)
    explainer = shap.GradientExplainer(wrapped, bg)
    shap_vals = explainer.shap_values(xt, nsamples=100)
    sv = np.array(shap_vals)
    if sv.ndim == 4:
        sv = sv[..., 0]
    return np.abs(sv)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = os.path.join(ROOT_DIR, "data")
    out_dir = os.path.join(ROOT_DIR, "results")
    os.makedirs(out_dir, exist_ok=True)

    df_a, p_a = _load_cached_basin(os.path.join(data_dir, "basin_a_uttar_pradesh.csv"), "750523- Kakalpur PMS -Medium", "VARANASI", "Uttar Pradesh", 0.150)
    df_b, p_b = _load_cached_basin(os.path.join(data_dir, "basin_b_maharashtra.csv"), "Achalpur_1", "Amravati", "Maharashtra", 0.025)
    df_a = _apply_idc_params(df_a, p_a, 2.0, 2.0, 50.0)
    df_b = _apply_idc_params(df_b, p_b, 2.0, 2.0, 50.0)

    # 1. W=60 Look-back sensitivity study (M1 - M4, 5 seeds)
    print("\n=== [1/3] Running W=60 Look-Back Sensitivity (5 seeds) ===")
    w60_rows = []
    configs = [
        {"name": "M1 (Baseline)", "features": "raw", "loss": "LMSE"},
        {"name": "M2 (+Features)", "features": "physics", "loss": "LMSE"},
        {"name": "M3 (+PI-Loss)", "features": "raw", "loss": "PI_Loss"},
        {"name": "M4 (Proposed)", "features": "physics", "loss": "PI_Loss"},
    ]
    for basin_label, bdf, bp in [("Basin A (UP Alluvium)", df_a, p_a), ("Basin B (Maharashtra Clayey Basalt)", df_b, p_b)]:
        for cfg in configs:
            s_mets = []
            for s in range(5):
                m, _, _, _ = run_single_model(
                    "BiLSTM", cfg["features"], cfg["loss"], bdf, bp, device,
                    seed=42 + s, epochs=35, lambda1=0.50, lambda2=0.01, lookback_w=60
                )
                s_mets.append(m)
            row = {"Basin": basin_label, "Model": cfg["name"], "W": 60}
            for k in s_mets[0].keys():
                vals = [x[k] for x in s_mets]
                row[f"{k}_mean"] = float(np.mean(vals))
                row[f"{k}_std"] = float(np.std(vals, ddof=1))
            w60_rows.append(row)
            print(f"  {basin_label} | {cfg['name']}: NSE1={row['nse_t+1_mean']:.3f}±{row['nse_t+1_std']:.3f}, PCM1={row['pcm_t+1_mean']:.1f}%")
    pd.DataFrame(w60_rows).to_csv(os.path.join(out_dir, "lookback_w60_results.csv"), index=False)

    # 2. Complete Validation Sensitivity Grid (lambda1 x lambda2 including 0.01)
    print("\n=== [2/3] Running Complete Validation Sensitivity Grid ===")
    grid_rows = []
    for l1 in [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.50]:
        for l2 in [0.0, 0.01, 0.02, 0.05, 0.10]:
            loss_t = "LMSE" if (l1 == 0.0 and l2 == 0.0) else "PI_Loss"
            ma, _, _, _ = run_single_model("BiLSTM", "physics", loss_t, df_a, p_a, device, seed=42, epochs=35, lambda1=l1, lambda2=l2, eval_split="val")
            mb, _, _, _ = run_single_model("BiLSTM", "physics", loss_t, df_b, p_b, device, seed=42, epochs=35, lambda1=l1, lambda2=l2, eval_split="val")
            grid_rows.append({
                "lambda1": l1, "lambda2": l2,
                "A_val_nse1": ma["nse_t+1"], "A_val_nse_all": ma["overall_nse"], "A_val_rmse1": ma["rmse_t+1"], "A_val_pcm1": ma["pcm_t+1"], "A_val_pcm7": ma["pcm_t+7"], "A_val_pcm30": ma["pcm_t+30"],
                "B_val_nse1": mb["nse_t+1"], "B_val_nse_all": mb["overall_nse"], "B_val_rmse1": mb["rmse_t+1"], "B_val_pcm1": mb["pcm_t+1"], "B_val_pcm7": mb["pcm_t+7"], "B_val_pcm30": mb["pcm_t+30"],
            })
    pd.DataFrame(grid_rows).to_csv(os.path.join(out_dir, "sensitivity_grid.csv"), index=False)

    # 3. SHAP Attribution Analysis (M3 and M4, Basin A vs Basin B)
    print("\n=== [3/3] Running SHAP Attribution Analysis (M3 and M4) ===")
    shap_summary = {}
    profile_rows = []

    for model_tag, feat_set in [("M3", "raw"), ("M4", "physics")]:
        basin_stats = {}
        for tag, bdf, bp in [("Basin_A", df_a, p_a), ("Basin_B", df_b, p_b)]:
            _, _, _, emeta = run_single_model(
                "BiLSTM", feat_set, "PI_Loss", bdf, bp, device,
                seed=42, epochs=35, lambda1=0.50, lambda2=0.01, lookback_w=30, eval_split="test"
            )
            sv = compute_shap_for_model(
                emeta["model"], emeta["ds_train"].X.numpy(), emeta["ds_eval"].X.numpy(), seed=42
            )
            feats = emeta["active_features"]
            sv_rev = sv[:, ::-1, :]  # lag k = 1..30

            rain_col = "rainfall_mm" if feat_set == "raw" else "idc_delayed_rain"
            rain_idx = feats.index(rain_col)
            sm_indices = [feats.index(f"theta_layer{i}") for i in range(1, 5)]

            attr_rain = sv_rev[:, :, rain_idx]
            attr_sm = sv_rev[:, :, sm_indices]

            alc_pt, dai_pt, alc_boot, dai_boot = bootstrap_alc_dai(attr_rain, attr_sm, n_boot=1000, seed=42)

            total_attr = np.sum(sv_rev)
            rain_share = float(np.sum(attr_rain) / max(total_attr, 1e-12))
            sm_shares = (np.sum(attr_sm, axis=(0, 1)) / max(np.sum(attr_sm), 1e-12)).tolist()

            basin_stats[tag] = {
                "alc": alc_pt,
                "alc_ci": [float(np.percentile(alc_boot, 2.5)), float(np.percentile(alc_boot, 97.5))],
                "dai": dai_pt,
                "dai_ci": [float(np.percentile(dai_boot, 2.5)), float(np.percentile(dai_boot, 97.5))],
                "rain_or_idc_share": rain_share,
                "sm_layer_shares": sm_shares,
                "alc_boot": alc_boot,
                "dai_boot": dai_boot
            }

            mean_lag_profile = attr_rain.mean(axis=0)
            norm_profile = mean_lag_profile / max(mean_lag_profile.sum(), 1e-12)
            for lag_k in range(1, 31):
                profile_rows.append({
                    "model": model_tag, "basin": tag, "lag_day": lag_k,
                    "mean_abs_shap": float(mean_lag_profile[lag_k - 1]),
                    "normalized_shap": float(norm_profile[lag_k - 1])
                })

        dalc_boot = basin_stats["Basin_B"]["alc_boot"] - basin_stats["Basin_A"]["alc_boot"]
        ddai_boot = basin_stats["Basin_B"]["dai_boot"] - basin_stats["Basin_A"]["dai_boot"]
        p_alc = float(2.0 * min(np.mean(dalc_boot <= 0), np.mean(dalc_boot >= 0)))
        p_dai = float(2.0 * min(np.mean(ddai_boot <= 0), np.mean(ddai_boot >= 0)))

        for t in ("Basin_A", "Basin_B"):
            basin_stats[t].pop("alc_boot")
            basin_stats[t].pop("dai_boot")

        shap_summary[model_tag] = {
            "Basin_A": basin_stats["Basin_A"],
            "Basin_B": basin_stats["Basin_B"],
            "delta_alc": float(basin_stats["Basin_B"]["alc"] - basin_stats["Basin_A"]["alc"]),
            "delta_alc_ci": [float(np.percentile(dalc_boot, 2.5)), float(np.percentile(dalc_boot, 97.5))],
            "delta_alc_p": p_alc,
            "delta_dai": float(basin_stats["Basin_B"]["dai"] - basin_stats["Basin_A"]["dai"]),
            "delta_dai_ci": [float(np.percentile(ddai_boot, 2.5)), float(np.percentile(ddai_boot, 97.5))],
            "delta_dai_p": p_dai,
        }
        print(
            f"  {model_tag}: ALC_A={basin_stats['Basin_A']['alc']:.2f}d, ALC_B={basin_stats['Basin_B']['alc']:.2f}d, "
            f"dALC={shap_summary[model_tag]['delta_alc']:.2f}d (p={p_alc:.4f}) | "
            f"DAI_A={basin_stats['Basin_A']['dai']:.3f}, DAI_B={basin_stats['Basin_B']['dai']:.3f}, "
            f"dDAI={shap_summary[model_tag]['delta_dai']:.3f} (p={p_dai:.4f})"
        )

    pd.DataFrame(profile_rows).to_csv(os.path.join(out_dir, "shap_profiles.csv"), index=False)
    with open(os.path.join(out_dir, "shap_summary.json"), "w") as f:
        json.dump(shap_summary, f, indent=2)
    print("\n[OK] Extra analyses saved to results/")


if __name__ == "__main__":
    main()
