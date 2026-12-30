# Physics-Informed Deep Learning for Multi-Horizon Groundwater Table Forecasting

Official implementation of the research paper:

> **Physics-Informed Deep Learning for Multi-Horizon Groundwater Table Forecasting: Soil-Texture-Conditioned Infiltration Delay and Vadose-Zone Consistency Constraints**  
> *Naman Shah, Sanika Pardeshi, and Onkar Allewar*

---

## Overview

Purely data-driven deep learning models for groundwater table forecasting often violate basic hydrological physics—for example, predicting water-table rises during prolonged dry spells when the vadose zone is below field capacity. This repository implements a **2 × 2 physics-informed ablation framework** evaluated across two contrasting Indian hydrogeological basins:

- **Basin A — Uttar Pradesh (Alluvium):** Rapid-drainage sandy/loamy alluvial aquifer.
- **Basin B — Maharashtra (Clayey Basalt):** Slow-drainage clayey basaltic aquifer.

The framework combines **soil-texture-conditioned infiltration delay features (IDC)** with a **differentiable Physics-Informed Hydrological Loss (PI-Loss)** and evaluates multi-horizon predictions at $t+1$, $t+7$, and $t+30$ days alongside physical consistency and SHAP explainability diagnostics.

---

## Key Components

### 1. Infiltration Delay Convolution (IDC)
A causal rainfall convolution whose gamma-kernel rate $\beta_\tau$ is derived from gravity-drainage physics and SoilGrids pedotransfer estimates (Saxton–Rawls & Brooks–Corey):

$$\bar{\tau}_\tau = \text{clip}\left( \frac{d_{\tau-1}}{K_{\text{sat}} (\theta_\tau / \theta_s)^\eta},\ \tau_{\min} = 0.5,\ \tau_{\max} = 60.0 \right), \qquad \beta_\tau = \frac{\alpha}{\bar{\tau}_\tau}$$

$$I_{\text{delayed}}(t) = \sum_{\tau \le t} P(\tau)\, g(t - \tau;\, \alpha, \beta_\tau)$$

### 2. Physics-Informed Hydrological Loss (PI-Loss)
$$L_{\text{total}} = L_{\text{MSE}} + \lambda_1 L_{\text{vadose}} + \lambda_2 L_{\text{mass}}$$

- **Vadose-Zone Admissibility Barrier** penalizes unphysical predicted water-table rises when soil moisture is below field capacity ($\theta_t < \theta_{\text{fc}}$):
  $$L_{\text{vadose}} = \frac{1}{N} \sum_t \text{ReLU}(-\Delta \hat{h}_t - \varepsilon_h) \cdot \delta_t, \qquad \delta_t = \max\left(0, \frac{\theta_{\text{fc}} - \theta_t}{\theta_{\text{fc}}}\right)$$

- **Aquifer Mass-Balance Barrier** enforces storage changes against net cumulative meteorological forcing:
  $$\Delta S_t = 1000 \cdot S_y \cdot (\hat{h}_{t-W} - \hat{h}_t) \ [\text{mm}], \qquad B_t = \sum_{\tau=t-W-L}^t (P_\tau - ET_{a,\tau})$$
  $$L_{\text{mass}} = \frac{1}{N} \sum_t \text{ReLU}(\Delta S_t - B_t - \varepsilon_S)$$

### 3. Auditable Diagnostics & Explainability
- **Physical Consistency Metric (PCM):** Percentage of predicted water-table rises occurring under dry vadose moisture conditions ($\theta < \theta_{\text{fc}}$) — lower is more physically admissible.
- **Skill Score vs Persistence (SS):** $SS = 1 - \frac{\text{MSE}_{\text{model}}}{\text{MSE}_{\text{persistence}}}$.
- **SHAP Attribution Metrics:**
  - **Attribution Lag Centroid (ALC):** Weighted mean lag (days) of rainfall/IDC attributions.
  - **Depth Attribution Index (DAI):** Fraction of soil-moisture attribution concentrated in deeper root/vadose layers.

---

## Repository Structure

```text
.
├── data/
│   ├── basin_a_uttar_pradesh.csv       # Basin A (UP Alluvium) dataset
│   └── basin_b_maharashtra.csv         # Basin B (Maharashtra Clayey Basalt) dataset
├── src/
│   ├── __init__.py
│   ├── physics.py                      # VPD, ET0, Saxton-Rawls PTFs, Brooks-Corey, IDC Gamma kernels
│   ├── dataset.py                      # Akima spline gap filler, 70/15/15 chronological split, sliding windows
│   ├── data_fetcher.py                 # NASA POWER & SoilGrids REST clients + benchmark generator
│   ├── models.py                       # BiLSTM (M1-M4), TCN, CNN-LSTM (B0), GBT (HistGBR), Persistence
│   ├── losses.py                       # Differentiable PI-Loss (L_vadose + L_mass)
│   └── metrics.py                      # NSE, KGE, RMSE, MAE, PCM, Moving-Block Bootstrap CIs
├── results/
│   ├── figures/
│   │   ├── fig5_hydrograph.png         # Test-period hydrograph comparison (Basin B)
│   │   ├── fig6_shap_alc.png           # SHAP Attribution Lag Centroid (ALC) & Depth Attribution (DAI)
│   │   └── fig7_sensitivity.png        # Hyperparameter sensitivity heatmap
│   ├── ablation_results.csv            # 2x2 ablation + baseline metrics across horizons
│   ├── bootstrap_cis.csv               # Moving-block bootstrap 95% CIs (ΔNSE, ΔPCM)
│   ├── lookback_w60_results.csv        # 60-day look-back sensitivity results
│   ├── sensitivity_grid.csv            # λ1 / λ2 validation sensitivity grid
│   ├── shap_profiles.csv               # Lag- and depth-resolved SHAP attribution profiles
│   ├── shap_summary.json               # Summary ALC/DAI metrics with CIs and p-values
│   ├── test_predictions_basin_a.npz    # Saved test-set predictions (Basin A)
│   └── test_predictions_basin_b.npz    # Saved test-set predictions (Basin B)
├── run_experiment.py                   # Main 2x2 ablation runner across Basin A and Basin B
├── run_extra_analyses.py               # W=60 sensitivity, λ grid search, and SHAP analyses
├── generate_paper_figures.py           # Reproduces Figures 5, 6, and 7 from results/
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

Python 3.10+ is recommended.

```bash
git clone https://github.com/naman-shah1/Physics-Informed-Deep-Learning-for-Multi-Horizon-Groundwater-Table.git
cd Physics-Informed-Deep-Learning-for-Multi-Horizon-Groundwater-Table

python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## Usage

### 1. Run the Main 2 × 2 Ablation Experiment

```bash
# Quick test run (10 epochs, 1 seed)
python run_experiment.py --epochs 10 --seeds 1

# Full statistical experiment (30 epochs, 3 seeds)
python run_experiment.py --epochs 30 --seeds 3 --lambda1 0.15 --lambda2 0.05
```

### 2. Run Supplementary Analyses (W=60 Sensitivity, Hyperparameter Grid & SHAP)

```bash
python run_extra_analyses.py
```

### 3. Regenerate Paper Figures

```bash
python generate_paper_figures.py
```

---

## Summary of Experimental Results

Mean metrics across seeds from [`results/ablation_results.csv`](results/ablation_results.csv). Lower PCM (%) indicates fewer unphysical rises under dry vadose conditions.

### Basin A — Uttar Pradesh (Alluvium)

| Model | Overall NSE | `t+1` NSE | `t+1` RMSE | `t+1` PCM (%) | `t+7` NSE | `t+7` PCM (%) | `t+30` NSE | `t+30` PCM (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence | 0.794 | 0.995 | 0.022 | 0.0 | 0.927 | 0.0 | 0.233 | 0.0 |
| B0 (CNN-LSTM) | 0.592 | 0.962 | 0.051 | 44.3 | 0.883 | 50.0 | -0.524 | 51.4 |
| GBT (HistGBR) | -17.556 | 0.835 | 0.124 | 78.6 | 0.867 | 2.4 | -79.431 | 100.0 |
| TCN | -0.065 | 0.500 | 0.193 | 79.0 | 0.645 | 42.9 | -2.273 | 74.3 |
| M1 (Baseline BiLSTM) | 0.848 | 0.988 | 0.032 | 40.5 | 0.946 | 20.0 | 0.446 | 21.0 |
| M2 (+IDC Features) | 0.306 | 0.982 | 0.038 | 18.1 | 0.898 | 32.4 | -1.828 | 57.1 |
| **M3 (+PI-Loss)** | **0.857** | 0.984 | 0.037 | **0.0** | **0.966** | **4.3** | **0.460** | **16.2** |
| M4 (Proposed: IDC + PI-Loss) | 0.321 | 0.963 | 0.057 | **0.0** | 0.948 | 29.5 | -1.815 | 57.6 |

### Basin B — Maharashtra (Clayey Basalt)

| Model | Overall NSE | `t+1` NSE | `t+1` RMSE | `t+1` PCM (%) | `t+7` NSE | `t+7` PCM (%) | `t+30` NSE | `t+30` PCM (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence | 0.668 | 0.769 | 5.760 | 0.0 | 0.716 | 0.0 | 0.506 | 0.0 |
| B0 (CNN-LSTM) | 0.675 | 0.769 | 5.768 | 50.0 | 0.717 | 31.0 | 0.526 | 47.5 |
| GBT (HistGBR) | 0.428 | 0.726 | 6.282 | 45.7 | 0.390 | 59.6 | 0.156 | 62.4 |
| TCN | 0.669 | 0.785 | 5.563 | 49.0 | 0.694 | 48.8 | 0.516 | 55.0 |
| M1 (Baseline BiLSTM) | 0.674 | 0.769 | 5.764 | 36.4 | 0.714 | 14.7 | 0.526 | 23.1 |
| **M2 (+IDC Features)** | **0.682** | 0.770 | 5.757 | 55.3 | **0.720** | 50.6 | **0.543** | 30.6 |
| M3 (+PI-Loss) | 0.676 | 0.769 | 5.763 | **2.8** | 0.715 | **2.2** | 0.533 | **19.1** |
| **M4 (Proposed: IDC + PI-Loss)** | 0.681 | 0.770 | 5.756 | **5.2** | **0.720** | **14.5** | 0.540 | 22.0 |

### SHAP Temporal Lag Differentiation (`results/shap_summary.json`)

| Model | Basin A ALC (days) | Basin B ALC (days) | ΔALC (B − A) | *p*-value |
| :--- | :---: | :---: | :---: | :---: |
| M3 (+PI-Loss) | 3.07 | 3.02 | −0.05 | 0.55 |
| **M4 (Proposed: IDC + PI-Loss)** | **2.52** | **6.40** | **+3.88** (95% CI [3.59, 4.15]) | **< 0.001** |

---

## Key Figures

### Test-Period Hydrograph (Basin B)
![Test-Period Hydrograph for Basin B](results/figures/fig5_hydrograph.png)

### SHAP Attribution Lag Centroid (ALC) & Depth Attribution
![SHAP ALC and DAI Comparison](results/figures/fig6_shap_alc.png)

### Hyperparameter Sensitivity ($\lambda_1$, $\lambda_2$)
![Hyperparameter Sensitivity](results/figures/fig7_sensitivity.png)

---

## Citation

If you use this code or dataset in your research, please cite:

```bibtex
@misc{shah2026pidl_groundwater,
  title  = {Physics-Informed Deep Learning for Multi-Horizon Groundwater Table Forecasting: Soil-Texture-Conditioned Infiltration Delay and Vadose-Zone Consistency Constraints},
  author = {Shah, Naman and Pardeshi, Sanika and Allewar, Onkar},
  year   = {2026},
  url    = {https://github.com/naman-shah1/Physics-Informed-Deep-Learning-for-Multi-Horizon-Groundwater-Table}
}
```
