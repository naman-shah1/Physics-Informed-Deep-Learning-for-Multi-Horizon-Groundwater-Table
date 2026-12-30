"""
Generates Figures 5, 6, and 7 directly from experimental outputs in results/.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(ROOT_DIR, "results")
FIG_DIR = os.path.join(RES_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10.5,
    "font.family": "sans-serif",
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
})

# ==============================================================================
# Figure 5: Real 146-day Test-Period Hydrograph for Basin B
# ==============================================================================
d_b = np.load(os.path.join(RES_DIR, "test_predictions_basin_b.npz"))
dates = pd.to_datetime(d_b["origin_unix"], unit="s")
y_true = d_b["y_true"][:, 0]
h_prev = d_b["h_prev"]
m1 = d_b["M1_Baseline"][:, 0]
m4 = d_b["M4_Proposed"][:, 0]
theta = d_b["theta_horizon_max"][:, 0]
theta_fc = float(d_b["theta_fc"][0])

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.6, 1.1]})

ax1.plot(dates, y_true, color="#111111", linewidth=2.0, label="Observed $h_t$")
ax1.plot(dates, m1, color="#d95f02", linestyle="--", linewidth=1.6, alpha=0.9, label="M1 Baseline ($L_{MSE}$)")
ax1.plot(dates, m4, color="#1b4f72", linewidth=1.8, alpha=0.9, label="M4 Proposed (IDC + PI-Loss)")

# Highlight days where M1 predicts inadmissible dry-soil rise while M4 stays admissible
m1_viol = ((m1 - h_prev) < -0.01) & (theta < theta_fc)
m4_viol = ((m4 - h_prev) < -0.01) & (theta < theta_fc)
suppressed = m1_viol & (~m4_viol)
for dt_i, flag in zip(dates, suppressed):
    if flag:
        ax1.axvspan(dt_i - pd.Timedelta(hours=12), dt_i + pd.Timedelta(hours=12), color="#f8c6c2", alpha=0.45, linewidth=0)
# Dummy patch for legend
ax1.axvspan(dates[0], dates[0], color="#f8c6c2", alpha=0.6, label="M1 dry-soil rise suppressed by M4")

ax1.invert_yaxis()
ax1.set_ylabel("Depth to Water Table (m bgl)\n[Inverted: Up = Rise]")
ax1.set_title("Basin B (Amravati, Maharashtra) Test-Period Hydrograph (146 Test Windows, t+1 d)", fontweight="bold")
ax1.grid(True, linestyle="--", alpha=0.4)
ax1.legend(loc="lower left", frameon=True, ncol=2)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

ax2.plot(dates, theta, color="#238b45", linewidth=1.8, label=r"Vadose Moisture $\theta_{0-100\,\mathrm{cm}}$")
ax2.axhline(theta_fc, color="#b30000", linestyle=":", linewidth=1.8, label=rf"Field Capacity $\theta_{{fc}} = {theta_fc:.3f}$")
ax2.fill_between(dates, theta, theta_fc, where=(theta < theta_fc), color="#fee0d2", alpha=0.65, label=r"Moisture Deficit ($\theta < \theta_{fc}$)")
ax2.set_ylabel(r"$\theta$ (m$^3$/m$^3$)")
ax2.set_xlabel("Forecast Origin Date")
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax2.grid(True, linestyle="--", alpha=0.4)
ax2.legend(loc="upper right", frameon=True, ncol=2)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig5_hydrograph.png"), dpi=300)
plt.close(fig)

# ==============================================================================
# Figure 6: Real SHAP Attribution Profiles & ALC / DAI Comparison
# ==============================================================================
prof = pd.read_csv(os.path.join(RES_DIR, "shap_profiles.csv"))
with open(os.path.join(RES_DIR, "shap_summary.json")) as f:
    ssum = json.load(f)

fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.8), sharex=True, sharey="row")
panel_cfg = [
    (0, 0, "M3", "Basin_A", "M3 (Raw $P$): Basin A — Varanasi ($K_{sat}=253.1$ mm/d)", "#d95f02"),
    (0, 1, "M3", "Basin_B", "M3 (Raw $P$): Basin B — Amravati ($K_{sat}=8.0$ mm/d)", "#1b4f72"),
    (1, 0, "M4", "Basin_A", "M4 (IDC $I_{delayed}$): Basin A — Varanasi ($K_{sat}=253.1$ mm/d)", "#d95f02"),
    (1, 1, "M4", "Basin_B", "M4 (IDC $I_{delayed}$): Basin B — Amravati ($K_{sat}=8.0$ mm/d)", "#1b4f72"),
]

for r, c, mod, bas, title, col in panel_cfg:
    ax = axes[r, c]
    sub = prof[(prof["model"] == mod) & (prof["basin"] == bas)].sort_values("lag_day")
    alc = ssum[mod][bas]["alc"]
    dai = ssum[mod][bas]["dai"]
    ax.bar(sub["lag_day"], sub["normalized_shap"], color=col, alpha=0.82, edgecolor="#222222", linewidth=0.5, width=0.8)
    ax.axvline(alc, color="#990000", linestyle="--", linewidth=2.0, label=f"ALC = {alc:.2f} d\nDAI = {dai:.3f}")
    ax.set_title(title, fontweight="bold", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if c == 0:
        ax.set_ylabel("Normalized $|\\mathrm{SHAP}|$")
    if r == 1:
        ax.set_xlabel("Lag $k$ Before Forecast Origin (days)")
        ax.set_xlim(0.2, 30.8)

fig.suptitle(
    f"SHAP Temporal Attribution: M3 ($\\Delta$ALC = {ssum['M3']['delta_alc']:.2f} d, $p={ssum['M3']['delta_alc_p']:.2f}$) "
    f"vs. M4 ($\\Delta$ALC = +{ssum['M4']['delta_alc']:.2f} d, $p<0.001$)",
    fontweight="bold", fontsize=12
)
plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(FIG_DIR, "fig6_shap_alc.png"), dpi=300)
plt.close(fig)

# ==============================================================================
# Figure 7: Validation Hyperparameter Sensitivity Grid (lambda1 x lambda2)
# ==============================================================================
grid = pd.read_csv(os.path.join(RES_DIR, "sensitivity_grid.csv"))
l1_vals = sorted(grid["lambda1"].unique())
l2_vals = sorted(grid["lambda2"].unique())

piv_b_nse = grid.pivot(index="lambda1", columns="lambda2", values="B_val_nse1").loc[l1_vals, l2_vals]
piv_b_pcm7 = grid.pivot(index="lambda1", columns="lambda2", values="B_val_pcm7").loc[l1_vals, l2_vals]
piv_a_nse = grid.pivot(index="lambda1", columns="lambda2", values="A_val_nse1").loc[l1_vals, l2_vals]

fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(13.5, 4.6))

def draw_heatmap(ax, piv, title, cmap, vmin, vmax, fmt="{:.3f}"):
    im = ax.imshow(piv.values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
    ax.set_xticks(range(len(l2_vals)))
    ax.set_xticklabels([f"{v:.2f}" for v in l2_vals])
    ax.set_yticks(range(len(l1_vals)))
    ax.set_yticklabels([f"{v:.2f}" for v in l1_vals])
    ax.set_xlabel(r"Mass-Balance Weight $\lambda_2$")
    ax.set_title(title, fontweight="bold", fontsize=10.5)
    for i in range(len(l1_vals)):
        for j in range(len(l2_vals)):
            val = piv.values[i, j]
            txt_col = "white" if (val < (vmin + vmax) * 0.45 and cmap != "YlOrRd") or (val > (vmin + vmax) * 0.65 and cmap == "YlOrRd") else "black"
            ax.text(j, i, fmt.format(val), ha="center", va="center", fontsize=8, color=txt_col)
    # Highlight selected (lambda1=0.50, lambda2=0.01)
    si = l1_vals.index(0.50)
    sj = l2_vals.index(0.01)
    rect = plt.Rectangle((sj - 0.5, si - 0.5), 1, 1, fill=False, edgecolor="#00e5ff", linewidth=2.5)
    ax.add_patch(rect)
    return im

draw_heatmap(ax_a, piv_a_nse, "Basin A: Validation NSE (t+1)", "viridis", -1.5, 0.6)
ax_a.set_ylabel(r"Vadose Weight $\lambda_1$")
draw_heatmap(ax_b, piv_b_nse, "Basin B: Validation NSE (t+1)", "viridis", 0.79, 0.84)
draw_heatmap(ax_c, piv_b_pcm7, "Basin B: Validation PCM at t+7 (%)", "YlOrRd", 0.0, 20.0, fmt="{:.1f}")

fig.suptitle(r"Validation Sensitivity Grid over $(\lambda_1, \lambda_2)$ — Selected Optimum: $(\lambda_1=0.50, \lambda_2=0.01)$", fontweight="bold", fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(os.path.join(FIG_DIR, "fig7_sensitivity.png"), dpi=300)
plt.close(fig)

print("Generated Fig 5, 6, 7 in", FIG_DIR)
