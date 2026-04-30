"""
Script 2: Quality Control & Normalization
==========================================
- Library size / sequencing depth QC
- Low-count gene filtering
- CPM & log-CPM normalization
- PCA for sample clustering
- Saves QC figures + normalized matrix
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings, os
warnings.filterwarnings("ignore")

os.makedirs("results/figures", exist_ok=True)
os.makedirs("results/tables",  exist_ok=True)
os.makedirs("data/processed",  exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})

# ── Load data ──────────────────────────────────────────────────────────
counts   = pd.read_csv("data/raw/raw_counts.csv", index_col=0)
metadata = pd.read_csv("data/raw/metadata.csv")
metadata = metadata.set_index("sample_id")

colors = metadata["condition"].map({"COVID-19": "#E63946", "Healthy": "#2A9D8F"})

# ── 1. Library Size Bar Plot ───────────────────────────────────────────
lib_sizes = counts.sum(axis=0) / 1e6

fig, ax = plt.subplots(figsize=(12, 4))
bars = ax.bar(lib_sizes.index, lib_sizes.values,
              color=[colors[s] for s in lib_sizes.index], edgecolor="white", linewidth=0.5)
ax.set_xlabel("Sample", fontsize=12)
ax.set_ylabel("Library Size (Millions)", fontsize=12)
ax.set_title("Sequencing Depth per Sample", fontsize=13, fontweight="bold")
ax.tick_params(axis="x", rotation=90, labelsize=8)
ax.axhline(lib_sizes.mean(), color="navy", linestyle="--", linewidth=1.2, label=f"Mean = {lib_sizes.mean():.2f}M")
legend_patches = [mpatches.Patch(color="#E63946", label="COVID-19"),
                  mpatches.Patch(color="#2A9D8F", label="Healthy")]
ax.legend(handles=legend_patches + [plt.Line2D([0],[0],color="navy",linestyle="--",label=f"Mean={lib_sizes.mean():.1f}M")])
plt.tight_layout()
plt.savefig("results/figures/01_library_sizes.png", bbox_inches="tight")
plt.close()
print("✅ Fig 1: Library sizes saved")

# ── 2. Filter low-count genes (CPM > 1 in ≥ 2 samples) ───────────────
cpm = counts.div(counts.sum(axis=0) / 1e6)
keep = (cpm > 1).sum(axis=1) >= 2
counts_filt = counts[keep]
print(f"   Genes before filtering: {counts.shape[0]}")
print(f"   Genes after  filtering: {counts_filt.shape[0]}")

# ── 3. Log-CPM normalization ───────────────────────────────────────────
cpm_filt  = counts_filt.div(counts_filt.sum(axis=0) / 1e6)
lcpm_filt = np.log2(cpm_filt + 1)
lcpm_filt.to_csv("data/processed/log_cpm_normalized.csv")
counts_filt.to_csv("data/processed/filtered_counts.csv")
print("✅ Normalized matrix saved")

# ── 4. Density plot before vs after filtering ─────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
lcpm_raw = np.log2(cpm + 1)
for ax, mat, title in zip(axes,
                           [lcpm_raw, lcpm_filt],
                           ["Before Filtering", "After Filtering (CPM>1 in ≥2)"]):
    for col in mat.columns:
        c = "#E63946" if metadata.loc[col, "condition"] == "COVID-19" else "#2A9D8F"
        ax.plot(sorted(mat[col].values), np.linspace(0, 1, len(mat)), color=c, alpha=0.4, lw=1)
    ax.set_xlabel("log₂ CPM"); ax.set_ylabel("Density (empirical CDF)")
    ax.set_title(title, fontweight="bold")
    ax.set_xlim(-1, 14)
axes[1].legend(handles=legend_patches)
plt.tight_layout()
plt.savefig("results/figures/02_density_before_after.png", bbox_inches="tight")
plt.close()
print("✅ Fig 2: Density plot saved")

# ── 5. Sample-to-sample correlation heatmap ───────────────────────────
corr = lcpm_filt.corr()
annot_colors = ["#E63946" if metadata.loc[s, "condition"] == "COVID-19" else "#2A9D8F"
                for s in corr.index]

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.zeros_like(corr)
sns.heatmap(corr, cmap="coolwarm", vmin=0.85, vmax=1.0, ax=ax,
            xticklabels=corr.columns, yticklabels=corr.index,
            linewidths=0.3, linecolor="white",
            cbar_kws={"label": "Pearson r", "shrink": 0.7})
ax.set_title("Sample-to-Sample Correlation (log₂ CPM)", fontweight="bold", fontsize=13)
ax.tick_params(axis="x", rotation=90, labelsize=7)
ax.tick_params(axis="y", rotation=0,  labelsize=7)
for tick, col in zip(ax.get_xticklabels(), annot_colors):
    tick.set_color(col)
for tick, col in zip(ax.get_yticklabels(), annot_colors):
    tick.set_color(col)
plt.tight_layout()
plt.savefig("results/figures/03_sample_correlation.png", bbox_inches="tight")
plt.close()
print("✅ Fig 3: Correlation heatmap saved")

# ── 6. PCA plot ────────────────────────────────────────────────────────
X = lcpm_filt.T.values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=3)
pcs = pca.fit_transform(X_scaled)
var = pca.explained_variance_ratio_ * 100

pca_df = pd.DataFrame(pcs[:, :3], columns=["PC1", "PC2", "PC3"],
                       index=lcpm_filt.columns)
pca_df["condition"] = metadata.loc[pca_df.index, "condition"].values
pca_df["severity"]  = metadata.loc[pca_df.index, "severity"].values

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
palette = {"COVID-19": "#E63946", "Healthy": "#2A9D8F"}
sev_markers = {"Severe": "^", "Moderate": "s", "Healthy": "o"}

for ax, (xpc, ypc) in zip(axes, [("PC1", "PC2"), ("PC1", "PC3")]):
    for cond, grp in pca_df.groupby("condition"):
        for sev, sgrp in grp.groupby("severity"):
            ax.scatter(sgrp[xpc], sgrp[ypc],
                       c=palette[cond], marker=sev_markers.get(sev, "o"),
                       s=90, edgecolors="black", linewidths=0.6,
                       label=f"{cond} – {sev}", alpha=0.9)
    ax.set_xlabel(f"{xpc} ({var[int(xpc[-1])-1]:.1f}% variance)")
    ax.set_ylabel(f"{ypc} ({var[int(ypc[-1])-1]:.1f}% variance)")
    ax.set_title(f"PCA: {xpc} vs {ypc}", fontweight="bold")
    ax.legend(fontsize=8, framealpha=0.4)

plt.suptitle("Principal Component Analysis — COVID-19 vs Healthy PBMCs",
             fontweight="bold", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("results/figures/04_pca.png", bbox_inches="tight")
plt.close()
print("✅ Fig 4: PCA saved")

# ── 7. QC summary table ───────────────────────────────────────────────
qc_df = pd.DataFrame({
    "condition":     metadata["condition"],
    "severity":      metadata["severity"],
    "library_size_M": lib_sizes.round(3),
    "genes_detected": (counts > 0).sum(axis=0),
    "pct_zero":       ((counts == 0).sum(axis=0) / counts.shape[0] * 100).round(2),
})
qc_df.to_csv("results/tables/QC_summary.csv")
print("✅ QC summary table saved")
print("\n📊 QC Summary:")
print(qc_df.groupby("condition")[["library_size_M", "genes_detected"]].mean().round(2))
