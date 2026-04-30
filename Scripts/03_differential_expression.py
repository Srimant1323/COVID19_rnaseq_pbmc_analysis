"""
Script 3: Differential Expression Analysis (DESeq2-style)
===========================================================
- Uses PyDESeq2 for DEG analysis (COVID-19 vs Healthy)
- Volcano plot, MA plot
- Top DEG heatmap
- Exports full results table
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm
import seaborn as sns
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats
import warnings, os
warnings.filterwarnings("ignore")

os.makedirs("results/figures", exist_ok=True)
os.makedirs("results/tables",  exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})

# ── Load data ──────────────────────────────────────────────────────────
counts   = pd.read_csv("data/processed/filtered_counts.csv", index_col=0)
metadata = pd.read_csv("data/raw/metadata.csv").set_index("sample_id")

# PyDESeq2 expects samples as rows
counts_T = counts.T.astype(int)
meta_sub  = metadata[["condition"]].copy()
meta_sub["condition"] = meta_sub["condition"].str.replace("-", "_")  # avoid hyphen issues

# ── Run DESeq2 ─────────────────────────────────────────────────────────
print("🔄 Running DESeq2 normalisation & dispersion estimation...")
inference = DefaultInference(n_cpus=1)
dds = DeseqDataSet(
    counts=counts_T,
    metadata=meta_sub,
    design_factors="condition",
    ref_level=["condition", "Healthy"],
    inference=inference,
)
dds.deseq2()

print("🔄 Computing Wald statistics...")
stat_res = DeseqStats(dds, contrast=["condition", "COVID_19", "Healthy"],
                      inference=inference)
stat_res.summary()
res = stat_res.results_df.copy()
res.index.name = "gene"
res = res.dropna(subset=["padj"])
res.to_csv("results/tables/DESeq2_results_full.csv")
print(f"✅ DESeq2 complete. Total genes tested: {len(res)}")

# ── Classify DEGs ─────────────────────────────────────────────────────
res["regulation"] = "Not significant"
res.loc[(res["log2FoldChange"] >  1.0) & (res["padj"] < 0.05), "regulation"] = "Upregulated"
res.loc[(res["log2FoldChange"] < -1.0) & (res["padj"] < 0.05), "regulation"] = "Downregulated"

n_up   = (res["regulation"] == "Upregulated").sum()
n_down = (res["regulation"] == "Downregulated").sum()
print(f"   Upregulated  : {n_up}")
print(f"   Downregulated: {n_down}")

# ── 1. Volcano Plot ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))
palette = {"Not significant": "#CCCCCC", "Upregulated": "#E63946", "Downregulated": "#2A9D8F"}
for reg, grp in res.groupby("regulation"):
    ax.scatter(grp["log2FoldChange"], -np.log10(grp["padj"] + 1e-300),
               c=palette[reg], alpha=0.65, s=20, label=reg, rasterized=True)

# Label top 15 DEGs
top_up   = res[res["regulation"] == "Upregulated"].nsmallest(8, "padj")
top_down = res[res["regulation"] == "Downregulated"].nsmallest(7, "padj")
for _, row in pd.concat([top_up, top_down]).iterrows():
    ax.annotate(row.name, (row["log2FoldChange"], -np.log10(row["padj"] + 1e-300)),
                fontsize=7, ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-", color="gray", lw=0.5),
                xytext=(row["log2FoldChange"] + np.sign(row["log2FoldChange"]) * 0.3,
                        -np.log10(row["padj"] + 1e-300) + 1))

ax.axhline(-np.log10(0.05), color="gray", linestyle="--", lw=1, label="FDR = 0.05")
ax.axvline( 1, color="gray", linestyle=":",  lw=1)
ax.axvline(-1, color="gray", linestyle=":",  lw=1)
ax.set_xlabel("log₂ Fold Change (COVID-19 / Healthy)", fontsize=12)
ax.set_ylabel("−log₁₀ adjusted p-value", fontsize=12)
ax.set_title(f"Volcano Plot — COVID-19 vs Healthy PBMCs\n"
             f"▲ {n_up} Upregulated  |  ▼ {n_down} Downregulated  (|log₂FC| > 1, FDR < 0.05)",
             fontweight="bold")
ax.legend(fontsize=9, framealpha=0.4)
plt.tight_layout()
plt.savefig("results/figures/05_volcano_plot.png", bbox_inches="tight")
plt.close()
print("✅ Fig 5: Volcano plot saved")

# ── 2. MA Plot ────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
for reg, grp in res.groupby("regulation"):
    ax.scatter(np.log10(grp["baseMean"] + 1), grp["log2FoldChange"],
               c=palette[reg], alpha=0.55, s=15, label=reg, rasterized=True)
ax.axhline(0,  color="black", lw=0.8)
ax.axhline( 1, color="gray", linestyle="--", lw=1)
ax.axhline(-1, color="gray", linestyle="--", lw=1)
ax.set_xlabel("log₁₀ Mean Expression (baseMean)", fontsize=12)
ax.set_ylabel("log₂ Fold Change", fontsize=12)
ax.set_title("MA Plot — COVID-19 vs Healthy", fontweight="bold")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig("results/figures/06_MA_plot.png", bbox_inches="tight")
plt.close()
print("✅ Fig 6: MA plot saved")

# ── 3. Top DEG Heatmap ────────────────────────────────────────────────
lcpm = pd.read_csv("data/processed/log_cpm_normalized.csv", index_col=0)
meta = pd.read_csv("data/raw/metadata.csv").set_index("sample_id")

top_degs = pd.concat([
    res[res["regulation"] == "Upregulated"].nsmallest(25, "padj"),
    res[res["regulation"] == "Downregulated"].nsmallest(25, "padj"),
])
hmap_data = lcpm.loc[top_degs.index]

# Z-score per gene
hmap_z = hmap_data.sub(hmap_data.mean(axis=1), axis=0).div(hmap_data.std(axis=1) + 1e-9, axis=0)

col_order = meta.sort_values("condition").index
hmap_z = hmap_z[col_order]

col_colors = meta.loc[col_order, "condition"].map(
    {"COVID-19": "#E63946", "Healthy": "#2A9D8F"})

row_colors = top_degs["regulation"].map(
    {"Upregulated": "#E63946", "Downregulated": "#2A9D8F"})

g = sns.clustermap(
    hmap_z, col_cluster=False, row_cluster=True,
    col_colors=col_colors, row_colors=row_colors,
    cmap="RdBu_r", center=0, vmin=-2.5, vmax=2.5,
    figsize=(12, 12), linewidths=0,
    yticklabels=True, xticklabels=True,
    cbar_kws={"label": "Z-score (log₂CPM)"},
    dendrogram_ratio=(0.15, 0.03),
)
g.ax_heatmap.tick_params(axis="x", labelsize=7, rotation=90)
g.ax_heatmap.tick_params(axis="y", labelsize=8)
g.fig.suptitle("Top 50 DEGs Heatmap — COVID-19 vs Healthy PBMCs",
               fontweight="bold", fontsize=13, y=1.01)
legend_elements = [mpatches.Patch(facecolor="#E63946", label="COVID-19 / Upregulated"),
                   mpatches.Patch(facecolor="#2A9D8F", label="Healthy / Downregulated")]
g.fig.legend(handles=legend_elements, loc="lower right", fontsize=9,
             bbox_to_anchor=(1.0, 0.01))
plt.savefig("results/figures/07_top_DEG_heatmap.png", bbox_inches="tight")
plt.close()
print("✅ Fig 7: Heatmap saved")

# ── 4. Save top DEG table ─────────────────────────────────────────────
top_table = res[res["regulation"] != "Not significant"].sort_values("padj")
top_table[["baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj", "regulation"]].to_csv(
    "results/tables/significant_DEGs.csv")
print(f"✅ Significant DEG table saved ({len(top_table)} genes)")
