"""
Script 5: Summary Report Figure
=================================
Combines key results into a single publication-style summary figure.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings, os
warnings.filterwarnings("ignore")

os.makedirs("results/figures",  exist_ok=True)
os.makedirs("results/reports",  exist_ok=True)

# ── Load all results ──────────────────────────────────────────────────
res      = pd.read_csv("results/tables/DESeq2_results_full.csv",  index_col=0)
sig_degs = pd.read_csv("results/tables/significant_DEGs.csv",     index_col=0)
lcpm     = pd.read_csv("data/processed/log_cpm_normalized.csv",   index_col=0)
metadata = pd.read_csv("data/raw/metadata.csv").set_index("sample_id")
up_ora   = pd.read_csv("results/tables/ORA_upregulated.csv")
dn_ora   = pd.read_csv("results/tables/ORA_downregulated.csv")
gsea_df  = pd.read_csv("results/tables/GSEA_results.csv")

res = res.dropna(subset=["padj", "log2FoldChange"])
res["regulation"] = "NS"
res.loc[(res["log2FoldChange"] >  1) & (res["padj"] < 0.05), "regulation"] = "Up"
res.loc[(res["log2FoldChange"] < -1) & (res["padj"] < 0.05), "regulation"] = "Down"

palette = {"Up": "#E63946", "Down": "#2A9D8F", "NS": "#CCCCCC"}
n_up   = (res["regulation"] == "Up").sum()
n_down = (res["regulation"] == "Down").sum()

def shorten(t, n=38):
    return t[:n] + "..." if len(t) > n else t

# ── Build 2x3 summary figure ──────────────────────────────────────────
fig = plt.figure(figsize=(20, 13))
fig.patch.set_facecolor("white")
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38)

# ── Panel A: PCA ──────────────────────────────────────────────────────
ax_pca = fig.add_subplot(gs[0, 0])
X = StandardScaler().fit_transform(lcpm.T.values)
pcs = PCA(n_components=2).fit(X)
var = pcs.explained_variance_ratio_ * 100
coords = pcs.transform(X)
cond_colors = metadata.loc[lcpm.columns, "condition"].map(
    {"COVID-19": "#E63946", "Healthy": "#2A9D8F"})
for cond, color in [("COVID-19", "#E63946"), ("Healthy", "#2A9D8F")]:
    idx = metadata.loc[lcpm.columns, "condition"] == cond
    ax_pca.scatter(coords[idx, 0], coords[idx, 1], c=color,
                   s=70, edgecolors="black", linewidths=0.5, label=cond, alpha=0.9)
ax_pca.set_xlabel(f"PC1 ({var[0]:.1f}% var)", fontsize=10)
ax_pca.set_ylabel(f"PC2 ({var[1]:.1f}% var)", fontsize=10)
ax_pca.set_title("A  PCA — Sample Clustering", fontweight="bold", loc="left")
ax_pca.legend(fontsize=9, framealpha=0.4)
ax_pca.spines[["top","right"]].set_visible(False)

# ── Panel B: Volcano ──────────────────────────────────────────────────
ax_vol = fig.add_subplot(gs[0, 1])
for reg, grp in res.groupby("regulation"):
    ax_vol.scatter(grp["log2FoldChange"], -np.log10(grp["padj"] + 1e-300),
                   c=palette[reg], alpha=0.55, s=12, rasterized=True,
                   label=f"{reg} (n={len(grp)})" if reg != "NS" else "NS")
# Label top 10 genes
top = pd.concat([
    res[res["regulation"]=="Up"].nsmallest(5, "padj"),
    res[res["regulation"]=="Down"].nsmallest(5, "padj"),
])
for gene, row in top.iterrows():
    ax_vol.annotate(gene, (row["log2FoldChange"], -np.log10(row["padj"]+1e-300)),
                    fontsize=6.5, ha="center", va="bottom", color="black",
                    xytext=(row["log2FoldChange"], -np.log10(row["padj"]+1e-300)+1.5),
                    arrowprops=dict(arrowstyle="-", color="gray", lw=0.4))
ax_vol.axhline(-np.log10(0.05), color="gray", linestyle="--", lw=0.9)
ax_vol.axvline(1,  color="gray", linestyle=":", lw=0.9)
ax_vol.axvline(-1, color="gray", linestyle=":", lw=0.9)
ax_vol.set_xlabel("log2 Fold Change", fontsize=10)
ax_vol.set_ylabel("-log10 Adjusted P-value", fontsize=10)
ax_vol.set_title(f"B  Volcano  (Up={n_up}, Down={n_down})", fontweight="bold", loc="left")
ax_vol.legend(fontsize=8, framealpha=0.3)
ax_vol.spines[["top","right"]].set_visible(False)

# ── Panel C: Top 20 DEG bar ───────────────────────────────────────────
ax_bar = fig.add_subplot(gs[0, 2])
top20 = pd.concat([
    res[res["regulation"]=="Up"].nlargest(10, "log2FoldChange"),
    res[res["regulation"]=="Down"].nsmallest(10, "log2FoldChange"),
]).sort_values("log2FoldChange")
bar_colors = ["#2A9D8F" if v < 0 else "#E63946" for v in top20["log2FoldChange"]]
ax_bar.barh(top20.index, top20["log2FoldChange"], color=bar_colors,
            edgecolor="white", height=0.75)
ax_bar.axvline(0, color="black", lw=0.8)
ax_bar.set_xlabel("log2 Fold Change", fontsize=10)
ax_bar.set_title("C  Top 20 DEGs by Fold Change", fontweight="bold", loc="left")
ax_bar.tick_params(axis="y", labelsize=7.5)
ax_bar.spines[["top","right"]].set_visible(False)

# ── Panel D: Heatmap (top 30 DEGs) ───────────────────────────────────
ax_hm = fig.add_subplot(gs[1, 0])
top30 = pd.concat([
    sig_degs[sig_degs["regulation"]=="Upregulated"].nsmallest(15, "padj"),
    sig_degs[sig_degs["regulation"]=="Downregulated"].nsmallest(15, "padj"),
])
hmap_data = lcpm.loc[[g for g in top30.index if g in lcpm.index]]
hmap_z    = hmap_data.sub(hmap_data.mean(axis=1), axis=0).div(
            hmap_data.std(axis=1) + 1e-9, axis=0)
col_order = metadata.sort_values("condition").index
hmap_z    = hmap_z[[c for c in col_order if c in hmap_z.columns]]
norm_c    = TwoSlopeNorm(vmin=-2.5, vcenter=0, vmax=2.5)
im = ax_hm.imshow(hmap_z.values, aspect="auto", cmap="RdBu_r", norm=norm_c)
ax_hm.set_xticks(range(len(hmap_z.columns)))
ax_hm.set_xticklabels(hmap_z.columns, rotation=90, fontsize=5.5)
ax_hm.set_yticks(range(len(hmap_z.index)))
ax_hm.set_yticklabels(hmap_z.index, fontsize=7)
cbar = plt.colorbar(im, ax=ax_hm, shrink=0.6, pad=0.02)
cbar.set_label("Z-score", fontsize=8)
# Color column labels by condition
for tick, sample in zip(ax_hm.get_xticklabels(), hmap_z.columns):
    c = "#E63946" if metadata.loc[sample, "condition"] == "COVID-19" else "#2A9D8F"
    tick.set_color(c)
ax_hm.set_title("D  Top 30 DEG Heatmap", fontweight="bold", loc="left")

# ── Panel E: ORA ──────────────────────────────────────────────────────
ax_ora = fig.add_subplot(gs[1, 1])
up_plot = up_ora.head(6).sort_values("neg_log_p").copy()
dn_plot = dn_ora.head(6).sort_values("neg_log_p").copy()
dn_plot["neg_log_p"] = -dn_plot["neg_log_p"]  # mirror
combined = pd.concat([dn_plot, up_plot], ignore_index=True)
bar_c    = ["#2A9D8F"] * len(dn_plot) + ["#E63946"] * len(up_plot)
ax_ora.barh([shorten(t,36) for t in combined["Pathway"]], combined["neg_log_p"],
            color=bar_c, edgecolor="white", height=0.75)
ax_ora.axvline(0, color="black", lw=0.8)
ax_ora.axvline(-np.log10(0.05), color="gray", linestyle="--", lw=0.8)
ax_ora.axvline(np.log10(0.05),  color="gray", linestyle="--", lw=0.8)
ax_ora.set_xlabel("-log10 padj (mirrored)", fontsize=10)
ax_ora.set_title("E  ORA — Enriched Pathways", fontweight="bold", loc="left")
ax_ora.tick_params(axis="y", labelsize=7.5)
legend_patches = [mpatches.Patch(color="#E63946", label="Upregulated"),
                  mpatches.Patch(color="#2A9D8F", label="Downregulated")]
ax_ora.legend(handles=legend_patches, fontsize=8, loc="lower right")
ax_ora.spines[["top","right"]].set_visible(False)

# ── Panel F: GSEA ─────────────────────────────────────────────────────
ax_gsea = fig.add_subplot(gs[1, 2])
gsea_plot = gsea_df.sort_values("NES").reset_index(drop=True)
g_colors  = ["#E63946" if v > 0 else "#2A9D8F" for v in gsea_plot["NES"]]
ax_gsea.barh([shorten(t,36) for t in gsea_plot["Pathway"]], gsea_plot["NES"],
             color=g_colors, edgecolor="white", height=0.75)
ax_gsea.axvline(0, color="black", lw=0.8)
ax_gsea.set_xlabel("Normalized Enrichment Score (NES)", fontsize=10)
ax_gsea.set_title("F  GSEA — Pathway Activity", fontweight="bold", loc="left")
ax_gsea.tick_params(axis="y", labelsize=7.5)
ax_gsea.legend(handles=legend_patches, fontsize=8, loc="lower right")
ax_gsea.spines[["top","right"]].set_visible(False)

# ── Main title ────────────────────────────────────────────────────────
fig.suptitle(
    "Transcriptomic Analysis of COVID-19 PBMCs vs Healthy Controls\n"
    "RNA-seq Differential Expression & Pathway Enrichment (simulated from GSE152418)",
    fontsize=14, fontweight="bold", y=1.01
)

plt.savefig("results/figures/11_summary_figure.png", bbox_inches="tight", dpi=180)
plt.savefig("results/reports/SUMMARY_FIGURE.png",    bbox_inches="tight", dpi=180)
plt.close()
print("Fig 11: Summary figure saved to results/figures/ and results/reports/")

# ── Text summary stats ────────────────────────────────────────────────
total_genes = len(res)
sig_genes   = len(sig_degs)
top_up_gene = res[res["regulation"]=="Up"].nsmallest(1,"padj").index[0]
top_dn_gene = res[res["regulation"]=="Down"].nsmallest(1,"padj").index[0]

summary_txt = f"""
=============================================================
  COVID-19 RNA-seq Analysis — Summary Statistics
  Dataset: Simulated from GSE152418 (PBMC: COVID-19 vs Healthy)
=============================================================

Samples         : 10 COVID-19  |  10 Healthy
Total genes     : {total_genes}
Significant DEGs: {sig_genes}  (|log2FC| > 1, padj < 0.05)
  Upregulated   : {n_up}
  Downregulated : {n_down}

Top upregulated gene  : {top_up_gene}
Top downregulated gene: {top_dn_gene}

Key upregulated pathways  : {up_ora['Pathway'].iloc[0] if not up_ora.empty else 'N/A'}
Key downregulated pathways: {dn_ora['Pathway'].iloc[0] if not dn_ora.empty else 'N/A'}

Analysis pipeline:
  01_simulate_data.py       -> Simulated count matrix (NB distribution)
  02_qc_normalization.py    -> QC, filtering, log-CPM, PCA
  03_differential_expression.py -> DESeq2 (PyDESeq2), volcano, heatmap
  04_pathway_enrichment.py  -> ORA (Fisher) + GSEA (manual permutation)
  05_summary_report.py      -> Publication-style summary figure

Tools used: Python, PyDESeq2, SciPy, Seaborn, Matplotlib, Scikit-learn
=============================================================
"""
print(summary_txt)
with open("results/reports/analysis_summary.txt", "w") as f:
    f.write(summary_txt)
print("Summary stats saved to results/reports/analysis_summary.txt")
