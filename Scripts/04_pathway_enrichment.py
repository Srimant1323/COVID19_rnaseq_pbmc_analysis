"""
Script 4: Pathway Enrichment Analysis (Offline ORA + GSEA)
============================================================
- Uses curated COVID-19 pathway gene sets from literature (offline)
- Over-Representation Analysis via Fisher's exact test
- GSEA via manual ranked-list permutation
- Saves bar plots and tables
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests
import warnings, os
warnings.filterwarnings("ignore")

os.makedirs("results/figures", exist_ok=True)
os.makedirs("results/tables",  exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})

PATHWAY_SETS = {
    "Innate Immune Response":
        ["TLR4","TLR7","MYD88","NFKB1","STAT1","IRF7","IRF9","IL1B","IL6","TNF",
         "CCL2","CCL3","CXCL10","S100A8","S100A9","HMGB1","NLRP3","CD14","CD68"],
    "Interferon Signaling (Type I)":
        ["IFIT1","IFIT2","IFIT3","ISG15","ISG20","MX1","MX2","OAS1","OAS2","OASL",
         "RSAD2","IFI6","IFI27","IFI44","IFI44L","IFITM1","IFITM3","IRF7","IRF9","STAT1"],
    "JAK-STAT Signaling":
        ["STAT1","STAT3","JAK1","JAK2","IRF9","SOCS1","SOCS3","IL6","IL10","IFITM1"],
    "NF-kB Signaling":
        ["NFKB1","NFKBIA","RELA","MYD88","TLR4","TNF","IL1B","IL6","CCL2","HMGB1","NLRP3"],
    "Cytokine-Receptor Interaction":
        ["IL6","IL1B","IL8","TNF","CCL2","CCL3","CCL4","CXCL10","CXCL8","IL10","TGFB1"],
    "Complement and Coagulation":
        ["C1QA","C1QB","C3AR1","C5AR1","F3","SERPINE1","VWF","THBD","PROS1"],
    "T Cell Receptor Signaling":
        ["CD3D","CD3E","CD3G","CD4","CD8A","CD28","CD27","TCF7","LEF1","IL7R","SELL"],
    "T Cell Exhaustion":
        ["PDCD1","CTLA4","LAG3","HAVCR2","FOXP3","IL10","TGFB1"],
    "NK Cell Cytotoxicity":
        ["GNLY","NKG7","GZMB","GZMA","GZMK","PRF1","KLRD1","KLRB1"],
    "B Cell Receptor Signaling":
        ["CD19","MS4A1","CD79A","CD79B","IGHM","IGHD"],
    "Oxidative Phosphorylation":
        ["NDUFB3","COX7A1","ATP5F1","SDHA"],
    "Apoptosis":
        ["BCL2","BCL2L1","BAX","CASP3","CASP8","FADD","TP53"],
}

# Load data
res      = pd.read_csv("results/tables/DESeq2_results_full.csv", index_col=0)
sig_degs = pd.read_csv("results/tables/significant_DEGs.csv", index_col=0)
all_genes  = set(res.index)
up_genes   = set(sig_degs[sig_degs["regulation"] == "Upregulated"].index)
down_genes = set(sig_degs[sig_degs["regulation"] == "Downregulated"].index)

print(f"Background genes : {len(all_genes)}")
print(f"Upregulated      : {len(up_genes)}")
print(f"Downregulated    : {len(down_genes)}")

def run_ora(query_set, background, pathway_sets):
    N = len(background)
    K = len(query_set)
    rows = []
    for pathway, gene_set in pathway_sets.items():
        M = len(set(gene_set) & background)
        k = len(set(gene_set) & query_set)
        if M == 0 or K == 0:
            continue
        a = k
        b = K - k
        c = M - k
        d = N - M - K + k
        # Ensure no negative cells
        if b < 0 or c < 0 or d < 0:
            continue
        _, p = fisher_exact([[a, b], [c, d]], alternative="greater")
        rows.append({
            "Pathway": pathway, "p_value": p,
            "k": k, "M": M, "K": K, "N": N,
            "Overlap_genes": ", ".join(sorted(set(gene_set) & query_set)),
            "GeneRatio": f"{k}/{K}",
            "fold_enrichment": round((k / K) / (M / N), 3) if M > 0 else 0,
        })
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["padj"] = multipletests(df["p_value"], method="fdr_bh")[1]
    df["neg_log_p"] = -np.log10(df["padj"].clip(lower=1e-10))
    return df.sort_values("padj").reset_index(drop=True)

up_ora = run_ora(up_genes,   all_genes, PATHWAY_SETS)
dn_ora = run_ora(down_genes, all_genes, PATHWAY_SETS)
up_ora.to_csv("results/tables/ORA_upregulated.csv",   index=False)
dn_ora.to_csv("results/tables/ORA_downregulated.csv", index=False)
print("ORA tables saved")

def shorten(t, n=48):
    return t[:n] + "..." if len(t) > n else t

# Fig 8: ORA Bar Plot
fig, axes = plt.subplots(1, 2, figsize=(17, 7))
for ax, df, title, cmap_name in zip(
        axes,
        [up_ora, dn_ora],
        ["Upregulated Pathways\n(COVID-19 enriched)", "Downregulated Pathways\n(Healthy enriched)"],
        ["Reds_r", "Blues_r"]):
    if df.empty:
        ax.text(0.5, 0.5, "No significant pathways", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_title(title, fontweight="bold")
        continue
    df_plot = df.head(10).sort_values("neg_log_p").copy()
    vmin, vmax = df_plot["neg_log_p"].min(), df_plot["neg_log_p"].max()
    if vmin == vmax:
        vmin -= 0.1
    norm   = plt.Normalize(vmin, vmax)
    cmap_f = cm.get_cmap(cmap_name)
    colors = [cmap_f(norm(v)) for v in df_plot["neg_log_p"]]
    bars   = ax.barh([shorten(t) for t in df_plot["Pathway"]], df_plot["neg_log_p"],
                     color=colors, edgecolor="white", height=0.7)
    for bar, k_val in zip(bars, df_plot["k"]):
        ax.text(bar.get_width() + 0.05,
                bar.get_y() + bar.get_height() / 2,
                f"k={k_val}", va="center", fontsize=8, color="gray")
    ax.axvline(-np.log10(0.05), color="red", linestyle="--", lw=1, label="padj=0.05")
    ax.set_xlabel("-log10 Adjusted P-value", fontsize=11)
    ax.set_title(title, fontweight="bold", fontsize=12)
    ax.tick_params(labelsize=9)
    ax.legend(fontsize=8)
plt.suptitle("Over-Representation Analysis - COVID-19 PBMC DEGs",
             fontweight="bold", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("results/figures/08_ORA_barplot.png", bbox_inches="tight")
plt.close()
print("Fig 8: ORA bar plot saved")

# Fig 9: Dot Plot
fig, axes = plt.subplots(1, 2, figsize=(17, 7))
for ax, df, title in zip(
        axes, [up_ora, dn_ora],
        ["Upregulated", "Downregulated"]):
    if df.empty:
        ax.text(0.5, 0.5, "No significant pathways", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_title(f"{title} Pathway Dot Plot", fontweight="bold")
        continue
    df_plot = df.head(10).sort_values("neg_log_p", ascending=True).copy()
    y_pos   = list(range(len(df_plot)))
    scatter = ax.scatter(
        df_plot["neg_log_p"], y_pos,
        s=df_plot["fold_enrichment"].clip(lower=0.1) * 50,
        c=df_plot["neg_log_p"], cmap="YlOrRd",
        edgecolors="gray", linewidths=0.5, alpha=0.85,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([shorten(t) for t in df_plot["Pathway"]], fontsize=9)
    ax.set_xlabel("-log10 Adjusted P-value", fontsize=11)
    ax.set_title(f"{title} Pathway Dot Plot", fontweight="bold")
    ax.axvline(-np.log10(0.05), color="red", linestyle="--", lw=1, alpha=0.7)
    plt.colorbar(scatter, ax=ax, label="-log10 padj", shrink=0.6)
    ax.text(0.98, 0.02, "Dot size = Fold Enrichment",
            transform=ax.transAxes, ha="right", fontsize=8, color="gray")
plt.suptitle("Pathway Enrichment Dot Plot - COVID-19 vs Healthy",
             fontweight="bold", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("results/figures/09_ORA_dotplot.png", bbox_inches="tight")
plt.close()
print("Fig 9: Dot plot saved")

# Fig 10: Manual GSEA NES bar plot
res_clean = res.dropna(subset=["log2FoldChange", "pvalue"]).copy()
res_clean["rank_metric"] = (
    np.sign(res_clean["log2FoldChange"]) *
    -np.log10(res_clean["pvalue"].clip(lower=1e-300))
)
ranked_df = res_clean.sort_values("rank_metric", ascending=False).copy()

def calc_nes(gene_set, ranked_df, n_perm=200):
    genes  = set(gene_set)
    in_set = np.array(ranked_df.index.isin(genes), dtype=float)
    nh     = int(in_set.sum())
    n      = len(ranked_df)
    if nh == 0:
        return 0.0, 1.0
    weights = np.abs(ranked_df["rank_metric"].values) * in_set
    denom_hit  = weights.sum()
    denom_miss = (n - nh) if (n - nh) > 0 else 1
    running_es = np.cumsum(
        weights / (denom_hit + 1e-9) - (1 - in_set) / denom_miss
    )
    es = float(running_es[np.argmax(np.abs(running_es))])
    null = []
    rng  = np.random.default_rng(42)
    for _ in range(n_perm):
        idx   = rng.permutation(n)
        w2    = weights[idx]
        is2   = in_set[idx]
        d2    = w2.sum()
        re2   = np.cumsum(w2 / (d2 + 1e-9) - (1 - is2) / denom_miss)
        null.append(re2[np.argmax(np.abs(re2))])
    null  = np.array(null)
    pval  = float(np.mean(np.abs(null) >= np.abs(es)))
    # Normalize
    pos_mean = np.mean(null[null >= 0]) if np.any(null >= 0) else 1.0
    neg_mean = np.mean(np.abs(null[null < 0])) if np.any(null < 0) else 1.0
    if es >= 0:
        nes = es / (pos_mean + 1e-9)
    else:
        nes = es / (neg_mean + 1e-9)
    return round(float(nes), 4), pval

gsea_rows = []
for pathway, gene_set in PATHWAY_SETS.items():
    nes, pval = calc_nes(gene_set, ranked_df)
    gsea_rows.append({"Pathway": pathway, "NES": nes, "pvalue": pval})

gsea_df = pd.DataFrame(gsea_rows)
gsea_df["padj"] = multipletests(gsea_df["pvalue"], method="fdr_bh")[1]
gsea_df.to_csv("results/tables/GSEA_results.csv", index=False)

gsea_plot = gsea_df.sort_values("NES").reset_index(drop=True)
colors_g  = ["#E63946" if v > 0 else "#2A9D8F" for v in gsea_plot["NES"]]

fig, ax = plt.subplots(figsize=(9, 7))
bars = ax.barh([shorten(t) for t in gsea_plot["Pathway"]], gsea_plot["NES"],
               color=colors_g, edgecolor="white", height=0.7)
ax.axvline(0, color="black", lw=0.8)
for bar, (_, row) in zip(bars, gsea_plot.iterrows()):
    x_pos = row["NES"] + (0.02 if row["NES"] >= 0 else -0.02)
    ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
            f"p={row['pvalue']:.2f}", va="center",
            ha="left" if row["NES"] >= 0 else "right",
            fontsize=7.5, color="gray")
ax.set_xlabel("Normalized Enrichment Score (NES)", fontsize=12)
ax.set_title("GSEA - COVID-19 vs Healthy PBMC\n(Ranked by sign x -log10p)",
             fontweight="bold")
legend_patches = [
    plt.Rectangle((0,0),1,1, fc="#E63946", label="Enriched in COVID-19"),
    plt.Rectangle((0,0),1,1, fc="#2A9D8F", label="Enriched in Healthy"),
]
ax.legend(handles=legend_patches, fontsize=9)
plt.tight_layout()
plt.savefig("results/figures/10_GSEA_barplot.png", bbox_inches="tight")
plt.close()
print("Fig 10: GSEA bar plot saved")
print("\nPathway analysis complete!")
