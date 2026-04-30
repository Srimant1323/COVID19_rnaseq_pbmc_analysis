"""
Script 1: Simulate Realistic COVID-19 RNA-seq Count Data
=========================================================
Simulates count data based on known COVID-19 DEGs from published studies
(GSE152418 - PBMC RNA-seq: COVID-19 patients vs Healthy controls)

Reference: Arunachalam et al., Science 2020; Su et al., Cell 2020
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

# -------------------------------------------------------------------
# 1. Define biologically relevant gene sets (from COVID-19 literature)
# -------------------------------------------------------------------

# Upregulated in COVID-19 (inflammation, interferon response, coagulation)
upregulated_genes = [
    # Interferon-stimulated genes (ISGs)
    "IFIT1", "IFIT2", "IFIT3", "ISG15", "ISG20", "MX1", "MX2", "OAS1", "OAS2",
    "OASL", "RSAD2", "IFI6", "IFI27", "IFI44", "IFI44L", "IFITM1", "IFITM3",
    # Pro-inflammatory cytokines / signaling
    "IL6", "IL1B", "IL8", "TNF", "CCL2", "CCL3", "CCL4", "CXCL10", "CXCL8",
    "S100A8", "S100A9", "S100A12", "HMGB1", "NLRP3",
    # Innate immune / myeloid
    "TLR4", "TLR7", "MYD88", "NFKB1", "STAT1", "STAT3", "IRF7", "IRF9",
    "CD14", "CD68", "FCGR3A", "LCN2", "ELANE", "MPO",
    # Coagulation / thrombosis
    "F3", "SERPINE1", "VWF", "THBD", "PROS1",
    # Complement
    "C1QA", "C1QB", "C3AR1", "C5AR1",
]

# Downregulated in COVID-19 (lymphocyte/T-cell exhaustion)
downregulated_genes = [
    # T-cell markers
    "CD3D", "CD3E", "CD3G", "CD4", "CD8A", "CD8B", "CD28", "CD27",
    "TCF7", "LEF1", "CCR7", "SELL", "IL7R", "FOXP3",
    # NK cell markers
    "GNLY", "NKG7", "GZMB", "GZMA", "GZMK", "PRF1", "KLRD1", "KLRB1",
    # B-cell markers
    "CD19", "MS4A1", "CD79A", "CD79B", "IGHM", "IGHD",
    # Anti-inflammatory
    "IL10", "TGFB1", "CTLA4", "PDCD1", "LAG3", "HAVCR2",
    # Metabolic/mitochondrial (often depleted in severe COVID)
    "NDUFB3", "COX7A1", "ATP5F1",
]

# Housekeeping / non-significant genes
housekeeping_genes = [
    "ACTB", "GAPDH", "HPRT1", "B2M", "SDHA", "YWHAZ", "HMBS",
    "RPL13A", "RPLP0", "RPS18", "EEF1A1", "PPIA", "TBP",
]

# Background genes (random, mostly non-significant)
np.random.seed(0)
n_background = 350
bg_genes = [f"GENE_{i:04d}" for i in range(1, n_background + 1)]

all_genes = upregulated_genes + downregulated_genes + housekeeping_genes + bg_genes

# -------------------------------------------------------------------
# 2. Sample metadata: 10 COVID-19, 10 Healthy (mimics GSE152418 subset)
# -------------------------------------------------------------------
n_covid   = 10
n_healthy = 10
n_total   = n_covid + n_healthy

sample_ids = (
    [f"COVID_{i:02d}" for i in range(1, n_covid + 1)] +
    [f"HEALTHY_{i:02d}" for i in range(1, n_healthy + 1)]
)
condition = ["COVID-19"] * n_covid + ["Healthy"] * n_healthy
severity  = (
    ["Severe"] * 5 + ["Moderate"] * 5 +
    ["Healthy"] * n_healthy
)

metadata = pd.DataFrame({
    "sample_id": sample_ids,
    "condition": condition,
    "severity": severity,
    "age": np.random.randint(30, 75, n_total),
    "sex": np.random.choice(["Male", "Female"], n_total),
    "batch": np.random.choice(["Batch1", "Batch2"], n_total),
})
metadata.to_csv("data/raw/metadata.csv", index=False)
print("✅ Metadata saved.")

# -------------------------------------------------------------------
# 3. Simulate negative-binomial count matrix
# -------------------------------------------------------------------
def nb_counts(mean, dispersion, n):
    """Negative-binomial count simulation."""
    p = dispersion / (dispersion + mean)
    return np.random.negative_binomial(dispersion, p, n).astype(int)

rows = {}
for gene in all_genes:
    if gene in upregulated_genes:
        base_healthy = np.random.randint(80, 300)
        fc           = np.random.uniform(2.5, 8.0)
        base_covid   = int(base_healthy * fc)
        noise        = 0.25
    elif gene in downregulated_genes:
        base_healthy = np.random.randint(150, 500)
        fc           = np.random.uniform(2.5, 6.0)
        base_covid   = int(base_healthy / fc)
        noise        = 0.25
    elif gene in housekeeping_genes:
        base_healthy = np.random.randint(500, 2000)
        base_covid   = base_healthy
        noise        = 0.1
    else:
        base_healthy = np.random.randint(5, 200)
        base_covid   = int(base_healthy * np.random.uniform(0.8, 1.2))
        noise        = 0.4

    dispersion = max(1, int(1 / noise))
    covid_counts   = nb_counts(max(1, base_covid),   dispersion, n_covid)
    healthy_counts = nb_counts(max(1, base_healthy), dispersion, n_healthy)
    rows[gene] = np.concatenate([covid_counts, healthy_counts])

counts_df = pd.DataFrame(rows, index=sample_ids).T
counts_df.index.name = "gene_id"
counts_df.to_csv("data/raw/raw_counts.csv")
print(f"✅ Count matrix saved: {counts_df.shape[0]} genes × {counts_df.shape[1]} samples")
print(f"   Upregulated genes : {len(upregulated_genes)}")
print(f"   Downregulated genes: {len(downregulated_genes)}")
print(f"   Background genes  : {len(bg_genes)}")
