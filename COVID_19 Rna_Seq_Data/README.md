# 🧬 COVID-19 PBMC RNA-seq Analysis

> **Differential expression and pathway enrichment analysis of COVID-19 vs Healthy PBMCs**  
> Simulated dataset based on GSE152418 (Su et al., *Cell*, 2020)

---

## 📌 Overview

This project performs a complete end-to-end RNA-seq analysis pipeline to identify transcriptomic changes in **Peripheral Blood Mononuclear Cells (PBMCs)** from COVID-19 patients versus healthy controls.

The analysis replicates key findings from published COVID-19 transcriptomics literature:
- Massive **interferon-stimulated gene (ISG)** upregulation
- Activation of **innate immune / NF-κB / JAK-STAT** pathways
- Suppression of **T cell receptor signaling** and **NK cell cytotoxicity**
- Evidence of **T cell exhaustion** in severe COVID-19

---

## 🗂️ Project Structure

```
covid19_rnaseq/
├── data/
│   ├── raw/
│   │   ├── raw_counts.csv          # Simulated count matrix (454 genes × 20 samples)
│   │   └── metadata.csv            # Sample metadata (condition, severity, age, sex)
│   └── processed/
│       ├── filtered_counts.csv     # After low-count filtering
│       └── log_cpm_normalized.csv  # log2(CPM + 1) normalized matrix
├── scripts/
│   ├── 01_simulate_data.py         # Generate NB-distributed count data
│   ├── 02_qc_normalization.py      # QC, filtering, normalization, PCA
│   ├── 03_differential_expression.py  # DESeq2 (PyDESeq2), volcano, heatmap
│   ├── 04_pathway_enrichment.py    # ORA (Fisher's exact) + GSEA (permutation)
│   └── 05_summary_report.py        # Publication-style 6-panel summary figure
├── results/
│   ├── figures/                    # All generated plots (11 figures)
│   ├── tables/                     # DEG tables, ORA/GSEA results
│   └── reports/                    # Summary figure + stats text
└── requirements.txt
```

---

## 🔬 Analysis Pipeline

### Step 1 — Data Simulation (`01_simulate_data.py`)
- Simulates negative-binomial distributed RNA-seq counts for **20 samples** (10 COVID-19, 10 Healthy)
- Gene expression patterns based on **known COVID-19 DEGs** from Su et al. (2020) and Arunachalam et al. (2020)
- Includes 54 upregulated ISGs/cytokines, 37 downregulated lymphocyte markers, and 350 background genes

### Step 2 — QC & Normalization (`02_qc_normalization.py`)
- Library size / sequencing depth assessment
- Low-count gene filtering (CPM > 1 in ≥ 2 samples)
- log₂(CPM + 1) normalization
- Sample-to-sample correlation heatmap
- PCA for sample clustering visualization

### Step 3 — Differential Expression (`03_differential_expression.py`)
- **PyDESeq2** (Python implementation of DESeq2) for robust DEG calling
- Wald test with Benjamini-Hochberg FDR correction
- Cutoffs: |log₂FC| > 1, adjusted p-value < 0.05
- Volcano plot, MA plot, top-50 DEG heatmap (Z-scored)

### Step 4 — Pathway Enrichment (`04_pathway_enrichment.py`)
- **ORA** (Over-Representation Analysis) via Fisher's exact test on 12 curated pathway gene sets
- **GSEA** using a sign × −log₁₀(p) rank metric with permutation-based NES calculation
- Visualized as bar plots and bubble dot plots

### Step 5 — Summary Report (`05_summary_report.py`)
- 6-panel publication-style figure: PCA, Volcano, Top DEG bar, Heatmap, ORA, GSEA

---

## 📊 Key Results

| Metric | Value |
|--------|-------|
| Total genes analyzed | 454 |
| Significant DEGs | 98 |
| Upregulated in COVID-19 | 55 |
| Downregulated in COVID-19 | 43 |
| Top upregulated gene | MX1 (IFN-stimulated) |
| Top downregulated gene | SELL (CD62L, T cell homing) |
| Top enriched pathway (up) | Interferon Signaling Type I |
| Top enriched pathway (down) | T Cell Receptor Signaling |

### Biological Interpretation
- **Upregulated**: Interferon-stimulated genes (ISGs), innate immune activation, cytokine storm markers (IL6, TNF, CXCL10), complement activation
- **Downregulated**: T cell markers (CD3D, CD8A, IL7R), NK cell effectors (GZMB, PRF1), B cell markers — consistent with **lymphopenia** reported in COVID-19

---

## 🛠️ Installation & Usage

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/covid19-rnaseq-analysis.git
cd covid19-rnaseq-analysis

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python scripts/01_simulate_data.py
python scripts/02_qc_normalization.py
python scripts/03_differential_expression.py
python scripts/04_pathway_enrichment.py
python scripts/05_summary_report.py
```

---

## 📦 Dependencies

See `requirements.txt`. Key packages:
- `pydeseq2` — DESeq2 statistical framework in Python
- `scipy` — Fisher's exact test for ORA
- `scikit-learn` — PCA
- `seaborn` / `matplotlib` — Visualization
- `statsmodels` — FDR correction (Benjamini-Hochberg)

---

## 📚 References

1. **Su et al.** (2020). Multi-Omics Resolves a Sharp Disease-State Shift between Mild and Moderate COVID-19. *Cell*, 183(6). [GSE152418]
2. **Arunachalam et al.** (2020). Systems biological assessment of immunity to mild versus severe COVID-19 infection in humans. *Science*, 369(6508).
3. **Love et al.** (2014). Moderated estimation of fold change and dispersion for RNA-seq data with DESeq2. *Genome Biology*, 15, 550.
4. **Muzellec et al.** (2023). PyDESeq2: a python package for bulk RNA-seq differential expression analysis. *Bioinformatics*.

---

## 👤 Author

**Srimant Bhardwaj**  
M.Tech Bioinformatics, Delhi Technological University  
📧 bhardwajsrimant7@gmail.com

---

## 📄 License

MIT License — free to use and adapt with attribution.
