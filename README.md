# RNASeq Visualizer

An interactive RNA-seq analysis and visualization platform for wet-lab researchers. Upload a count matrix, run DESeq2, and generate publication-ready figures — no coding required.

---

## Features

- **Differential Expression** — PyDESeq2 with standard, paired/batch-corrected, and time series designs
- **Figures** — volcano, MA plot, heatmap, PCA, correlation, violin, boxplot, scatter, gene expression, DEG summary, GO/KEGG enrichment
- **Multi-format Input** — HTSeq, featureCounts, Salmon, Kallisto, DESeq2/edgeR results, Agilent microarray, Excel, CSV, TSV, GZ
- **GO & KEGG Enrichment** — automatic pathway analysis via Enrichr
- **Data Explorer** — sort, filter, and graph any subset of genes interactively

---

## Installation

```bash
git clone https://github.com/AnayKumar1/RNASeqVisualizer.git
cd RNASeqVisualizer
pip3 install -r requirements.txt
streamlit run app.py
```

---

## Usage

1. Upload a count matrix (CSV, TSV, TXT, Excel, or GZ)
2. Review auto-detected columns and dataset type
3. Assign samples to conditions and run DESeq2
4. Explore figures and enrichment results

---

## Notes

- Starts from a count matrix — raw FASTQ processing requires an upstream pipeline (Galaxy, HPC, etc.)
- Internet connection required for GO/KEGG enrichment (Enrichr API)
- DESeq2 runtime: ~30s for 8 samples, ~5 min for 50 samples
