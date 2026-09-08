"""
examples/generate_examples.py
------------------------------
Generate synthetic but realistic example datasets for testing and demonstration.

Run once:
    python examples/generate_examples.py

Creates:
    examples/deseq2_example.csv       — DESeq2 differential expression results
    examples/expression_matrix.csv    — VST-normalised count matrix (genes × samples)
    examples/edger_example.tsv        — edgeR-style results (different column names)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).parent
RNG     = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# Realistic gene name pool
# ---------------------------------------------------------------------------

GENE_SYMBOLS = [
    "TP53","BRCA1","BRCA2","EGFR","MYC","KRAS","PTEN","RB1","VHL","APC",
    "MLH1","MSH2","NF1","NF2","RET","MEN1","CDKN2A","SMAD4","STK11","CDH1",
    "VEGFA","HIF1A","TNF","IL6","IL1B","CXCL8","CCL2","IFNG","IL10","TGF1",
    "GAPDH","ACTB","B2M","HPRT1","RPLP0","SDHA","TBP","YWHAZ","HMBS","UBC",
    "CDK2","CDK4","CDK6","CCND1","CCNE1","CCNB1","PCNA","MCM2","E2F1","MKI67",
    "BCL2","BAX","CASP3","CASP9","APAF1","CYCS","MCL1","BID","PUMA","NOXA",
    "AKT1","PIK3CA","MTOR","PTEN","TSC1","TSC2","RHEB","S6K1","4EBP1","PDK1",
    "MAPK1","MAPK3","RAF1","MAP2K1","MAP2K2","HRAS","NRAS","BRAF","SOS1","GRB2",
    "STAT1","STAT3","JAK1","JAK2","SOCS1","SOCS3","IRF1","IRF3","IRF7","MX1",
    "TGFB1","SMAD2","SMAD3","SMAD7","ACTA2","COL1A1","FN1","VIM","CDH2","SNAI1",
] * 20   # repeat to get 1000 genes

N_GENES   = 1000
N_SAMPLES = 6

# ---------------------------------------------------------------------------
# 1. DESeq2-style results
# ---------------------------------------------------------------------------

def make_deseq2(n: int = N_GENES) -> pd.DataFrame:
    genes    = GENE_SYMBOLS[:n]
    base     = RNG.exponential(200, n)
    log2fc   = RNG.normal(0, 1.5, n)
    # ~15 % significant
    is_de    = RNG.random(n) < 0.15
    log2fc   = np.where(is_de, RNG.choice([-1,1], n) * RNG.uniform(1.5, 4, n), log2fc * 0.3)
    stat     = log2fc / RNG.uniform(0.1, 0.5, n)
    pvalue   = np.exp(-0.5 * stat**2) / 2
    pvalue   = np.clip(pvalue, 1e-300, 1.0)
    padj     = np.clip(pvalue * n / (np.argsort(np.argsort(pvalue)) + 1), 0, 1)

    return pd.DataFrame({
        "Gene":           genes,
        "baseMean":       base.round(2),
        "log2FoldChange": log2fc.round(4),
        "lfcSE":          RNG.uniform(0.05, 0.4, n).round(4),
        "stat":           stat.round(4),
        "pvalue":         pvalue,
        "padj":           padj,
        "Sample_ctrl_1":  (base * RNG.lognormal(0, 0.2, n)).round(1),
        "Sample_ctrl_2":  (base * RNG.lognormal(0, 0.2, n)).round(1),
        "Sample_ctrl_3":  (base * RNG.lognormal(0, 0.2, n)).round(1),
        "Sample_treat_1": (base * np.exp2(log2fc) * RNG.lognormal(0, 0.2, n)).round(1),
        "Sample_treat_2": (base * np.exp2(log2fc) * RNG.lognormal(0, 0.2, n)).round(1),
        "Sample_treat_3": (base * np.exp2(log2fc) * RNG.lognormal(0, 0.2, n)).round(1),
    })


# ---------------------------------------------------------------------------
# 2. Expression matrix (VST-normalised counts)
# ---------------------------------------------------------------------------

def make_expression_matrix(n: int = N_GENES) -> pd.DataFrame:
    genes   = GENE_SYMBOLS[:n]
    # Two conditions, 3 replicates each
    base    = RNG.exponential(8, n)   # log-scale mean
    noise   = RNG.normal(0, 0.4, (n, N_SAMPLES))
    cond_effect = np.zeros((n, N_SAMPLES))
    cond_effect[:, 3:] = RNG.normal(0, 0.8, (n, 3))  # treatment offset

    matrix = base[:, None] + noise + cond_effect
    df = pd.DataFrame(matrix.round(3), columns=[
        "ctrl_1","ctrl_2","ctrl_3",
        "treat_1","treat_2","treat_3",
    ])
    df.insert(0, "gene_symbol", genes)
    return df


# ---------------------------------------------------------------------------
# 3. edgeR-style (different column names — tests auto-detection)
# ---------------------------------------------------------------------------

def make_edger(n: int = N_GENES) -> pd.DataFrame:
    base = make_deseq2(n)
    return pd.DataFrame({
        "SYMBOL":     base["Gene"],
        "AveExpr":    base["baseMean"],
        "logFC":      base["log2FoldChange"],
        "F":          base["stat"].abs(),
        "P.Value":    base["pvalue"],
        "adj.P.Val":  base["padj"],
    })


# ---------------------------------------------------------------------------
# Write files
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    deseq2 = make_deseq2()
    deseq2.to_csv(OUT_DIR / "deseq2_example.csv", index=False)
    print(f" deseq2_example.csv  ({len(deseq2)} genes, {len(deseq2.columns)} columns)")

    expr = make_expression_matrix()
    expr.to_csv(OUT_DIR / "expression_matrix.csv", index=False)
    print(f" expression_matrix.csv  ({len(expr)} genes, {len(expr.columns)} columns)")

    edger = make_edger()
    edger.to_csv(OUT_DIR / "edger_example.tsv", sep="\t", index=False)
    print(f" edger_example.tsv  ({len(edger)} genes, edgeR column names)")


if __name__ == "__main__":
    main()
