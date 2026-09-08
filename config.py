"""
config.py
---------
All application-wide constants and tunable settings.
Change values here; nothing else needs to be edited.
"""

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Column alias dictionaries
# Keys are canonical names; values are lists of known aliases (lowercased).
# Used by detector.py for fuzzy column matching.
# ---------------------------------------------------------------------------

COLUMN_ALIASES: dict[str, list[str]] = {
    "gene_id": [
        "gene_id", "geneid", "ensembl", "ensembl_gene_id",
        "transcript_id", "feature_id", "id", "gene.id",
    ],
    "gene_name": [
        "gene_name", "genename", "gene_symbol", "symbol", "hgnc",
        "hgnc_symbol", "name", "names", "gene", "mgi_symbol",
        "external_gene_name", "gene.name",
    ],
    "log2fc": [
        "log2foldchange", "log2fc", "logfc", "lfc", "fold_change",
        "foldchange", "fc", "log2_fold_change", "log2.fold.change",
        "m", "logcpm",
    ],
    "p_value": [
        "pvalue", "pval", "p_value", "p.value", "p", "pvalues",
        "raw_p", "p_val",
    ],
    "adjusted_p": [
        "padj", "adj.p.val", "adj_p", "fdr", "bh", "qvalue",
        "q_value", "q.value", "adjusted_p", "adjusted_pvalue",
        "p_adj", "p.adj",
    ],
    "base_mean": [
        "basemean", "base_mean", "avgexpr", "averageexpression",
        "mean_count", "mean.counts", "a",
    ],
    "stat": [
        "stat", "statistic", "test_statistic", "t", "z", "wald_statistic",
    ],
    "lfc_se": [
        "lfcse", "lfc_se", "se", "stderror", "std_error", "stderr",
        "posterior_sd", "lfcse",
    ],
    "gene_id2": [
        "gene_id_deseq2", "geneid_deseq2", "deseq2_gene_id",
    ],
    # featureCounts annotation columns — not sample expression
    "genomic_chr":    ["chr", "chromosome", "chrom"],
    "genomic_start":  ["start", "chromstart"],
    "genomic_end":    ["end", "chromend"],
    "genomic_strand": ["strand"],
    "genomic_length": ["length", "genelength", "feature_length"],
    # Salmon/Kallisto/RSEM columns
    "tx_length":      ["length", "effective_length", "effectivelength",
                       "transcript_length"],
    "tpm":            ["tpm", "transcripts_per_million"],
    "fpkm":           ["fpkm", "rpkm", "cpm"],
    "num_reads":      ["numreads", "num_reads", "expected_count",
                       "est_counts", "estimatedcounts"],
}

# Minimum fuzzy-match ratio (0–100) to accept an alias automatically.
FUZZY_CONFIDENCE_THRESHOLD: int = 80

# ---------------------------------------------------------------------------
# Dataset type heuristics
# Each entry: (dataset_type_label, required_canonical_columns)
# Evaluated in order; first match wins.
# ---------------------------------------------------------------------------

DATASET_TYPE_RULES: list[tuple[str, list[str]]] = [
    ("DESeq2",       ["log2fc", "p_value", "adjusted_p", "base_mean"]),
    ("edgeR",        ["log2fc", "p_value", "adjusted_p"]),
    ("limma",        ["log2fc", "adjusted_p", "stat"]),
    ("DE Generic",   ["log2fc", "p_value"]),
    ("Raw Counts",   []),   # HTSeq / featureCounts / Salmon / Kallisto
    ("Agilent Microarray", []),  # Agilent Feature Extraction
    ("Expression Matrix", []),  # normalised matrix fallback
]

# Heuristics to distinguish Raw Counts from normalised Expression Matrix.
# Raw count matrices typically have:
#   - integer-only numeric columns
#   - many zeros
#   - no fractional values (unlike TPM/FPKM)
RAW_COUNT_INTEGER_THRESHOLD: float = 0.95   # fraction of values that must be integers
RAW_COUNT_ZERO_THRESHOLD:    float = 0.10   # minimum fraction of zeros expected

# Minimum number of numeric columns (excluding known annotation columns)
# for a file to be classified as an expression matrix.
EXPRESSION_MATRIX_MIN_NUMERIC_COLS: int = 3

# ---------------------------------------------------------------------------
# Visualization recommendations keyed by dataset type
# Values are ordered lists of figure module names (matches figures/*.py).
# ---------------------------------------------------------------------------

RECOMMENDED_FIGURES: dict[str, list[str]] = {
    "DESeq2":     ["volcano", "ma_plot", "deg_bar", "heatmap", "gene_boxplot",
                   "pca", "correlation", "sample_distance", "histogram", "enrichment"],
    "edgeR":      ["volcano", "ma_plot", "deg_bar", "heatmap", "gene_boxplot",
                   "pca", "correlation", "sample_distance", "histogram", "enrichment"],
    "limma":      ["volcano", "ma_plot", "deg_bar", "heatmap", "gene_boxplot",
                   "correlation", "sample_distance", "enrichment"],
    "DE Generic": ["volcano", "deg_bar", "histogram", "gene_boxplot", "scatter", "enrichment"],
    "Raw Counts": ["pca", "correlation", "sample_distance",
                   "boxplot", "violin"],   # DE figures unlock after pydeseq2
    "Agilent Microarray": ["boxplot", "violin", "scatter", "histogram"],
    "Expression Matrix": ["pca", "correlation", "sample_distance",
                          "heatmap", "boxplot", "violin"],
}

# ---------------------------------------------------------------------------
# Export settings
# ---------------------------------------------------------------------------

EXPORT_FORMATS: list[str] = ["png", "svg", "pdf", "tiff", "html"]
EXPORT_DPI: int = 300

# ---------------------------------------------------------------------------
# UI strings (keep display text out of logic modules)
# ---------------------------------------------------------------------------

APP_TITLE: str = "RNA-seq Visualizer"
APP_SUBTITLE: str = "Upload · Detect · Explore · Export"
APP_ICON: str = ""

UPLOAD_HELP: str = (
    "Accepted formats: CSV, TSV, TXT, XLSX. "
    "Columns are detected automatically — no renaming required."
)

# ---------------------------------------------------------------------------
# Plot appearance defaults
# ---------------------------------------------------------------------------

@dataclass
class PlotDefaults:
    font_family: str = "Arial"
    font_size: int = 14
    title_font_size: int = 18
    width: int = 900
    height: int = 650
    color_palette: list[str] = field(default_factory=lambda: [
        "#2166ac",   # strong blue
        "#d6604d",   # strong red
        "#4dac26",   # strong green
        "#984ea3",   # strong purple
        "#ff7f00",   # strong orange
        "#e7298a",   # strong pink
        "#a6761d",   # strong brown
        "#1b9e77",   # strong teal
    ])
    template: str = "plotly_white"


PLOT_DEFAULTS = PlotDefaults()
