"""
figures/_gene_selector.py
--------------------------
Shared gene selection logic used by all figure modules.

Selection modes (applied in order, first match wins):
  1. explicit   — user typed specific gene names
  2. top_var    — top N most variable genes (default for expression matrices)
  3. top_de     — top N by adjusted p-value (default when DE columns present)
  4. top_n      — top N by total count across samples (last resort)

All modes hard-cap at MAX_RENDER_GENES to protect the browser.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# Hard cap — never send more than this many gene rows to the browser
MAX_RENDER_GENES = 500


# Columns that are never sample expression columns regardless of naming
_DE_STAT_COLS = {
    # DESeq2 stat columns
    "lfcse", "lfcSE", "lfc_se", "se", "stderr", "stderror",
    "stat", "statistic", "waldstatistic",
    "gene_id_deseq2", "geneid_deseq2",
    # DESeq2 result columns
    "padj", "pvalue", "pval", "adjpvalue", "adjustedpvalue", "fdr",
    "log2foldchange", "log2fc", "lfc", "foldchange",
    "basemean", "base_mean", "meanexpression",
    # edgeR columns
    "logfc", "logcpm", "unshrunklogfc", "f", "lr",
    # limma columns
    "avexpr", "avelevel", "b", "t",
}


def _is_de_stat_col(col: str) -> bool:
    """Return True if column name looks like a DE statistic, not a sample."""
    normalised = col.lower().replace("_", "").replace(".", "").replace("-", "")
    return normalised in _DE_STAT_COLS


def select_genes(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    sample_cols: list[str],
    settings: dict[str, Any],
) -> pd.DataFrame:
    """
    Return a subset of *df* containing only the genes to plot.

    Parameters
    ----------
    df:
        Full DataFrame (all genes).
    canon_map:
        {canonical -> raw_column_name} from DetectionResult.
    sample_cols:
        List of sample expression column names.
    settings:
        User settings dict — reads keys:
          "gene_list"   : list[str] | None  — explicit gene names/IDs
          "top_n"       : int               — how many genes to show
          "select_mode" : str               — "top_var" | "top_de" | "top_count"

    Returns
    -------
    pd.DataFrame
        Filtered to the selected genes, index reset.
    """
    top_n       = min(int(settings.get("top_n", 50)), MAX_RENDER_GENES)
    gene_list   = settings.get("gene_list")     # explicit list from UI
    select_mode = settings.get("select_mode", _auto_mode(canon_map))

    # Prefer gene symbol (Gene_name) over Ensembl ID (Gene_ID)
    gene_col = canon_map.get("gene_name") or canon_map.get("gene_id")

    # ── 1. Explicit gene list ────────────────────────────────────────────────
    if gene_list:
        return _select_explicit(df, gene_col, gene_list, sample_cols)

    # ── 2. Top variable ──────────────────────────────────────────────────────
    if select_mode == "top_var":
        return _select_top_var(df, sample_cols, top_n)

    # ── 3. Top DE (by adj p-value) ───────────────────────────────────────────
    if select_mode == "top_de":
        padj_col = canon_map.get("adjusted_p") or canon_map.get("p_value")
        if padj_col and padj_col in df.columns:
            return _select_top_de(df, padj_col, top_n)

    # ── 4. Fallback: top by total count ──────────────────────────────────────
    return _select_top_count(df, sample_cols, top_n)


def get_all_gene_names(df: pd.DataFrame, canon_map: dict[str, str]) -> list[str]:
    """
    Return sorted list of all gene names/IDs for the multiselect widget.
    Prefers gene symbol column over Ensembl ID column.
    """
    # Prefer gene symbol (Gene_name) over Ensembl ID (Gene_ID)
    gene_col = canon_map.get("gene_name") or canon_map.get("gene_id")
    if gene_col and gene_col in df.columns:
        return sorted(df[gene_col].dropna().astype(str).unique().tolist())
    return []


# ---------------------------------------------------------------------------
# Mode auto-detection
# ---------------------------------------------------------------------------

def _auto_mode(canon_map: dict[str, str]) -> str:
    """Pick the best default selection mode based on what columns are available."""
    if canon_map.get("adjusted_p") or canon_map.get("p_value"):
        return "top_de"
    return "top_var"


# ---------------------------------------------------------------------------
# Selection strategies
# ---------------------------------------------------------------------------

def _select_explicit(
    df: pd.DataFrame,
    gene_col: str | None,
    gene_list: list[str],
    sample_cols: list[str],
) -> pd.DataFrame:
    """Filter to rows where gene name/ID matches any entry in gene_list."""
    if not gene_col or gene_col not in df.columns:
        return df.head(len(gene_list))

    # Case-insensitive match against both gene name and ID columns
    gene_list_lower = {g.lower() for g in gene_list}
    mask = df[gene_col].astype(str).str.lower().isin(gene_list_lower)

    # Also try partial match (e.g. "TP53" matches "TP53.1")
    if mask.sum() == 0:
        mask = df[gene_col].astype(str).str.lower().apply(
            lambda x: any(g in x for g in gene_list_lower)
        )

    result = df[mask].copy()
    if result.empty:
        raise ValueError(
            f"None of the specified genes were found: {', '.join(gene_list[:5])}. "
            "Check spelling or try the gene ID instead of the symbol."
        )
    return result.reset_index(drop=True)


def _select_top_var(
    df: pd.DataFrame,
    sample_cols: list[str],
    top_n: int,
) -> pd.DataFrame:
    """Select genes with the highest variance across samples."""
    expr = df[sample_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    # Log1p first so high-count genes don't dominate
    variance = np.log1p(expr).var(axis=1)
    idx = variance.nlargest(top_n).index
    return df.loc[idx].reset_index(drop=True)


def _select_top_de(
    df: pd.DataFrame,
    padj_col: str,
    top_n: int,
) -> pd.DataFrame:
    """Select genes with the smallest adjusted p-value."""
    padj = pd.to_numeric(df[padj_col], errors="coerce")
    idx  = padj.nsmallest(top_n).index
    return df.loc[idx].reset_index(drop=True)


def _select_top_count(
    df: pd.DataFrame,
    sample_cols: list[str],
    top_n: int,
) -> pd.DataFrame:
    """Select genes with the highest total count across all samples."""
    expr  = df[sample_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    total = expr.sum(axis=1)
    idx   = total.nlargest(top_n).index
    return df.loc[idx].reset_index(drop=True)
