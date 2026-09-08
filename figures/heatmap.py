"""
figures/heatmap.py
------------------
Clustered expression heatmap.

Gene selection modes (set in sidebar):
  - Explicit gene list typed by user
  - Top N most variable genes (expression matrices)
  - Top N by adjusted p-value (DE results)
  - Top N by total count (fallback)

Hard cap: never renders more than 500 gene rows to the browser.
"""

from __future__ import annotations
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist

from figures._base import apply_publication_layout, get_label_column
from figures._gene_selector import select_genes, _is_de_stat_col, MAX_RENDER_GENES

FIGURE_ID    = "heatmap"
FIGURE_LABEL = "Clustered Heatmap"

_DEFAULT_TOP_N      = 50
_DEFAULT_COLORSCALE = "RdBu_r"
_DEFAULT_SELECT_MODE = "top_de"   # top genes by adjusted p-value per spec


def render(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    settings: dict[str, Any],
) -> go.Figure:
    colorscale = settings.get("colorscale", _DEFAULT_COLORSCALE)

    annotation_raw = set(canon_map.values())
    all_sample_cols = [
        c for c in df.select_dtypes(include="number").columns
        if c not in annotation_raw and not _is_de_stat_col(c)
    ]
    if not all_sample_cols:
        raise ValueError(
            "Heatmap needs numeric expression columns (counts, TPM, FPKM…). "
            "None were detected."
        )

    # Filter AND order samples based on user selection.
    # The multiselect preserves insertion order, so selected_samples
    # already encodes the user's desired left-to-right column order.
    selected_samples = settings.get("selected_samples")
    if selected_samples:
        # Keep only valid cols, preserving the user-defined order
        sample_cols = [c for c in selected_samples if c in all_sample_cols]
        if not sample_cols:
            sample_cols = all_sample_cols
    else:
        sample_cols = all_sample_cols

    # Select genes
    # Default to top_de (by padj) per publication standard
    # Override only if user explicitly sets select_mode in settings
    heatmap_settings = dict(settings)
    if "select_mode" not in heatmap_settings or not heatmap_settings.get("select_mode"):
        heatmap_settings["select_mode"] = _DEFAULT_SELECT_MODE
    if "top_n" not in heatmap_settings:
        heatmap_settings["top_n"] = _DEFAULT_TOP_N
    sub = select_genes(df, canon_map, sample_cols, heatmap_settings)

    if sub.shape[0] < 2:
        raise ValueError(
            "Need at least 2 genes to draw a heatmap. "
            "Check your gene list or relax the selection settings."
        )

    gene_col = get_label_column(canon_map, df.columns.tolist())
    gene_labels: list[str] = (
        sub[gene_col].astype(str).tolist()
        if gene_col and gene_col in sub.columns
        else sub.index.astype(str).tolist()
    )

    raw = sub[sample_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()

    # Auto-detect raw counts vs normalised: if values are large integers, log2 transform
    is_raw_counts = (raw.max() > 100) and (raw == raw.astype(int)).mean() > 0.9
    if is_raw_counts:
        raw = np.log2(raw + 1)

    matrix = _zscore_rows(raw)

    # Cluster rows (genes) only — column order is handled by _build_figure
    # which respects the user's selected_samples ordering
    row_order, _ = _cluster(matrix)
    mat_row_ord  = matrix[row_order, :]
    gene_ord     = [gene_labels[i] for i in row_order]

    return _build_figure(mat_row_ord, gene_ord, sample_cols, colorscale, settings)


def _zscore_rows(matrix: np.ndarray) -> np.ndarray:
    means = matrix.mean(axis=1, keepdims=True)
    stds  = matrix.std(axis=1, keepdims=True)
    stds[stds == 0] = 1
    return (matrix - means) / stds


def _cluster(matrix: np.ndarray) -> tuple[list[int], list[int]]:
    """Cluster rows and columns. Returns (row_order, col_order)."""
    def _order(data: np.ndarray) -> list[int]:
        if data.shape[0] < 2:
            return list(range(data.shape[0]))
        dist = pdist(data, metric="euclidean")
        link = linkage(dist, method="average")
        return list(leaves_list(link))
    return _order(matrix), _order(matrix.T)


def _build_figure(
    matrix: np.ndarray,
    gene_labels: list[str],
    sample_labels: list[str],
    colorscale: str,
    settings: dict[str, Any],
) -> go.Figure:
    n_genes, n_samples = matrix.shape
    dynamic_height = max(500, min(18 * n_genes + 150, 2000))

    # Cluster columns optionally.
    # If user has manually ordered samples (via multiselect), skip clustering
    # regardless of the checkbox — their order takes precedence.
    selected_samples = settings.get("selected_samples")
    cluster_cols = bool(settings.get("cluster_cols", False)) and not selected_samples
    if not cluster_cols:
        col_order = list(range(n_samples))
    else:
        from scipy.cluster.hierarchy import linkage, leaves_list
        from scipy.spatial.distance import pdist
        if n_samples >= 2:
            dist = pdist(matrix.T, metric="euclidean")
            link = linkage(dist, method="average")
            col_order = list(leaves_list(link))
        else:
            col_order = list(range(n_samples))

    mat_final  = matrix[:, col_order]
    samp_final = [sample_labels[i] for i in col_order]

    fig = go.Figure(go.Heatmap(
        z          = mat_final,
        x          = samp_final,
        y          = gene_labels,
        colorscale = colorscale,
        zmid       = 0,
        colorbar   = dict(
            title      = dict(text="Z-score", side="right"),
            thickness  = 15,
            len        = 0.6,
            tickvals   = [-2, -1, 0, 1, 2],
        ),
        hovertemplate=(
            "Gene: %{y}<br>Sample: %{x}<br>Z-score: %{z:.2f}<extra></extra>"
        ),
    ))

    apply_publication_layout(
        fig, settings,
        title   = settings.get("title") or "",
        x_label = settings.get("x_label") or "",
        y_label = settings.get("y_label") or "",
    )
    fig.update_layout(
        height = settings.get("height", dynamic_height),
        yaxis  = dict(
            tickfont  = dict(size=max(6, 11 - n_genes // 15)),
            autorange = "reversed",   # top gene at top, matching paper style
            side      = "left",
        ),
        xaxis = dict(
            side     = "bottom",
            tickangle= -45,
        ),
        margin = dict(l=120, r=80, t=60, b=100),
    )
    return fig
