"""
figures/sample_distance.py
--------------------------
Sample-to-sample Euclidean distance heatmap.
Uses top N most variable genes. Plot is always N_SAMPLES × N_SAMPLES.
"""

from __future__ import annotations
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist, squareform

from figures._base import apply_publication_layout
from figures._gene_selector import select_genes, _is_de_stat_col

FIGURE_ID    = "sample_distance"
FIGURE_LABEL = "Sample Distance Heatmap"

_DEFAULT_COLORSCALE   = "Blues_r"
_DEFAULT_LOG_TRANSFORM = True
_DIST_MAX_GENES        = 2000


def render(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    settings: dict[str, Any],
) -> go.Figure:
    colorscale    = str(settings.get("colorscale",     _DEFAULT_COLORSCALE))
    log_transform = bool(settings.get("log_transform", _DEFAULT_LOG_TRANSFORM))

    annotation_raw = set(canon_map.values())
    sample_cols = [
        c for c in df.select_dtypes(include="number").columns
        if c not in annotation_raw and not _is_de_stat_col(c)
    ]
    if len(sample_cols) < 2:
        raise ValueError("Sample distance heatmap requires at least 2 sample columns.")

    dist_settings = dict(settings)
    if not dist_settings.get("gene_list"):
        dist_settings["top_n"]       = min(int(settings.get("top_n", _DIST_MAX_GENES)), _DIST_MAX_GENES)
        dist_settings["select_mode"] = "top_var"

    sub  = select_genes(df, canon_map, sample_cols, dist_settings)
    expr = (
        sub[sample_cols]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .to_numpy()
        .T   # (n_samples × n_genes)
    )
    if log_transform:
        expr = np.log2(expr + 1)

    dist_matrix  = squareform(pdist(expr, metric="euclidean"))
    order        = _cluster_order(dist_matrix)
    dist_ordered = dist_matrix[order, :][:, order]
    labels       = [sample_cols[i] for i in order]

    return _build_figure(dist_ordered, labels, colorscale, len(sub), settings)


def _cluster_order(dist_matrix: np.ndarray) -> list[int]:
    n = dist_matrix.shape[0]
    if n < 3:
        return list(range(n))
    link = linkage(squareform(dist_matrix), method="average")
    return list(leaves_list(link))


def _build_figure(
    dist_matrix: np.ndarray,
    labels: list[str],
    colorscale: str,
    n_genes_used: int,
    settings: dict[str, Any],
) -> go.Figure:
    n    = len(labels)
    text = [[f"{dist_matrix[i,j]:.1f}" for j in range(n)] for i in range(n)]

    fig = go.Figure(go.Heatmap(
        z            = dist_matrix,
        x            = labels,
        y            = labels,
        colorscale   = colorscale,
        text         = text,
        texttemplate = "%{text}",
        textfont     = dict(size=max(7, 12 - n // 4)),
        colorbar     = dict(title="Euclidean\ndistance", thickness=15, len=0.8),
        hovertemplate=(
            "Sample A: %{y}<br>Sample B: %{x}<br>Distance: %{z:.2f}<extra></extra>"
        ),
    ))

    size = max(450, min(80 * n, 900))
    apply_publication_layout(
        fig, settings,
        title   = settings.get("title") or f"Sample Distance ({n_genes_used:,} genes)",
        x_label = "", y_label = "",
    )
    fig.update_layout(
        width  = settings.get("width",  size),
        height = settings.get("height", size),
        xaxis  = dict(tickangle=-45),
    )
    return fig
