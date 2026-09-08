"""
figures/correlation.py
----------------------
Sample-to-sample correlation heatmap.

Uses top N most variable genes for correlation computation (default 2000).
The plot itself only has N_SAMPLES × N_SAMPLES cells — always fast to render.
"""

from __future__ import annotations
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist

from figures._base import apply_publication_layout
from figures._gene_selector import select_genes, _is_de_stat_col

FIGURE_ID    = "correlation"
FIGURE_LABEL = "Sample Correlation Heatmap"

_DEFAULT_COLORSCALE  = "RdBu"
_DEFAULT_METHOD      = "pearson"
_CORR_MAX_GENES      = 2000


def render(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    settings: dict[str, Any],
) -> go.Figure:
    method     = str(settings.get("corr_method", _DEFAULT_METHOD))
    colorscale = str(settings.get("colorscale",  _DEFAULT_COLORSCALE))

    annotation_raw = set(canon_map.values())
    sample_cols = [
        c for c in df.select_dtypes(include="number").columns
        if c not in annotation_raw and not _is_de_stat_col(c)
    ]
    if len(sample_cols) < 2:
        raise ValueError("Correlation heatmap requires at least 2 sample columns.")

    # Select genes for computing correlation
    corr_settings = dict(settings)
    if not corr_settings.get("gene_list"):
        corr_settings["top_n"]       = min(int(settings.get("top_n", _CORR_MAX_GENES)), _CORR_MAX_GENES)
        corr_settings["select_mode"] = "top_var"

    sub = select_genes(df, canon_map, sample_cols, corr_settings)

    expr = (
        sub[sample_cols]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )
    corr_matrix = expr.corr(method=method).to_numpy().astype(float)

    order        = _cluster_order(corr_matrix)
    corr_ordered = corr_matrix[order, :][:, order]
    labels       = [sample_cols[i] for i in order]

    return _build_figure(corr_ordered, labels, colorscale, method, len(sub), settings)


def _cluster_order(corr_matrix: np.ndarray) -> list[int]:
    n = corr_matrix.shape[0]
    if n < 3:
        return list(range(n))
    dist = pdist(corr_matrix, metric="euclidean")
    link = linkage(dist, method="average")
    return list(leaves_list(link))


def _build_figure(
    corr_matrix: np.ndarray,
    labels: list[str],
    colorscale: str,
    method: str,
    n_genes_used: int,
    settings: dict[str, Any],
) -> go.Figure:
    n = len(labels)
    text = [[f"{corr_matrix[i,j]:.2f}" for j in range(n)] for i in range(n)]

    fig = go.Figure(go.Heatmap(
        z            = corr_matrix,
        x            = labels,
        y            = labels,
        colorscale   = colorscale,
        zmin=-1, zmax=1,
        text         = text,
        texttemplate = "%{text}",
        textfont     = dict(size=max(7, 12 - n // 4)),
        colorbar     = dict(
            title    = f"{method.capitalize()}\ncorrelation",
            thickness= 15, len=0.8,
            tickvals = [-1, -0.5, 0, 0.5, 1],
        ),
        hovertemplate=(
            "Sample A: %{y}<br>Sample B: %{x}<br>"
            f"{method.capitalize()} r: %{{z:.3f}}<extra></extra>"
        ),
    ))

    size = max(450, min(80 * n, 900))
    apply_publication_layout(
        fig, settings,
        title   = settings.get("title") or f"Sample Correlation ({method.capitalize()}, {n_genes_used:,} genes)",
        x_label = "", y_label = "",
    )
    fig.update_layout(
        width  = settings.get("width",  size),
        height = settings.get("height", size),
        xaxis  = dict(tickangle=-45),
    )
    return fig
