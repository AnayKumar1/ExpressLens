"""
figures/pca.py
--------------
PCA of samples using top N most variable genes.

Uses all genes for computation by default (variance-based pre-selection
keeps the biology intact while avoiding sending 55k rows to the browser).
The PCA itself plots only N_SAMPLES points — always fast.
"""

from __future__ import annotations
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from figures._base import apply_publication_layout
from figures._gene_selector import select_genes, _is_de_stat_col

FIGURE_ID    = "pca"
FIGURE_LABEL = "PCA"

_DEFAULT_N_COMPONENTS = 2
_DEFAULT_SCALE        = True
_PCA_MAX_GENES        = 5000   # use top 5k most variable — plenty for PCA


def render(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    settings: dict[str, Any],
) -> go.Figure:
    n_components = int(settings.get("n_components", _DEFAULT_N_COMPONENTS))
    scale        = bool(settings.get("scale_features", _DEFAULT_SCALE))

    annotation_raw = set(canon_map.values())
    sample_cols = [
        c for c in df.select_dtypes(include="number").columns
        if c not in annotation_raw and not _is_de_stat_col(c)
    ]
    if not sample_cols:
        raise ValueError("PCA needs numeric sample expression columns.")
    if len(sample_cols) < 2:
        raise ValueError("PCA requires at least 2 samples.")

    # For PCA use top variable genes — but allow explicit list from user
    pca_settings = dict(settings)
    if not pca_settings.get("gene_list"):
        pca_settings["top_n"]       = min(int(settings.get("top_n", _PCA_MAX_GENES)), _PCA_MAX_GENES)
        pca_settings["select_mode"] = "top_var"

    sub = select_genes(df, canon_map, sample_cols, pca_settings)

    # (n_genes × n_samples) -> transpose -> (n_samples × n_genes)
    expr = (
        sub[sample_cols]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .to_numpy()
        .T
    )

    if expr.shape[1] < n_components:
        raise ValueError(
            f"Need at least {n_components} genes for PCA, found {expr.shape[1]}."
        )

    scores, explained = _run_pca(expr, n_components, scale)
    return _build_figure(scores, explained, sample_cols, n_components, settings)


def _run_pca(
    matrix: np.ndarray,
    n_components: int,
    scale: bool,
) -> tuple[np.ndarray, list[float]]:
    if scale:
        matrix = StandardScaler().fit_transform(matrix)
    n_comp = min(n_components, matrix.shape[0], matrix.shape[1])
    pca    = PCA(n_components=n_comp)
    scores = pca.fit_transform(matrix)
    explained = [round(float(v) * 100, 1) for v in pca.explained_variance_ratio_]
    return scores, explained


def _build_figure(
    scores: np.ndarray,
    explained: list[float],
    sample_names: list[str],
    n_components: int,
    settings: dict[str, Any],
) -> go.Figure:
    palette: list[str] = settings.get("color_palette", [
        "#2166ac","#d6604d","#4dac26","#ff7f00",
        "#1b9e77","#e7298a","#984ea3","#ff7f00",
    ])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x    = scores[:, 0],
        y    = scores[:, 1],
        mode = "markers+text",
        text = sample_names,
        textposition = "top center",
        textfont     = dict(size=10),
        marker = dict(
            color  = palette[:len(sample_names)],
            size   = 12,
            opacity= 0.85,
            line   = dict(width=1, color="white"),
        ),
        hovertemplate = (
            "<b>%{text}</b><br>"
            "PC1: %{x:.2f}<br>PC2: %{y:.2f}<extra></extra>"
        ),
    ))

    pc1 = f"PC1 ({explained[0]:.1f}% variance)"
    pc2 = f"PC2 ({explained[1]:.1f}% variance)" if len(explained) > 1 else "PC2"

    apply_publication_layout(
        fig, settings,
        title   = settings.get("title") or "PCA — Sample Clustering",
        x_label = settings.get("x_label") or pc1,
        y_label = settings.get("y_label") or pc2,
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig
