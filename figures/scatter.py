"""
figures/scatter.py
------------------
Flexible two-sample or two-column scatter plot.

Primary use cases:
  1. Compare expression between two samples (replicate agreement, treatment vs control).
  2. Compare any two numeric columns — e.g. log2FC vs baseMean (manual MA),
     or two different normalisation methods.

Features:
  - Auto-selects the first two sample columns when no explicit columns are chosen.
  - Pearson r and R² annotated on the plot.
  - Optional identity line (y = x).
  - Optional log₂ transform.
  - Points coloured by significance when DE columns are present.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import pearsonr

from figures._base import apply_publication_layout, get_label_column, add_top_gene_labels
from figures._gene_selector import _is_de_stat_col

# ---------------------------------------------------------------------------
# Plugin identity
# ---------------------------------------------------------------------------

FIGURE_ID    = "scatter"
FIGURE_LABEL = "Scatter Plot"

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

_DEFAULT_LOG_TRANSFORM  = True
_DEFAULT_IDENTITY_LINE  = True
_DEFAULT_PADJ_THRESHOLD = 0.05
_COLOR_SIG = "#d6604d"
_COLOR_NS  = "#bababa"


# ---------------------------------------------------------------------------
# Public render function
# ---------------------------------------------------------------------------

def render(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    settings: dict[str, Any],
) -> go.Figure:
    log_transform  = bool(settings.get("log_transform",  _DEFAULT_LOG_TRANSFORM))
    identity_line  = bool(settings.get("identity_line",  _DEFAULT_IDENTITY_LINE))
    padj_threshold = float(settings.get("padj_threshold", _DEFAULT_PADJ_THRESHOLD))

    # User can explicitly pick columns; otherwise auto-detect
    x_col = settings.get("x_column")
    y_col = settings.get("y_column")

    x_col, y_col = _resolve_columns(df, canon_map, x_col, y_col)
    x_vals, y_vals, labels, sig_mask = _prepare_data(
        df, canon_map, x_col, y_col, log_transform, padj_threshold
    )

    return _build_figure(
        x_vals, y_vals, labels, sig_mask,
        x_col, y_col, log_transform, identity_line, settings,
    )


# ---------------------------------------------------------------------------
# Column resolution
# ---------------------------------------------------------------------------

def _resolve_columns(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    x_col: str | None,
    y_col: str | None,
) -> tuple[str, str]:
    """Pick x and y columns, falling back to the first two sample columns."""
    if x_col and y_col and x_col in df.columns and y_col in df.columns:
        return x_col, y_col

    annotation_raw = set(canon_map.values())
    sample_cols = [
        c for c in df.select_dtypes(include="number").columns
        if c not in annotation_raw and not _is_de_stat_col(c)
    ]

    if len(sample_cols) >= 2:
        return sample_cols[0], sample_cols[1]

    # Fall back to any two numeric columns
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if len(numeric_cols) >= 2:
        return numeric_cols[0], numeric_cols[1]

    raise ValueError(
        "Scatter plot requires at least 2 numeric columns. "
        "Could not find suitable columns automatically."
    )


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def _prepare_data(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    x_col: str,
    y_col: str,
    log_transform: bool,
    padj_threshold: float,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray | None]:
    x = pd.to_numeric(df[x_col], errors="coerce")
    y = pd.to_numeric(df[y_col], errors="coerce")

    gene_col = get_label_column(canon_map, df.columns.tolist())
    labels = (
        df[gene_col].astype(str).tolist()
        if gene_col and gene_col in df.columns
        else df.index.astype(str).tolist()
    )

    # Build valid mask
    valid = x.notna() & y.notna()
    if log_transform:
        valid &= (x >= 0) & (y >= 0)

    x_vals = x[valid].to_numpy(dtype=float)
    y_vals = y[valid].to_numpy(dtype=float)
    labels = [labels[i] for i in x[valid].index]

    if log_transform:
        x_vals = np.log2(x_vals + 1)
        y_vals = np.log2(y_vals + 1)

    # Significance colouring if padj available
    sig_mask: np.ndarray | None = None
    padj_col = canon_map.get("adjusted_p") or canon_map.get("p_value")
    if padj_col and padj_col in df.columns:
        padj = pd.to_numeric(df[padj_col], errors="coerce")[valid].to_numpy()
        sig_mask = padj < padj_threshold

    # Downsample non-significant points for browser performance
    _MAX = 5000
    if len(x_vals) > _MAX:
        sig_indices = np.where(sig_mask)[0]
        ns_indices  = np.where(~sig_mask)[0]
        if len(ns_indices) > _MAX - len(sig_indices):
            ns_sampled = np.random.default_rng(42).choice(
                ns_indices, max(0, _MAX - len(sig_indices)), replace=False
            )
        else:
            ns_sampled = ns_indices
        keep     = np.concatenate([sig_indices, ns_sampled])
        x_vals   = x_vals[keep]
        y_vals   = y_vals[keep]
        labels   = [labels[i] for i in keep] if labels else labels
        sig_mask = sig_mask[keep]

    return x_vals, y_vals, labels, sig_mask


# ---------------------------------------------------------------------------
# Figure construction
# ---------------------------------------------------------------------------

def _build_figure(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    labels: list[str],
    sig_mask: np.ndarray | None,
    x_col: str,
    y_col: str,
    log_transform: bool,
    identity_line: bool,
    settings: dict[str, Any],
) -> go.Figure:

    # Pearson correlation
    r_val, p_val = pearsonr(x_vals, y_vals) if len(x_vals) > 2 else (float("nan"), float("nan"))
    r2 = r_val ** 2

    color_sig = settings.get("color_sig", _COLOR_SIG)
    color_ns  = settings.get("color_ns",  _COLOR_NS)

    fig = go.Figure()

    def _scatter(x, y, lbls, name, color, size=5, opacity=0.7):
        if len(x) == 0:
            return
        fig.add_trace(go.Scatter(
            x    = x, y = y,
            mode = "markers",
            name = name,
            marker = dict(color=color, size=size, opacity=opacity,
                          line=dict(width=0.3, color="white")),
            customdata = [[l] for l in lbls],
            hovertemplate = (
                "<b>%{customdata[0]}</b><br>"
                f"{x_col}: %{{x:.3f}}<br>"
                f"{y_col}: %{{y:.3f}}<br>"
                "<extra></extra>"
            ),
        ))

    if sig_mask is not None:
        _scatter(x_vals[~sig_mask], y_vals[~sig_mask],
                 [labels[i] for i, m in enumerate(sig_mask) if not m],
                 "Not significant", color_ns, size=4, opacity=0.5)
        _scatter(x_vals[sig_mask], y_vals[sig_mask],
                 [labels[i] for i, m in enumerate(sig_mask) if m],
                 "Significant", color_sig, size=6, opacity=0.85)
    else:
        _scatter(x_vals, y_vals, labels, "Genes",
                 settings.get("color_palette", [_COLOR_NS])[0])

    # Identity line y = x
    if identity_line:
        lim = (min(x_vals.min(), y_vals.min()), max(x_vals.max(), y_vals.max()))
        fig.add_shape(
            type="line", x0=lim[0], y0=lim[0], x1=lim[1], y1=lim[1],
            line=dict(color="black", width=1, dash="dash"),
        )

    # Correlation annotation
    if not np.isnan(r_val):
        fig.add_annotation(
            text=f"r = {r_val:.3f}  R² = {r2:.3f}",
            xref="paper", yref="paper", x=0.05, y=0.95,
            showarrow=False, bgcolor="white", bordercolor="grey",
            borderwidth=1, font=dict(size=12),
        )

    prefix = "log₂ " if log_transform else ""
    # Auto label top N extreme genes (by distance from origin)
    top_n_labels = int(settings.get("top_n_labels", 0))
    if top_n_labels > 0 and labels:
        import pandas as pd, numpy as np, plotly.graph_objects as _go
        dist = np.sqrt(x_vals**2 + y_vals**2)
        top_idx = np.argsort(dist)[::-1][:top_n_labels]
        fig.add_trace(_go.Scatter(
            x            = x_vals[top_idx],
            y            = y_vals[top_idx],
            mode         = "text",
            text         = [labels[i] for i in top_idx],
            textposition = "top center",
            textfont     = dict(size=9, color="black"),
            showlegend   = False,
            hoverinfo    = "skip",
        ))

    apply_publication_layout(
        fig, settings,
        title   = settings.get("title") or f"{x_col} vs {y_col}",
        x_label = settings.get("x_label") or f"{prefix}{x_col}",
        y_label = settings.get("y_label") or f"{prefix}{y_col}",
    )
    return fig
