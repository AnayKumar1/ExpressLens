"""
figures/deg_bar.py
------------------
DEG summary showing two tiers side by side:

  Tier 1 — Significant genes (padj < threshold)
    All genes passing the p-value cutoff regardless of fold change.

  Tier 2 — Large effect genes (padj < threshold AND |log2FC| >= lfc_threshold)
    Subset with both statistical significance and biological magnitude.

Showing both tiers avoids confusion — users immediately see how
applying a fold-change filter changes the numbers.
"""

from __future__ import annotations
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from figures._base import apply_publication_layout

FIGURE_ID    = "deg_bar"
FIGURE_LABEL = "DEG Summary Bar Chart"

_DEFAULT_PADJ = 0.05
_DEFAULT_LFC  = 1.0
_COLOR_UP     = "#d6604d"
_COLOR_DOWN   = "#2166ac"


def render(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    settings: dict[str, Any],
) -> go.Figure:

    padj_col = canon_map.get("adjusted_p") or canon_map.get("p_value")
    lfc_col  = canon_map.get("log2fc")

    if not padj_col or padj_col not in df.columns:
        raise ValueError("DEG bar chart requires an adjusted p-value column. Run DESeq2 first.")
    if not lfc_col or lfc_col not in df.columns:
        raise ValueError("DEG bar chart requires a log2 fold change column. Run DESeq2 first.")

    padj_thresh = float(settings.get("padj_threshold", _DEFAULT_PADJ))
    lfc_thresh  = float(settings.get("lfc_threshold",  _DEFAULT_LFC))
    color_up    = settings.get("color_up",   _COLOR_UP)
    color_down  = settings.get("color_down", _COLOR_DOWN)

    padj = pd.to_numeric(df[padj_col], errors="coerce")
    lfc  = pd.to_numeric(df[lfc_col],  errors="coerce")

    # Tier 1 — significant only (padj)
    sig = padj < padj_thresh
    t1_up   = int((sig & (lfc > 0)).sum())
    t1_down = int((sig & (lfc < 0)).sum())
    t1_total = t1_up + t1_down

    # Tier 2 — significant + large effect (padj + |lfc|)
    sig_lfc = sig & (lfc.abs() >= lfc_thresh)
    t2_up   = int((sig_lfc & (lfc > 0)).sum())
    t2_down = int((sig_lfc & (lfc < 0)).sum())
    t2_total = t2_up + t2_down

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[
            f"Significant genes<br><sup>padj < {padj_thresh}</sup>",
            f"Large effect genes<br><sup>padj < {padj_thresh}  &  |log₂FC| ≥ {lfc_thresh}</sup>",
        ],
        horizontal_spacing=0.15,
    )

    def _add_bars(row: int, col: int, n_down: int, n_up: int) -> None:
        y_max = max(n_up, n_down, 1)

        fig.add_trace(go.Bar(
            x            = ["Downregulated"],
            y            = [n_down],
            marker       = dict(color=color_down, line=dict(color="white", width=1)),
            text         = [str(n_down)],
            textposition = "outside",
            textfont     = dict(size=15, color=color_down),
            width        = 0.45,
            showlegend   = False,
            hovertemplate= f"<b>Downregulated</b><br>{n_down} genes<extra></extra>",
        ), row=row, col=col)

        fig.add_trace(go.Bar(
            x            = ["Upregulated"],
            y            = [n_up],
            marker       = dict(color=color_up, line=dict(color="white", width=1)),
            text         = [str(n_up)],
            textposition = "outside",
            textfont     = dict(size=15, color=color_up),
            width        = 0.45,
            showlegend   = False,
            hovertemplate= f"<b>Upregulated</b><br>{n_up} genes<extra></extra>",
        ), row=row, col=col)

        fig.update_yaxes(range=[0, y_max * 1.3], row=row, col=col)

    _add_bars(1, 1, t1_down, t1_up)
    _add_bars(1, 2, t2_down, t2_up)

    # Total annotations below each panel
    fig.add_annotation(
        text=f"<b>Total: {t1_total}</b>",
        xref="x1 domain", yref="y1 domain",
        x=0.5, y=-0.18, showarrow=False,
        font=dict(size=13, color="grey"),
    )
    fig.add_annotation(
        text=f"<b>Total: {t2_total}</b>",
        xref="x2 domain", yref="y2 domain",
        x=0.5, y=-0.18, showarrow=False,
        font=dict(size=13, color="grey"),
    )

    # Divider line between panels
    fig.add_shape(
        type="line",
        xref="paper", yref="paper",
        x0=0.5, y0=0, x1=0.5, y1=1,
        line=dict(color="#e0e0e0", width=1, dash="dot"),
    )

    fig.update_layout(
        title      = dict(
            text = settings.get("title") or "Differentially Expressed Genes",
            font = dict(size=int(settings.get("font_size", 14)) + 4),
        ),
        template   = settings.get("template", "plotly_white"),
        font       = dict(
            family = settings.get("font_family", "Arial"),
            size   = int(settings.get("font_size", 14)),
        ),
        width      = settings.get("width",  750),
        height     = settings.get("height", 480),
        bargap     = 0.35,
        margin     = dict(l=60, r=60, t=100, b=80),
    )

    fig.update_yaxes(title_text="Number of genes", row=1, col=1)
    return fig
