"""
figures/_base.py
----------------
Base class and shared settings schema that every figure module inherits.

Figure modules are NOT required to subclass BaseFigure — the plugin system
uses duck typing (FIGURE_ID, FIGURE_LABEL, render).  This module exists to
provide reusable helpers and a consistent settings contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import plotly.graph_objects as go

from config import PLOT_DEFAULTS


# ---------------------------------------------------------------------------
# Shared plot settings (passed as dict in practice; dataclass for docs/IDE)
# ---------------------------------------------------------------------------

@dataclass
class PlotSettings:
    """
    Standard user-adjustable settings surfaced in the Streamlit sidebar.
    Each figure module reads only the keys it needs.
    """
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    font_family: str = PLOT_DEFAULTS.font_family
    font_size: int = PLOT_DEFAULTS.font_size
    width: int = PLOT_DEFAULTS.width
    height: int = PLOT_DEFAULTS.height
    color_palette: list[str] = field(default_factory=lambda: list(PLOT_DEFAULTS.color_palette))
    template: str = PLOT_DEFAULTS.template

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "x_label": self.x_label,
            "y_label": self.y_label,
            "font_family": self.font_family,
            "font_size": self.font_size,
            "width": self.width,
            "height": self.height,
            "color_palette": self.color_palette,
            "template": self.template,
        }


# ---------------------------------------------------------------------------
# Shared layout helper
# ---------------------------------------------------------------------------

def get_label_column(
    canon_map: dict[str, str],
    df_columns: list[str],
) -> str | None:
    """
    Return the best column to use for gene labels in hover/annotations.
    Prefers gene symbol (Gene_name, Symbol) over Ensembl ID (Gene_ID).
    Falls back to gene_id if no symbol column found.
    """
    # Prefer gene_name (human-readable symbol) over gene_id (Ensembl ID)
    for role in ("gene_name", "gene_id"):
        col = canon_map.get(role)
        if col and col in df_columns:
            return col
    return None


def add_top_gene_labels(
    fig,
    plot_df,
    x_col: str,
    y_col: str,
    label_col: str,
    top_n: int,
    padj_col: str | None = None,
    lfc_col: str | None = None,
) -> None:
    """
    Add text labels for the top N most significant/extreme genes.
    Splits evenly between up and down if lfc_col provided,
    otherwise takes top N by y_col magnitude.

    Parameters
    ----------
    fig:       Plotly Figure to add labels to
    plot_df:   DataFrame with x_col, y_col, label_col columns
    x_col:     x-axis column name in plot_df
    y_col:     y-axis column name (higher = more significant)
    label_col: gene name column
    top_n:     total labels to show
    padj_col:  optional padj column to filter significant only
    lfc_col:   optional lfc column to split up/down
    """
    import plotly.graph_objects as go
    import pandas as pd

    if top_n <= 0 or label_col not in plot_df.columns:
        return

    df = plot_df.copy()

    # Only label significant genes if padj available
    if padj_col and padj_col in df.columns:
        import pandas as pd
        sig = pd.to_numeric(df[padj_col], errors="coerce") < 0.05
        df = df[sig]

    if df.empty:
        return

    half = max(1, top_n // 2)

    if lfc_col and lfc_col in df.columns:
        # Split between up and down
        up   = df[pd.to_numeric(df[lfc_col], errors="coerce") > 0].nlargest(half, y_col)
        down = df[pd.to_numeric(df[lfc_col], errors="coerce") < 0].nlargest(half, y_col)
        top  = pd.concat([up, down])
    else:
        top = df.nlargest(top_n, y_col)

    if top.empty:
        return

    fig.add_trace(go.Scatter(
        x            = top[x_col],
        y            = top[y_col],
        mode         = "text",
        text         = top[label_col],
        textposition = "top center",
        textfont     = dict(size=9, color="black"),
        showlegend   = False,
        hoverinfo    = "skip",
    ))


def apply_publication_layout(
    fig: go.Figure,
    settings: dict[str, Any],
    *,
    x_label: str | None = None,
    y_label: str | None = None,
    title: str | None = None,
) -> go.Figure:
    """
    Apply consistent publication-quality layout to *fig*.

    Values in *settings* take precedence over function-level defaults.
    """
    fig.update_layout(
        title=dict(
            text=settings.get("title") or title or "",
            font=dict(
                size=settings.get("font_size", PLOT_DEFAULTS.font_size) + 4,
                family=settings.get("font_family", PLOT_DEFAULTS.font_family),
            ),
        ),
        xaxis_title=settings.get("x_label") or x_label or "",
        yaxis_title=settings.get("y_label") or y_label or "",
        font=dict(
            family=settings.get("font_family", PLOT_DEFAULTS.font_family),
            size=settings.get("font_size", PLOT_DEFAULTS.font_size),
        ),
        width=settings.get("width", PLOT_DEFAULTS.width),
        height=settings.get("height", PLOT_DEFAULTS.height),
        template=settings.get("template", PLOT_DEFAULTS.template),
        margin=dict(l=80, r=40, t=80, b=80),
    )
    return fig
