"""
figures/histogram.py
--------------------
Dual histogram: log2 fold-change distribution + p-value distribution.

Rendered as a two-panel subplot so the researcher sees both distributions
side by side in a single figure.  Each panel can also be requested
individually via settings["mode"]: "fc", "pvalue", or "both" (default).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from figures._base import apply_publication_layout

# ---------------------------------------------------------------------------
# Plugin identity
# ---------------------------------------------------------------------------

FIGURE_ID    = "histogram"
FIGURE_LABEL = "FC & P-value Histograms"

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

_DEFAULT_N_BINS:      int   = 60
_DEFAULT_PADJ_THRESH: float = 0.05
_COLOR_SIG   = "#d6604d"
_COLOR_NS    = "#bababa"
_COLOR_FC    = "#2166ac"


# ---------------------------------------------------------------------------
# Public render function
# ---------------------------------------------------------------------------

def render(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    settings: dict[str, Any],
) -> go.Figure:
    log2fc_col = canon_map.get("log2fc")
    pval_col   = canon_map.get("p_value")
    padj_col   = canon_map.get("adjusted_p")
    p_col      = padj_col or pval_col   # prefer adjusted

    if not log2fc_col and not p_col:
        raise ValueError(
            "Histogram requires at least a log2 fold-change or p-value column."
        )

    n_bins      = int(settings.get("n_bins", _DEFAULT_N_BINS))
    padj_thresh = float(settings.get("padj_threshold", _DEFAULT_PADJ_THRESH))
    mode        = str(settings.get("mode", "both"))   # "fc", "pvalue", "both"

    show_fc  = mode in {"fc",  "both"} and log2fc_col is not None
    show_pv  = mode in {"pvalue", "both"} and p_col is not None
    n_panels = int(show_fc) + int(show_pv)

    if n_panels == 0:
        raise ValueError("No plottable columns found for histogram.")

    return _build_figure(df, log2fc_col, p_col, padj_col,
                         show_fc, show_pv, n_bins, padj_thresh, settings)


# ---------------------------------------------------------------------------
# Figure construction
# ---------------------------------------------------------------------------

def _build_figure(
    df: pd.DataFrame,
    log2fc_col: str | None,
    p_col: str | None,
    padj_col: str | None,
    show_fc: bool,
    show_pv: bool,
    n_bins: int,
    padj_thresh: float,
    settings: dict[str, Any],
) -> go.Figure:

    n_panels = int(show_fc) + int(show_pv)
    subtitles = []
    if show_fc:  subtitles.append("log₂ Fold Change Distribution")
    if show_pv:  subtitles.append("P-value Distribution")

    fig = make_subplots(
        rows=1, cols=n_panels,
        subplot_titles=subtitles,
        horizontal_spacing=0.12,
    )

    col_idx = 1

    # ── FC histogram ──────────────────────────────────────────────────────
    if show_fc and log2fc_col:
        fc_vals = pd.to_numeric(df[log2fc_col], errors="coerce").dropna()

        # Colour bars by significance if padj available
        if padj_col and padj_col in df.columns:
            padj_vals = pd.to_numeric(df[padj_col], errors="coerce")
            sig_mask  = (padj_vals < padj_thresh).reindex(fc_vals.index).fillna(False)
            _add_fc_histogram(fig, fc_vals[~sig_mask], "Not significant", _COLOR_NS,  col_idx, n_bins)
            _add_fc_histogram(fig, fc_vals[ sig_mask], "Significant",     _COLOR_SIG, col_idx, n_bins)
        else:
            _add_fc_histogram(fig, fc_vals, "All genes", _COLOR_FC, col_idx, n_bins)

        fig.add_vline(x=0, line_color="black", line_width=1.2, row=1, col=col_idx)
        fig.update_xaxes(title_text=f"log₂FC ({log2fc_col})", row=1, col=col_idx)
        fig.update_yaxes(title_text="Gene count", row=1, col=col_idx)
        col_idx += 1

    # ── P-value histogram ─────────────────────────────────────────────────
    if show_pv and p_col:
        pv_vals = pd.to_numeric(df[p_col], errors="coerce").dropna()
        pv_vals = pv_vals[(pv_vals >= 0) & (pv_vals <= 1)]

        fig.add_trace(
            go.Histogram(
                x       = pv_vals,
                nbinsx  = n_bins,
                marker  = dict(color=_COLOR_FC, opacity=0.75,
                               line=dict(color="white", width=0.4)),
                name    = p_col,
                showlegend = False,
                hovertemplate = "p-value: %{x:.3f}<br>Count: %{y}<extra></extra>",
            ),
            row=1, col=col_idx,
        )
        # Significance threshold line
        fig.add_vline(
            x=padj_thresh, line_dash="dash", line_color="red",
            line_width=1.5, row=1, col=col_idx,
            annotation_text=f"threshold={padj_thresh}",
            annotation_position="top right",
            annotation_font_size=10,
        )
        p_label = "adj. p-value" if p_col == padj_col else "p-value"
        fig.update_xaxes(title_text=f"{p_label} ({p_col})", row=1, col=col_idx)
        fig.update_yaxes(title_text="Gene count", row=1, col=col_idx)

    # Shared layout
    fig.update_layout(
        title      = settings.get("title") or "Differential Expression Distributions",
        barmode    = "overlay",
        legend     = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template   = settings.get("template", "plotly_white"),
        font       = dict(
            family = settings.get("font_family", "Arial"),
            size   = settings.get("font_size", 14),
        ),
        width  = settings.get("width",  900),
        height = settings.get("height", 500),
        margin = dict(l=70, r=40, t=90, b=70),
    )
    return fig


def _add_fc_histogram(
    fig: go.Figure,
    values: pd.Series,
    name: str,
    color: str,
    col: int,
    n_bins: int,
) -> None:
    if values.empty:
        return
    fig.add_trace(
        go.Histogram(
            x       = values,
            nbinsx  = n_bins,
            name    = name,
            marker  = dict(color=color, opacity=0.7, line=dict(color="white", width=0.4)),
            hovertemplate = "log₂FC: %{x:.2f}<br>Count: %{y}<extra></extra>",
        ),
        row=1, col=col,
    )
