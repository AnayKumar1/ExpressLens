"""
figures/volcano.py
------------------
Volcano plot: log2 fold change (x) vs –log10 adjusted p-value (y).

Points are coloured by significance + direction:
  - Up-regulated   (padj < threshold AND log2fc > fc_threshold)
  - Down-regulated (padj < threshold AND log2fc < -fc_threshold)
  - Not significant

Hover shows gene name, exact values, and significance call.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from figures._base import apply_publication_layout, get_label_column, add_top_gene_labels

# ---------------------------------------------------------------------------
# Plugin identity
# ---------------------------------------------------------------------------

FIGURE_ID    = "volcano"
FIGURE_LABEL = "Volcano Plot"

# ---------------------------------------------------------------------------
# Defaults (overridden by settings dict)
# ---------------------------------------------------------------------------

_DEFAULT_PADJ_THRESHOLD: float = 0.05
_DEFAULT_FC_THRESHOLD:   float = 0.0   # |log2fc| cutoff — 0 means colour by padj only
_COLOR_UP   = "#d6604d"
_COLOR_DOWN = "#2166ac"
_COLOR_NS   = "#bababa"


# ---------------------------------------------------------------------------
# Public render function
# ---------------------------------------------------------------------------

def render(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    settings: dict[str, Any],
) -> go.Figure:
    """
    Parameters
    ----------
    df:         Raw DataFrame from parser.
    canon_map:  {canonical -> raw_column_name} from DetectionResult.
    settings:   User-controlled plot settings from the sidebar.
    """
    log2fc_col = canon_map.get("log2fc")
    padj_col   = canon_map.get("adjusted_p") or canon_map.get("p_value")
    gene_col   = get_label_column(canon_map, df.columns.tolist())

    if not log2fc_col or not padj_col:
        raise ValueError(
            "Volcano plot requires log2 fold-change and p-value columns. "
            "Check that these were detected correctly."
        )

    padj_thresh = float(settings.get("padj_threshold", _DEFAULT_PADJ_THRESHOLD))
    fc_thresh   = float(settings.get("fc_threshold",   _DEFAULT_FC_THRESHOLD))

    plot_df = _prepare(df, log2fc_col, padj_col, gene_col, padj_thresh, fc_thresh)
    fig     = _build_figure(plot_df, log2fc_col, padj_col, gene_col,
                            padj_thresh, fc_thresh, settings)
    return fig


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

_NS_DOWNSAMPLE_LIMIT = 3000   # max not-significant points to render

def _prepare(
    df: pd.DataFrame,
    log2fc_col: str,
    padj_col: str,
    gene_col: str | None,
    padj_thresh: float,
    fc_thresh: float,
) -> pd.DataFrame:
    out = df.copy()
    out["_log2fc"]  = pd.to_numeric(out[log2fc_col], errors="coerce")
    out["_padj"]    = pd.to_numeric(out[padj_col],   errors="coerce")
    out             = out.dropna(subset=["_log2fc", "_padj"])
    # Replace 0 padj with the smallest non-zero value to avoid log10(0) = inf
    min_nonzero     = out["_padj"][out["_padj"] > 0].min()
    out["_padj"]    = out["_padj"].replace(0, min_nonzero)
    out["_neg_log10_padj"] = -np.log10(out["_padj"])
    out["_group"]   = _assign_group(out["_log2fc"], out["_padj"], padj_thresh, fc_thresh)
    out["_label"]   = out[gene_col].astype(str) if gene_col else out.index.astype(str)

    # Downsample not-significant points for browser performance
    # Significant points are always shown in full — only grey NS points are sampled
    sig_mask = out["_group"] != "Not significant"
    sig_df   = out[sig_mask]
    ns_df    = out[~sig_mask]

    if len(ns_df) > _NS_DOWNSAMPLE_LIMIT:
        ns_df = ns_df.sample(_NS_DOWNSAMPLE_LIMIT, random_state=42)

    out = pd.concat([sig_df, ns_df]).reset_index(drop=True)
    return out


def _assign_group(
    log2fc: pd.Series,
    padj: pd.Series,
    padj_thresh: float,
    fc_thresh: float,
) -> pd.Series:
    sig = padj < padj_thresh
    up   = sig & (log2fc >  fc_thresh)
    down = sig & (log2fc < -fc_thresh)
    group = pd.Series("Not significant", index=log2fc.index)
    group[up]   = "Up-regulated"
    group[down] = "Down-regulated"
    return group


# ---------------------------------------------------------------------------
# Figure construction
# ---------------------------------------------------------------------------

def _build_figure(
    plot_df: pd.DataFrame,
    log2fc_col: str,
    padj_col: str,
    gene_col: str | None,
    padj_thresh: float,
    fc_thresh: float,
    settings: dict[str, Any],
) -> go.Figure:

    color_map = {
        "Up-regulated":   settings.get("color_up",   _COLOR_UP),
        "Down-regulated": settings.get("color_down", _COLOR_DOWN),
        "Not significant": settings.get("color_ns",  _COLOR_NS),
    }
    order = ["Not significant", "Down-regulated", "Up-regulated"]

    fig = go.Figure()

    for group in order:
        mask = plot_df["_group"] == group
        sub  = plot_df[mask]
        if sub.empty:
            continue

        n = len(sub)
        fig.add_trace(go.Scatter(
            x    = sub["_log2fc"],
            y    = sub["_neg_log10_padj"],
            mode = "markers",
            name = f"{group} (n={n})",
            marker = dict(
                color   = color_map[group],
                size    = 5 if group == "Not significant" else 7,
                opacity = 0.6 if group == "Not significant" else 0.85,
                line    = dict(width=0.3, color="white"),
            ),
            customdata = np.column_stack([
                sub["_label"],
                sub["_log2fc"].round(3),
                sub["_padj"].apply(lambda v: f"{v:.2e}"),
            ]),
            hovertemplate = (
                "<b>%{customdata[0]}</b><br>"
                "log₂FC: %{customdata[1]}<br>"
                "adj p: %{customdata[2]}<br>"
                "<extra></extra>"
            ),
        ))

    # Significance threshold lines
    sig_y = -np.log10(padj_thresh)
    x_min = plot_df["_log2fc"].min() * 1.05
    x_max = plot_df["_log2fc"].max() * 1.05

    fig.add_hline(
        y=sig_y, line_dash="dash", line_color="black", line_width=1,
        annotation_text=f"padj = {padj_thresh}",
        annotation_position="top right",
        annotation_font_size=11,
    )
    for sign in (-1, 1):
        fig.add_vline(
            x=sign * fc_thresh, line_dash="dash", line_color="black", line_width=1,
        )

    # Gene highlight overlay
    highlight_genes: list[str] = settings.get("highlight_genes", [])
    if highlight_genes:
        hl = plot_df[plot_df["_label"].isin(highlight_genes)]
        if not hl.empty:
            fig.add_trace(go.Scatter(
                x    = hl["_log2fc"],
                y    = hl["_neg_log10_padj"],
                mode = "markers+text",
                name = "Highlighted",
                text = hl["_label"],
                textposition = "top center",
                textfont     = dict(size=11, color="black"),
                marker = dict(
                    color="gold", size=12, symbol="star",
                    line=dict(width=1.5, color="black"),
                ),
                hovertemplate = (
                    "<b>%{text}</b><br>"
                    "log₂FC: %{x:.3f}<br>"
                    "−log₁₀p: %{y:.3f}<br>"
                    "<extra></extra>"
                ),
            ))

    # Auto label top N most significant genes
    top_n_labels = int(settings.get("top_n_labels", 0))
    add_top_gene_labels(
        fig, plot_df,
        x_col="_log2fc", y_col="_neg_log10_padj",
        label_col="_label", top_n=top_n_labels,
        lfc_col="_log2fc",
    )

    # Counts annotation
    n_up   = (plot_df["_group"] == "Up-regulated").sum()
    n_down = (plot_df["_group"] == "Down-regulated").sum()
    fig.add_annotation(
        text=f"{n_up} up  |  {n_down} down",
        xref="paper", yref="paper", x=0.5, y=1.06,
        showarrow=False, font=dict(size=12),
    )

    apply_publication_layout(
        fig, settings,
        title   = settings.get("title") or "Volcano Plot",
        x_label = settings.get("x_label") or f"log₂ Fold Change ({log2fc_col})",
        y_label = settings.get("y_label") or f"−log₁₀ adjusted p-value ({padj_col})",
    )
    return fig
