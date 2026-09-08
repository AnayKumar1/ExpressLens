"""
figures/boxplot.py
------------------
Expression boxplot with two modes:

  1. Per-sample mode (default, no gene selected):
     One box per sample showing the distribution across all genes.
     Useful for QC — checking library sizes are comparable.

  2. Per-gene mode (gene selected in sidebar):
     One box per condition showing expression of a single gene across
     its replicate samples, with individual points and significance stars.
     This is the mode researchers typically want for figures.
"""

from __future__ import annotations
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from figures._base import apply_publication_layout, get_label_column
from figures._gene_selector import _is_de_stat_col

FIGURE_ID    = "boxplot"
FIGURE_LABEL = "Expression Boxplot"

_DEFAULT_LOG_TRANSFORM = True
_DEFAULT_SHOW_POINTS   = "all"
_JITTER_THRESHOLD      = 20
_COLOR_REF             = "#4393c3"
_COLOR_TEST            = "#d6604d"


def render(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    settings: dict[str, Any],
) -> go.Figure:

    selected_gene = settings.get("selected_gene", "")
    log_transform = bool(settings.get("log_transform", _DEFAULT_LOG_TRANSFORM))
    show_points   = str(settings.get("show_points", _DEFAULT_SHOW_POINTS))
    palette       = settings.get("color_palette", [
        "#2166ac","#d6604d","#4dac26","#ff7f00",
        "#1b9e77","#e7298a","#984ea3","#ff7f00",
        "#a65628","#f781bf","#999999","#e41a1c",
    ])

    annotation_raw = set(canon_map.values())
    sample_cols = [
        c for c in df.select_dtypes(include="number").columns
        if c not in annotation_raw and not _is_de_stat_col(c)
    ]
    if not sample_cols:
        raise ValueError("No sample expression columns detected.")

    # ── Gene mode ────────────────────────────────────────────────────────
    if selected_gene:
        return _render_gene_mode(
            df, canon_map, sample_cols, selected_gene,
            log_transform, show_points, settings,
        )

    # ── Per-sample QC mode ────────────────────────────────────────────────
    return _render_sample_mode(df, sample_cols, log_transform, show_points, palette, settings)


# ---------------------------------------------------------------------------
# Gene mode — one box per condition for a single gene
# ---------------------------------------------------------------------------

def _render_gene_mode(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    sample_cols: list[str],
    selected_gene: str,
    log_transform: bool,
    show_points: str,
    settings: dict[str, Any],
) -> go.Figure:
    label_col = get_label_column(canon_map, df.columns.tolist())
    condition_map: dict[str, str] = settings.get("condition_map", {})
    ref_cond  = settings.get("ref_condition",  "Control")
    test_cond = settings.get("test_condition", "Treatment")
    palette   = settings.get("color_palette",  [_COLOR_REF, _COLOR_TEST])

    # Find gene row
    if label_col and label_col in df.columns:
        mask = df[label_col].astype(str).str.lower() == selected_gene.lower()
        if not mask.any():
            mask = df[label_col].astype(str).str.lower().str.contains(
                selected_gene.lower(), regex=False
            )
    else:
        mask = pd.Series([False] * len(df))

    if not mask.any():
        raise ValueError(f"Gene '{selected_gene}' not found.")

    row = df[mask].iloc[0]

    # Get values per condition
    if condition_map:
        ref_vals  = [float(pd.to_numeric(row.get(c), errors="coerce"))
                     for c in sample_cols if condition_map.get(c) == ref_cond
                     and not np.isnan(pd.to_numeric(row.get(c), errors="coerce"))]
        test_vals = [float(pd.to_numeric(row.get(c), errors="coerce"))
                     for c in sample_cols if condition_map.get(c) == test_cond
                     and not np.isnan(pd.to_numeric(row.get(c), errors="coerce"))]
        groups = [(ref_vals, ref_cond), (test_vals, test_cond)]
    else:
        # No condition map — show all samples individually
        all_vals = [float(pd.to_numeric(row.get(c), errors="coerce"))
                    for c in sample_cols
                    if not np.isnan(float(pd.to_numeric(row.get(c), errors="coerce") or 0))]
        groups = [(all_vals, "All samples")]

    if log_transform:
        groups = [([np.log2(v + 1) for v in vals], lbl) for vals, lbl in groups]

    fig = go.Figure()
    boxpoints_map = {"all": "all", "outliers": "outliers", "none": False}
    boxpoints = boxpoints_map.get(show_points, "all")

    for i, (vals, label) in enumerate(groups):
        color = palette[i % len(palette)] if palette else "#2166ac"
        fig.add_trace(go.Box(
            y         = vals,
            name      = label,
            boxpoints = boxpoints,
            jitter    = 0.4,
            pointpos  = 0,
            marker    = dict(color=color, size=8, opacity=0.8,
                             line=dict(width=1, color="white")),
            line      = dict(color=color, width=2),
            fillcolor = color,
            opacity   = 0.5,
            width     = 0.4,
            hovertemplate=f"<b>{label}</b><br>Expression: %{{y:.2f}}<extra></extra>",
        ))

    # Significance stars if two conditions
    if len(groups) == 2 and condition_map:
        v1, v2 = groups[0][0], groups[1][0]
        if len(v1) >= 2 and len(v2) >= 2:
            _, p = stats.mannwhitneyu(v1, v2, alternative="two-sided")
            stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
            y_max   = max(max(v1), max(v2))
            y_range = max(max(v1), max(v2)) - min(min(v1), min(v2))
            bar_y   = y_max + y_range * 0.12
            for x0, x1 in [(0, 0), (1, 1)]:
                fig.add_shape(type="line", x0=x0, y0=y_max + y_range*0.03,
                              x1=x1, y1=bar_y,
                              line=dict(color="black", width=1.5), xref="x", yref="y")
            fig.add_shape(type="line", x0=0, y0=bar_y, x1=1, y1=bar_y,
                          line=dict(color="black", width=1.5), xref="x", yref="y")
            fig.add_annotation(x=0.5, y=bar_y + y_range*0.05,
                               text=f"<b>{stars}</b>  p={p:.3f}",
                               showarrow=False, font=dict(size=14),
                               xref="x", yref="y")

    gene_label = str(row[label_col]) if label_col and label_col in row.index else selected_gene
    y_label = "log₂(expression + 1)" if log_transform else "Expression (counts)"

    apply_publication_layout(fig, settings,
        title   = settings.get("title") or gene_label,
        x_label = settings.get("x_label") or "",
        y_label = settings.get("y_label") or y_label,
    )
    fig.update_layout(showlegend=False, width=settings.get("width", 420))
    return fig


# ---------------------------------------------------------------------------
# Per-sample QC mode
# ---------------------------------------------------------------------------

# Strong readable palette — no whites or light grays
_QC_PALETTE = [
    "#2166ac", "#d6604d", "#4dac26", "#984ea3",
    "#ff7f00", "#e7298a", "#a6761d", "#1b9e77",
    "#d95f02", "#7570b3", "#e6ab02", "#66a61e",
]


def _shorten_name(name: str) -> str:
    replacements = [("_round", "_r"), ("round", "r"), ("_rep", "_"), ("replicate", "rep")]
    short = name
    for old, new in replacements:
        short = short.replace(old, new)
    return short[:13] + "…" if len(short) > 15 else short


def _render_sample_mode(
    df: pd.DataFrame,
    sample_cols: list[str],
    log_transform: bool,
    show_points: str,
    palette: list[str],
    settings: dict[str, Any],
) -> go.Figure:
    n = len(sample_cols)
    # For large datasets default to outliers only
    if n > _JITTER_THRESHOLD and show_points == "all":
        show_points = "outliers"

    boxpoints_map = {"all": "all", "outliers": "outliers", "none": False}
    boxpoints = boxpoints_map.get(show_points, "outliers")

    # Use strong palette if default contains light colors
    effective_palette = palette if palette else _QC_PALETTE

    fig = go.Figure()
    for i, col in enumerate(sample_cols):
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        # Exclude zeros — unexpressed genes distort distribution
        vals = vals[vals > 0]
        if log_transform:
            vals = np.log2(vals + 1)
        if len(vals) > 3000:
            vals = vals.sample(3000, random_state=42)
        color = effective_palette[i % len(effective_palette)]
        fig.add_trace(go.Box(
            y        = vals,
            name     = _shorten_name(col),
            boxpoints= boxpoints,
            jitter   = 0.3 if show_points == "all" else 0,
            pointpos = 0,
            marker   = dict(color=color, size=3, opacity=0.5),
            line     = dict(color=color, width=1.5),
            opacity  = 0.85,
            hovertemplate=f"<b>{col}</b><br>Value: %{{y:.2f}}<extra></extra>",
        ))

    y_label = "log₂(count + 1)" if log_transform else "Raw counts"
    note    = "Zeros excluded · log₂(count+1)" if log_transform else ""

    apply_publication_layout(fig, settings,
        title   = settings.get("title") or "Global Expression Distribution (QC)",
        x_label = settings.get("x_label") or "",
        y_label = settings.get("y_label") or y_label,
    )
    fig.update_layout(showlegend=False, xaxis=dict(tickangle=-45 if n > 4 else 0))
    if note:
        fig.add_annotation(
            text=note, xref="paper", yref="paper",
            x=0.5, y=1.05, showarrow=False,
            font=dict(size=10, color="grey"),
        )
    return fig
