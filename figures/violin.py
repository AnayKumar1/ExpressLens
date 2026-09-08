"""
figures/violin.py
-----------------
Expression violin plot with two modes:

  1. Per-sample QC mode (no gene selected):
     One violin per sample showing global expression distribution.

     Pipeline: raw counts -> log2(x+1) or VST-equivalent
     Settings: cut=0 (no KDE extrapolation beyond data),
               inner box (median + IQR), scale=width (comparable across samples)

  2. Per-gene mode (gene selected):
     One violin per condition for a single gene with significance stars.
"""

from __future__ import annotations
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from figures._base import apply_publication_layout, get_label_column
from figures._gene_selector import _is_de_stat_col

FIGURE_ID    = "violin"
FIGURE_LABEL = "Expression Violin Plot"

_DEFAULT_LOG_TRANSFORM = True
_DEFAULT_SHOW_BOX      = True
_COLOR_REF             = "#4393c3"
_COLOR_TEST            = "#d6604d"

# Strong readable palette — no whites or light grays
_DEFAULT_PALETTE = [
    "#2166ac", "#d6604d", "#4dac26", "#984ea3",
    "#ff7f00", "#e7298a", "#a6761d", "#1b9e77",
    "#d95f02", "#7570b3", "#e6ab02", "#66a61e",
]


def render(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    settings: dict[str, Any],
) -> go.Figure:
    selected_gene = settings.get("selected_gene", "")
    log_transform = bool(settings.get("log_transform", _DEFAULT_LOG_TRANSFORM))
    show_box      = bool(settings.get("show_box",      _DEFAULT_SHOW_BOX))
    palette       = settings.get("color_palette", _DEFAULT_PALETTE)

    annotation_raw = set(canon_map.values())
    sample_cols = [
        c for c in df.select_dtypes(include="number").columns
        if c not in annotation_raw and not _is_de_stat_col(c)
    ]
    if not sample_cols:
        raise ValueError("No sample expression columns detected.")

    if selected_gene:
        return _render_gene_mode(df, canon_map, sample_cols, selected_gene,
                                 log_transform, show_box, settings)
    if len(sample_cols) < 2:
        raise ValueError("Violin plot requires at least 2 samples.")
    return _render_sample_mode(df, sample_cols, log_transform, show_box, palette, settings)


# ---------------------------------------------------------------------------
# Per-sample QC mode
# ---------------------------------------------------------------------------

def _render_sample_mode(
    df: pd.DataFrame,
    sample_cols: list[str],
    log_transform: bool,
    show_box: bool,
    palette: list[str],
    settings: dict[str, Any],
) -> go.Figure:
    n = len(sample_cols)
    fig = go.Figure()

    for i, col in enumerate(sample_cols):
        vals = pd.to_numeric(df[col], errors="coerce").dropna()

        # Remove zeros before log transform — unexpressed genes
        # skew the distribution and aren't biologically meaningful here
        vals = vals[vals > 0]

        if log_transform:
            vals = np.log2(vals + 1)

        # Subsample for performance — stats are preserved
        if len(vals) > 3000:
            vals = vals.sample(3000, random_state=42)

        color = palette[i % len(palette)]

        fig.add_trace(go.Violin(
            y               = vals,
            name            = _shorten_name(col),
            box_visible     = show_box,
            meanline_visible= True,
            spanmode        = "soft",    # allow slight KDE smoothing beyond range
            bandwidth       = 0.4,       # wider bandwidth = fatter violin shape
            scalemode       = "width",
            line_color      = color,
            line_width      = 1.5,
            fillcolor       = color,
            opacity         = 0.85,      # more opaque so colors are visible
            points          = False,
            hovertemplate   = (
                f"<b>{col}</b><br>"
                "Median: %{{median:.2f}}<br>"
                "Q1: %{{q1:.2f}} | Q3: %{{q3:.2f}}<extra></extra>"
            ),
        ))

    y_label = "log₂(count + 1)" if log_transform else "Raw counts"
    title   = settings.get("title") or "Global Expression Distribution (QC)"
    note    = "Zeros excluded · log₂(count+1) · width-scaled" if log_transform else ""

    apply_publication_layout(fig, settings,
        title   = title,
        x_label = settings.get("x_label") or "",
        y_label = settings.get("y_label") or y_label,
    )
    fig.update_layout(
        showlegend = False,
        violinmode = "group",
        xaxis      = dict(tickangle=-45 if n > 4 else 0),
    )
    if note:
        fig.add_annotation(
            text=note, xref="paper", yref="paper",
            x=0.5, y=1.05, showarrow=False,
            font=dict(size=10, color="grey"),
        )
    return fig


# ---------------------------------------------------------------------------
# Per-gene mode
# ---------------------------------------------------------------------------

def _render_gene_mode(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    sample_cols: list[str],
    selected_gene: str,
    log_transform: bool,
    show_box: bool,
    settings: dict[str, Any],
) -> go.Figure:
    label_col     = get_label_column(canon_map, df.columns.tolist())
    condition_map = settings.get("condition_map", {})
    ref_cond      = settings.get("ref_condition",  "Control")
    test_cond     = settings.get("test_condition", "Treatment")
    palette       = settings.get("color_palette",  [_COLOR_REF, _COLOR_TEST])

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

    def get_vals(cond: str) -> list[float]:
        return [
            float(pd.to_numeric(row.get(c), errors="coerce"))
            for c in sample_cols
            if (not condition_map or condition_map.get(c) == cond)
            and not np.isnan(float(pd.to_numeric(row.get(c), errors="coerce") or np.nan))
        ]

    groups = (
        [(get_vals(ref_cond), ref_cond), (get_vals(test_cond), test_cond)]
        if condition_map else
        [(get_vals(""), "All samples")]
    )

    if log_transform:
        groups = [([np.log2(v + 1) for v in vals], lbl) for vals, lbl in groups]

    fig = go.Figure()
    for i, (vals, label) in enumerate(groups):
        color = palette[i % len(palette)] if palette else "#2166ac"
        fig.add_trace(go.Violin(
            y               = vals,
            name            = label,
            box_visible     = show_box,
            meanline_visible= True,
            spanmode        = "hard",
            points          = "all",
            jitter          = 0.3,
            pointpos        = 0,
            line_color      = color,
            fillcolor       = color,
            opacity         = 0.6,
            marker          = dict(size=8, opacity=0.8, color=color),
            hovertemplate   = f"<b>{label}</b><br>Expression: %{{y:.2f}}<extra></extra>",
        ))

    # Significance stars if two conditions
    if len(groups) == 2 and condition_map:
        v1, v2 = groups[0][0], groups[1][0]
        if len(v1) >= 2 and len(v2) >= 2:
            _, p = stats.mannwhitneyu(v1, v2, alternative="two-sided")
            stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
            y_max   = max(max(v1), max(v2))
            y_range = max(max(v1), max(v2)) - min(min(v1), min(v2)) or 1
            bar_y   = y_max + y_range * 0.15
            for x0 in [0, 1]:
                fig.add_shape(type="line", x0=x0, y0=y_max + y_range*0.04,
                              x1=x0, y1=bar_y,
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
    fig.update_layout(showlegend=False, violinmode="overlay",
                      width=settings.get("width", 420))
    return fig


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _shorten_name(name: str) -> str:
    """Shorten long sample names for x-axis readability."""
    # Replace common long patterns
    replacements = [
        ("_round", "_r"), ("round", "r"),
        ("_rep", "_"), ("replicate", "rep"),
    ]
    short = name
    for old, new in replacements:
        short = short.replace(old, new)
    # If still long, truncate with ellipsis
    if len(short) > 15:
        short = short[:13] + "…"
    return short
