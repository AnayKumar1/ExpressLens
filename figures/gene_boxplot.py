"""
figures/gene_boxplot.py
-----------------------
Single-gene expression boxplot comparing conditions.

Shows expression of one selected gene across all samples, grouped by
condition, with:
  - Individual data points (jittered)
  - Box + whiskers
  - Significance stars (*, **, ***, ns) from Wilcoxon or t-test
  - Publication-ready styling matching typical RNA-seq figures

This reproduces the style of panels G, H, I in typical RNA-seq papers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from figures._base import apply_publication_layout, get_label_column
from figures._gene_selector import _is_de_stat_col

# ---------------------------------------------------------------------------
# Plugin identity
# ---------------------------------------------------------------------------

FIGURE_ID    = "gene_boxplot"
FIGURE_LABEL = "Single Gene Plot"

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

_DEFAULT_TEST       = "wilcoxon"   # "wilcoxon" or "ttest"
_DEFAULT_SHOW_POINTS = True
_COLOR_REF          = "#4393c3"    # blue  — control
_COLOR_TEST         = "#d6604d"    # red   — treatment


# ---------------------------------------------------------------------------
# Public render function
# ---------------------------------------------------------------------------

def render(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    settings: dict[str, Any],
) -> go.Figure:
    gene_col     = get_label_column(canon_map, df.columns.tolist())
    selected_gene = settings.get("selected_gene")
    stat_test    = settings.get("stat_test",     _DEFAULT_TEST)
    show_points  = bool(settings.get("show_points", _DEFAULT_SHOW_POINTS))
    ref_cond     = settings.get("ref_condition",  "Control")
    test_cond    = settings.get("test_condition", "Treatment")
    palette      = settings.get("color_palette",  [_COLOR_REF, _COLOR_TEST])

    if not gene_col or gene_col not in df.columns:
        raise ValueError(
            "Single gene plot requires a gene name/ID column. "
            "Make sure gene names were detected."
        )

    if not selected_gene:
        raise ValueError(
            "No gene selected. Choose a gene from the sidebar."
        )

    # Find the gene row
    gene_row = _find_gene(df, gene_col, selected_gene)
    if gene_row is None:
        raise ValueError(
            f"Gene '{selected_gene}' not found. Check spelling or try the Ensembl ID."
        )

    # Get sample columns and condition assignments
    annotation_raw  = set(canon_map.values())
    sample_cols     = [
        c for c in df.select_dtypes(include="number").columns
        if c not in annotation_raw and not _is_de_stat_col(c)
    ]
    condition_map: dict[str, str] = settings.get("condition_map", {})

    if not condition_map:
        raise ValueError(
            "No condition assignments found. "
            "Run DESeq2 analysis first, or assign conditions in the sidebar."
        )

    # Build per-condition value lists
    ref_vals  = _get_values(gene_row, sample_cols, condition_map, ref_cond)
    test_vals = _get_values(gene_row, sample_cols, condition_map, test_cond)

    if not ref_vals or not test_vals:
        raise ValueError(
            f"Could not find expression values for conditions "
            f"'{ref_cond}' and '{test_cond}'. Check condition assignments."
        )

    # Significance test
    p_value  = _significance_test(ref_vals, test_vals, stat_test)
    stars    = _pvalue_to_stars(p_value)

    return _build_figure(
        gene_name  = selected_gene,
        ref_vals   = ref_vals,
        test_vals  = test_vals,
        ref_label  = ref_cond,
        test_label = test_cond,
        stars      = stars,
        p_value    = p_value,
        show_points= show_points,
        palette    = palette,
        settings   = settings,
    )


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _find_gene(
    df: pd.DataFrame,
    gene_col: str,
    name: str,
) -> pd.Series | None:
    """Return the first row matching gene name (case-insensitive)."""
    mask = df[gene_col].astype(str).str.lower() == name.lower()
    if mask.any():
        return df[mask].iloc[0]
    # Partial match fallback
    mask2 = df[gene_col].astype(str).str.lower().str.contains(name.lower(), regex=False)
    if mask2.any():
        return df[mask2].iloc[0]
    return None


def _get_values(
    row: pd.Series,
    sample_cols: list[str],
    condition_map: dict[str, str],
    condition: str,
) -> list[float]:
    """Return expression values for samples belonging to *condition*."""
    vals = []
    for col in sample_cols:
        if condition_map.get(col) == condition:
            v = pd.to_numeric(row.get(col), errors="coerce")
            if not np.isnan(v):
                vals.append(float(v))
    return vals


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def _significance_test(
    ref_vals: list[float],
    test_vals: list[float],
    method: str,
) -> float:
    """Return p-value from Wilcoxon rank-sum or Welch t-test."""
    if len(ref_vals) < 2 or len(test_vals) < 2:
        return float("nan")
    try:
        if method == "wilcoxon":
            _, p = stats.mannwhitneyu(ref_vals, test_vals, alternative="two-sided")
        else:
            _, p = stats.ttest_ind(ref_vals, test_vals, equal_var=False)
        return float(p)
    except Exception:
        return float("nan")


def _pvalue_to_stars(p: float) -> str:
    if np.isnan(p):  return "n.s."
    if p < 0.001:    return "***"
    if p < 0.01:     return "**"
    if p < 0.05:     return "*"
    return "n.s."


# ---------------------------------------------------------------------------
# Figure construction
# ---------------------------------------------------------------------------

def _build_figure(
    gene_name:  str,
    ref_vals:   list[float],
    test_vals:  list[float],
    ref_label:  str,
    test_label: str,
    stars:      str,
    p_value:    float,
    show_points: bool,
    palette:    list[str],
    settings:   dict[str, Any],
) -> go.Figure:

    color_ref  = palette[0] if len(palette) > 0 else _COLOR_REF
    color_test = palette[1] if len(palette) > 1 else _COLOR_TEST

    fig = go.Figure()

    for vals, label, color, x_pos in [
        (ref_vals,  ref_label,  color_ref,  0),
        (test_vals, test_label, color_test, 1),
    ]:
        # Box
        fig.add_trace(go.Box(
            y         = vals,
            name      = label,
            boxpoints = "all" if show_points else "outliers",
            jitter    = 0.3,
            pointpos  = 0,
            marker    = dict(
                color  = color,
                size   = 8,
                opacity= 0.7,
                line   = dict(width=1, color="white"),
            ),
            line      = dict(color=color, width=2),
            fillcolor = color,
            opacity   = 0.5,
            width     = 0.4,
            hovertemplate = f"<b>{label}</b><br>Value: %{{y:.1f}}<extra></extra>",
        ))

    # Significance bar
    y_max   = max(max(ref_vals), max(test_vals))
    y_range = max(max(ref_vals), max(test_vals)) - min(min(ref_vals), min(test_vals))
    bar_y   = y_max + y_range * 0.12
    text_y  = bar_y + y_range * 0.05

    fig.add_shape(type="line",
        x0=0, x1=1, y0=bar_y, y1=bar_y,
        line=dict(color="black", width=1.5),
        xref="x", yref="y",
    )
    fig.add_shape(type="line",
        x0=0, x1=0, y0=y_max + y_range * 0.03, y1=bar_y,
        line=dict(color="black", width=1.5), xref="x", yref="y",
    )
    fig.add_shape(type="line",
        x0=1, x1=1, y0=y_max + y_range * 0.03, y1=bar_y,
        line=dict(color="black", width=1.5), xref="x", yref="y",
    )

    p_text = f"p = {p_value:.3f}" if not np.isnan(p_value) else ""
    fig.add_annotation(
        x=0.5, y=text_y,
        text=f"<b>{stars}</b>",
        showarrow=False,
        font=dict(size=18, color="black"),
        xref="x", yref="y",
    )
    if p_text:
        fig.add_annotation(
            x=0.5, y=text_y + y_range * 0.07,
            text=p_text,
            showarrow=False,
            font=dict(size=11, color="grey"),
            xref="x", yref="y",
        )

    apply_publication_layout(
        fig, settings,
        title   = settings.get("title") or gene_name,
        x_label = settings.get("x_label") or "",
        y_label = settings.get("y_label") or "Expression",
    )
    fig.update_layout(
        showlegend = False,
        width      = settings.get("width",  420),
        height     = settings.get("height", 520),
        xaxis      = dict(
            tickvals = [0, 1],
            ticktext = [ref_label, test_label],
            tickfont = dict(size=14),
        ),
        yaxis = dict(range=[
            min(min(ref_vals), min(test_vals)) - y_range * 0.1,
            text_y + y_range * 0.15,
        ]),
    )
    return fig
