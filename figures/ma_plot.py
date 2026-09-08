"""
figures/ma_plot.py
------------------
MA plot: average expression (x) vs log2 fold change (y).

MA = "M vs A" where:
  M = log2 fold change  (y-axis)
  A = average (mean) expression, typically log2(baseMean)  (x-axis)

Points are coloured by significance. A horizontal reference line is drawn at y=0.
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

FIGURE_ID    = "ma_plot"
FIGURE_LABEL = "MA Plot"

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

_DEFAULT_PADJ_THRESHOLD: float = 0.05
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
    log2fc_col    = canon_map.get("log2fc")
    padj_col      = canon_map.get("adjusted_p") or canon_map.get("p_value")
    base_mean_col = canon_map.get("base_mean")
    gene_col      = get_label_column(canon_map, df.columns.tolist())

    if not log2fc_col or not padj_col:
        raise ValueError(
            "MA plot requires log2 fold-change and p-value columns."
        )
    if not base_mean_col:
        raise ValueError(
            "MA plot requires a mean expression column (e.g. baseMean). "
            "This column was not detected in your dataset."
        )

    padj_thresh = float(settings.get("padj_threshold", _DEFAULT_PADJ_THRESHOLD))

    plot_df = _prepare(df, log2fc_col, padj_col, base_mean_col, gene_col, padj_thresh)
    return _build_figure(plot_df, log2fc_col, padj_col, base_mean_col,
                         gene_col, padj_thresh, settings)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def _prepare(
    df: pd.DataFrame,
    log2fc_col: str,
    padj_col: str,
    base_mean_col: str,
    gene_col: str | None,
    padj_thresh: float,
) -> pd.DataFrame:
    out = df.copy()
    out["_log2fc"]     = pd.to_numeric(out[log2fc_col],    errors="coerce")
    out["_padj"]       = pd.to_numeric(out[padj_col],      errors="coerce")
    out["_base_mean"]  = pd.to_numeric(out[base_mean_col], errors="coerce")
    out = out.dropna(subset=["_log2fc", "_padj", "_base_mean"])

    # A-axis: log2(baseMean + 1) so zero-counts are handled
    out["_A"] = np.log2(out["_base_mean"] + 1)
    out["_significant"] = out["_padj"] < padj_thresh
    out["_label"] = out[gene_col].astype(str) if gene_col else out.index.astype(str)

    # Downsample non-significant points for browser performance
    sig_mask = pd.to_numeric(out.get("_padj", pd.Series(dtype=float)), errors="coerce") < 0.05
    sig_df   = out[sig_mask]
    ns_df    = out[~sig_mask]
    if len(ns_df) > 3000:
        ns_df = ns_df.sample(3000, random_state=42)
    out = pd.concat([sig_df, ns_df]).reset_index(drop=True)

    return out


# ---------------------------------------------------------------------------
# Figure construction
# ---------------------------------------------------------------------------

def _build_figure(
    plot_df: pd.DataFrame,
    log2fc_col: str,
    padj_col: str,
    base_mean_col: str,
    gene_col: str | None,
    padj_thresh: float,
    settings: dict[str, Any],
) -> go.Figure:

    color_sig = settings.get("color_sig", _COLOR_SIG)
    color_ns  = settings.get("color_ns",  _COLOR_NS)

    fig = go.Figure()

    for significant, label, color, size, opacity in [
        (False, "Not significant", color_ns,  4, 0.5),
        (True,  "Significant",     color_sig, 6, 0.85),
    ]:
        sub = plot_df[plot_df["_significant"] == significant]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x    = sub["_A"],
            y    = sub["_log2fc"],
            mode = "markers",
            name = f"{label} (n={len(sub)})",
            marker = dict(
                color=color, size=size, opacity=opacity,
                line=dict(width=0.3, color="white"),
            ),
            customdata = np.column_stack([
                sub["_label"],
                sub["_base_mean"].round(1),
                sub["_log2fc"].round(3),
                sub["_padj"].apply(lambda v: f"{v:.2e}"),
            ]),
            hovertemplate = (
                "<b>%{customdata[0]}</b><br>"
                f"{base_mean_col}: %{{customdata[1]}}<br>"
                "log₂FC: %{customdata[2]}<br>"
                "adj p: %{customdata[3]}<br>"
                "<extra></extra>"
            ),
        ))

    # y = 0 reference line
    fig.add_hline(y=0, line_color="black", line_width=1.2)

    n_sig = plot_df["_significant"].sum()
    fig.add_annotation(
        text=f"{n_sig} significant genes (padj < {padj_thresh})",
        xref="paper", yref="paper", x=0.5, y=1.06,
        showarrow=False, font=dict(size=12),
    )

    # Auto label top N genes
    add_top_gene_labels(
        fig, plot_df,
        x_col="_A", y_col="_log2fc",
        label_col="_label", top_n=int(settings.get("top_n_labels", 0)),
        padj_col="_padj", lfc_col="_log2fc",
    )

    apply_publication_layout(
        fig, settings,
        title   = settings.get("title") or "MA Plot",
        x_label = settings.get("x_label") or f"log₂ Mean Expression (log₂({base_mean_col}+1))",
        y_label = settings.get("y_label") or f"log₂ Fold Change ({log2fc_col})",
    )
    return fig
