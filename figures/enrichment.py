"""
figures/enrichment.py
---------------------
Horizontal bar chart of GO / KEGG enrichment results.

One panel per database (GO BP, GO MF, GO CC, KEGG).
Bars represent -log10(adjusted p-value), coloured by combined score.
Gene count shown on each bar.

Matches the style of enrichment bar charts in publications
(similar to panel B in the example figure — Ingenuity Pathway Analysis style).
"""

from __future__ import annotations
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from figures._base import apply_publication_layout

FIGURE_ID    = "enrichment"
FIGURE_LABEL = "GO & KEGG Enrichment"

_COLORS = {
    "GO Biological Process": "#2166ac",
    "GO Molecular Function": "#4dac26",
    "GO Cellular Component": "#984ea3",
    "KEGG Pathways":         "#d6604d",
}
_DEFAULT_TOP_N = 15


def render(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    settings: dict[str, Any],
) -> go.Figure:
    """
    This figure is unusual — it reads from settings["enrichment_run"]
    rather than from df directly, since enrichment results come from
    the Enrichr API not from the uploaded file.
    """
    from analysis_enrichment import EnrichmentRun

    enr_run: EnrichmentRun | None = settings.get("enrichment_run")

    if enr_run is None:
        raise ValueError(
            "No enrichment results found. "
            "Run GO/KEGG analysis in the Enrichment section first."
        )

    if enr_run.error:
        raise ValueError(enr_run.error)

    top_n     = int(settings.get("top_n", _DEFAULT_TOP_N))
    succeeded = {
        db: res for db, res in enr_run.results.items()
        if res.succeeded and not res.top_df.empty
    }

    if not succeeded:
        raise ValueError(
            "No significant enrichment terms found. "
            "Try relaxing the p-value threshold or including more genes."
        )

    n_panels = len(succeeded)
    fig = make_subplots(
        rows        = n_panels,
        cols        = 1,
        subplot_titles = list(succeeded.keys()),
        vertical_spacing = 0.08 / max(n_panels, 1),
    )

    for panel_idx, (db_label, result) in enumerate(succeeded.items(), start=1):
        # Sort by adjusted p-value so most significant terms come first
        top = result.top_df.head(top_n).copy()
        if "Adjusted P-value" in top.columns:
            top = top.sort_values("Adjusted P-value", ascending=True)

        # Use Fold Enrichment as bar length (effect size)
        # padj already used as filter — now visualise magnitude of enrichment
        if "Fold Enrichment" in top.columns:
            top["_bar_val"] = pd.to_numeric(top["Fold Enrichment"], errors="coerce").fillna(0)
            x_label_text = "Fold Enrichment"
        else:
            top["_bar_val"] = -np.log10(
                pd.to_numeric(top.get("Adjusted P-value", pd.Series([1.0])),
                              errors="coerce").clip(lower=1e-300)
            )
            x_label_text = "−log₁₀(adjusted p-value)"

        top["_short_term"] = top["Term"].apply(_shorten_term)

        if "Overlap" in top.columns:
            top["_gene_count"] = top["Overlap"].apply(
                lambda x: int(str(x).split("/")[0]) if "/" in str(x) else 0
            )
        else:
            top["_gene_count"] = 0

        color = _COLORS.get(db_label, "#2166ac")

        # Sort ascending so highest bar is at top of horizontal chart
        top = top.sort_values("_bar_val", ascending=True)

        hover_text = []
        for _, row in top.iterrows():
            genes = str(row.get("Genes", "")).replace(";", ", ")[:200]
            fe    = row.get("Fold Enrichment", "N/A")
            fe_str = f"{fe:.2f}x" if isinstance(fe, float) else str(fe)
            hover_text.append(
                f"<b>{row['Term']}</b><br>"
                f"Fold Enrichment: {fe_str}<br>"
                f"Adjusted p: {row.get('Adjusted P-value', 'N/A'):.2e}<br>"
                f"Overlap: {row.get('Overlap', 'N/A')}<br>"
                f"Genes: {genes}<extra></extra>"
            )

        fig.add_trace(
            go.Bar(
                x           = top["_bar_val"],
                y           = top["_short_term"],
                orientation = "h",
                name        = db_label,
                marker      = dict(
                    color      = top["_bar_val"],
                    colorscale = [[0, "#aec7e8"], [1, color]],
                    showscale  = False,
                    line       = dict(color="white", width=0.5),
                ),
                text         = top["_gene_count"].apply(
                    lambda n: f"  {n} genes" if n > 0 else ""
                ),
                textposition = "outside",
                textfont     = dict(size=10),
                hovertemplate = hover_text,
                showlegend    = False,
            ),
            row=panel_idx, col=1,
        )

        fig.update_xaxes(
            title_text = x_label_text,
            row=panel_idx, col=1,
        )
        fig.update_yaxes(
            tickfont = dict(size=10),
            row=panel_idx, col=1,
        )

    # Dynamic height based on number of terms and panels
    n_terms   = max(len(r.top_df) for r in succeeded.values())
    dyn_height = max(400, min(30 * n_terms * n_panels + 150, 2000))

    fig.update_layout(
        title    = settings.get("title") or "GO & KEGG Pathway Enrichment",
        height   = settings.get("height", dyn_height),
        width    = settings.get("width",  900),
        template = settings.get("template", "plotly_white"),
        font     = dict(
            family = settings.get("font_family", "Arial"),
            size   = settings.get("font_size", 13),
        ),
        margin   = dict(l=250, r=100, t=80, b=60),
    )
    return fig


def _shorten_term(term: str, max_len: int = 55) -> str:
    """Shorten GO term names for readable bar labels."""
    # Remove GO ID suffix like (GO:0006955)
    if "(" in term:
        term = term[:term.rfind("(")].strip()
    if len(term) > max_len:
        term = term[:max_len - 1] + "…"
    return term
