"""
Unit tests for Phase 2 figure plugins.

Each test creates a minimal synthetic DataFrame, calls render(), and asserts
the returned object is a valid Plotly Figure with the expected traces and layout.

These tests run without Streamlit — pure logic only.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

try:
    import plotly.graph_objects as go
    PLOTLY_OK = True
except ImportError:
    PLOTLY_OK = False

pytestmark = pytest.mark.skipif(not PLOTLY_OK, reason="plotly not installed")


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def deseq2_df() -> pd.DataFrame:
    """Minimal DESeq2-style DataFrame with sample expression columns."""
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame({
        "Gene":           [f"Gene_{i}" for i in range(n)],
        "log2FoldChange": rng.normal(0, 2, n),
        "pvalue":         rng.uniform(0, 1, n),
        "padj":           rng.uniform(0, 1, n),
        "baseMean":       rng.exponential(100, n),
        "Sample_A":       rng.lognormal(5, 1, n),
        "Sample_B":       rng.lognormal(5, 1, n),
        "Sample_C":       rng.lognormal(5, 1, n),
        "Sample_D":       rng.lognormal(5, 1, n),
    })


@pytest.fixture
def canon_map_deseq2() -> dict[str, str]:
    return {
        "gene_id":    "Gene",
        "log2fc":     "log2FoldChange",
        "p_value":    "pvalue",
        "adjusted_p": "padj",
        "base_mean":  "baseMean",
    }


@pytest.fixture
def expression_df() -> pd.DataFrame:
    """Expression matrix (no DE stats)."""
    rng = np.random.default_rng(0)
    n = 100
    return pd.DataFrame({
        "gene_symbol": [f"Gene_{i}" for i in range(n)],
        "S1": rng.lognormal(4, 1, n),
        "S2": rng.lognormal(4, 1, n),
        "S3": rng.lognormal(4, 1, n),
        "S4": rng.lognormal(4, 1, n),
    })


@pytest.fixture
def canon_map_expr() -> dict[str, str]:
    return {"gene_id": "gene_symbol"}


@pytest.fixture
def default_settings() -> dict:
    return {}


# ---------------------------------------------------------------------------
# Volcano plot
# ---------------------------------------------------------------------------

class TestVolcano:
    def test_returns_figure(self, deseq2_df, canon_map_deseq2, default_settings):
        from figures.volcano import render
        fig = render(deseq2_df, canon_map_deseq2, default_settings)
        assert isinstance(fig, go.Figure)

    def test_has_three_groups(self, deseq2_df, canon_map_deseq2, default_settings):
        from figures.volcano import render
        fig = render(deseq2_df, canon_map_deseq2, default_settings)
        trace_names = [t.name for t in fig.data]
        assert any("Up" in n for n in trace_names)
        assert any("Down" in n for n in trace_names)
        assert any("Not significant" in n for n in trace_names)

    def test_custom_thresholds(self, deseq2_df, canon_map_deseq2):
        from figures.volcano import render
        settings = {"padj_threshold": 0.01, "fc_threshold": 2.0}
        fig = render(deseq2_df, canon_map_deseq2, settings)
        assert isinstance(fig, go.Figure)

    def test_missing_required_columns_raises(self, deseq2_df, default_settings):
        from figures.volcano import render
        with pytest.raises(ValueError, match="requires"):
            render(deseq2_df, {}, default_settings)

    def test_x_axis_contains_log2fc(self, deseq2_df, canon_map_deseq2, default_settings):
        from figures.volcano import render
        fig = render(deseq2_df, canon_map_deseq2, default_settings)
        assert "log" in fig.layout.xaxis.title.text.lower()


# ---------------------------------------------------------------------------
# MA plot
# ---------------------------------------------------------------------------

class TestMAPlot:
    def test_returns_figure(self, deseq2_df, canon_map_deseq2, default_settings):
        from figures.ma_plot import render
        fig = render(deseq2_df, canon_map_deseq2, default_settings)
        assert isinstance(fig, go.Figure)

    def test_has_two_groups(self, deseq2_df, canon_map_deseq2, default_settings):
        from figures.ma_plot import render
        fig = render(deseq2_df, canon_map_deseq2, default_settings)
        assert len(fig.data) == 2  # significant + not significant

    def test_missing_base_mean_raises(self, deseq2_df, default_settings):
        from figures.ma_plot import render
        canon_no_mean = {"log2fc": "log2FoldChange", "adjusted_p": "padj"}
        with pytest.raises(ValueError, match="mean expression"):
            render(deseq2_df, canon_no_mean, default_settings)

    def test_horizontal_reference_line(self, deseq2_df, canon_map_deseq2, default_settings):
        from figures.ma_plot import render
        fig = render(deseq2_df, canon_map_deseq2, default_settings)
        # hline adds a shape to layout
        assert len(fig.layout.shapes) >= 1


# ---------------------------------------------------------------------------
# Heatmap
# ---------------------------------------------------------------------------

class TestHeatmap:
    def test_returns_figure(self, deseq2_df, canon_map_deseq2, default_settings):
        from figures.heatmap import render
        # Force low padj so genes survive the threshold filter
        df = deseq2_df.copy()
        df["padj"] = 0.001
        fig = render(df, canon_map_deseq2, {"top_n": 20})
        assert isinstance(fig, go.Figure)

    def test_heatmap_trace_type(self, deseq2_df, canon_map_deseq2):
        from figures.heatmap import render
        df = deseq2_df.copy(); df["padj"] = 0.001
        fig = render(df, canon_map_deseq2, {"top_n": 10})
        assert any(isinstance(t, go.Heatmap) for t in fig.data)

    def test_no_sample_columns_raises(self, default_settings):
        from figures.heatmap import render
        df = pd.DataFrame({
            "Gene": ["A", "B"],
            "log2FoldChange": [1.0, -1.0],
            "padj": [0.01, 0.02],
        })
        canon = {"gene_id": "Gene", "log2fc": "log2FoldChange", "adjusted_p": "padj"}
        with pytest.raises(ValueError, match="sample"):
            render(df, canon, default_settings)

    def test_no_significant_genes_raises(self, deseq2_df, canon_map_deseq2):
        from figures.heatmap import render
        # All padj > 0.05
        df = deseq2_df.copy(); df["padj"] = 0.9
        with pytest.raises(ValueError, match="No genes"):
            render(df, canon_map_deseq2, {"padj_threshold": 0.05})


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------

class TestPCA:
    def test_returns_figure(self, deseq2_df, canon_map_deseq2, default_settings):
        from figures.pca import render
        fig = render(deseq2_df, canon_map_deseq2, default_settings)
        assert isinstance(fig, go.Figure)

    def test_variance_in_axis_label(self, deseq2_df, canon_map_deseq2, default_settings):
        from figures.pca import render
        fig = render(deseq2_df, canon_map_deseq2, default_settings)
        assert "%" in fig.layout.xaxis.title.text

    def test_expression_matrix_mode(self, expression_df, canon_map_expr, default_settings):
        from figures.pca import render
        fig = render(expression_df, canon_map_expr, default_settings)
        assert isinstance(fig, go.Figure)

    def test_too_few_samples_raises(self, canon_map_expr, default_settings):
        from figures.pca import render
        df = pd.DataFrame({"gene_symbol": ["A", "B"], "S1": [1.0, 2.0]})
        with pytest.raises(ValueError, match="2 samples"):
            render(df, canon_map_expr, default_settings)

    def test_scale_toggle(self, deseq2_df, canon_map_deseq2):
        from figures.pca import render
        fig_scaled   = render(deseq2_df, canon_map_deseq2, {"scale_features": True})
        fig_unscaled = render(deseq2_df, canon_map_deseq2, {"scale_features": False})
        # Both should return valid figures
        assert isinstance(fig_scaled,   go.Figure)
        assert isinstance(fig_unscaled, go.Figure)
