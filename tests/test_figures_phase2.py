"""
Unit tests for Phase 2 new figures:
  - histogram (FC + p-value)
  - correlation heatmap
  - sample distance heatmap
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
    rng = np.random.default_rng(7)
    n = 150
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
def canon_deseq2() -> dict[str, str]:
    return {
        "gene_id":    "Gene",
        "log2fc":     "log2FoldChange",
        "p_value":    "pvalue",
        "adjusted_p": "padj",
        "base_mean":  "baseMean",
    }


@pytest.fixture
def expr_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 80
    return pd.DataFrame({
        "gene": [f"G_{i}" for i in range(n)],
        "S1": rng.lognormal(4, 1, n),
        "S2": rng.lognormal(4, 1, n),
        "S3": rng.lognormal(4, 1, n),
        "S4": rng.lognormal(4, 1, n),
    })


@pytest.fixture
def canon_expr() -> dict[str, str]:
    return {"gene_id": "gene"}


# ---------------------------------------------------------------------------
# Histogram
# ---------------------------------------------------------------------------

class TestHistogram:
    def test_returns_figure_both_panels(self, deseq2_df, canon_deseq2):
        from figures.histogram import render
        fig = render(deseq2_df, canon_deseq2, {"mode": "both"})
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 2

    def test_fc_only_mode(self, deseq2_df, canon_deseq2):
        from figures.histogram import render
        fig = render(deseq2_df, canon_deseq2, {"mode": "fc"})
        assert isinstance(fig, go.Figure)

    def test_pvalue_only_mode(self, deseq2_df, canon_deseq2):
        from figures.histogram import render
        fig = render(deseq2_df, canon_deseq2, {"mode": "pvalue"})
        assert isinstance(fig, go.Figure)

    def test_custom_bins(self, deseq2_df, canon_deseq2):
        from figures.histogram import render
        fig = render(deseq2_df, canon_deseq2, {"n_bins": 30})
        assert isinstance(fig, go.Figure)

    def test_no_columns_raises(self, deseq2_df):
        from figures.histogram import render
        with pytest.raises(ValueError, match="requires"):
            render(deseq2_df, {}, {})

    def test_fc_coloured_by_significance(self, deseq2_df, canon_deseq2):
        from figures.histogram import render
        fig = render(deseq2_df, canon_deseq2, {"mode": "fc"})
        # Should have two traces: significant + not significant
        assert len(fig.data) >= 2

    def test_title_in_layout(self, deseq2_df, canon_deseq2):
        from figures.histogram import render
        fig = render(deseq2_df, canon_deseq2, {"title": "My Hist"})
        assert "My Hist" in fig.layout.title.text


# ---------------------------------------------------------------------------
# Correlation heatmap
# ---------------------------------------------------------------------------

class TestCorrelation:
    def test_returns_figure(self, deseq2_df, canon_deseq2):
        from figures.correlation import render
        fig = render(deseq2_df, canon_deseq2, {})
        assert isinstance(fig, go.Figure)

    def test_heatmap_trace(self, deseq2_df, canon_deseq2):
        from figures.correlation import render
        fig = render(deseq2_df, canon_deseq2, {})
        assert isinstance(fig.data[0], go.Heatmap)

    def test_diagonal_is_one(self, deseq2_df, canon_deseq2):
        from figures.correlation import render
        fig = render(deseq2_df, canon_deseq2, {})
        z = np.array(fig.data[0].z)
        diag = np.diag(z)
        assert np.allclose(diag, 1.0, atol=1e-6)

    def test_spearman_method(self, deseq2_df, canon_deseq2):
        from figures.correlation import render
        fig = render(deseq2_df, canon_deseq2, {"corr_method": "spearman"})
        assert isinstance(fig, go.Figure)

    def test_expression_matrix_mode(self, expr_df, canon_expr):
        from figures.correlation import render
        fig = render(expr_df, canon_expr, {})
        assert isinstance(fig, go.Figure)

    def test_single_sample_raises(self, canon_expr):
        from figures.correlation import render
        df = pd.DataFrame({"gene": ["A", "B"], "S1": [1.0, 2.0]})
        with pytest.raises(ValueError, match="2 sample"):
            render(df, canon_expr, {})


# ---------------------------------------------------------------------------
# Sample distance heatmap
# ---------------------------------------------------------------------------

class TestSampleDistance:
    def test_returns_figure(self, deseq2_df, canon_deseq2):
        from figures.sample_distance import render
        fig = render(deseq2_df, canon_deseq2, {})
        assert isinstance(fig, go.Figure)

    def test_heatmap_trace(self, deseq2_df, canon_deseq2):
        from figures.sample_distance import render
        fig = render(deseq2_df, canon_deseq2, {})
        assert isinstance(fig.data[0], go.Heatmap)

    def test_diagonal_is_zero(self, deseq2_df, canon_deseq2):
        """Distance from a sample to itself should be 0."""
        from figures.sample_distance import render
        fig = render(deseq2_df, canon_deseq2, {})
        z = np.array(fig.data[0].z)
        diag = np.diag(z)
        assert np.allclose(diag, 0.0, atol=1e-6)

    def test_symmetric_matrix(self, deseq2_df, canon_deseq2):
        from figures.sample_distance import render
        fig = render(deseq2_df, canon_deseq2, {})
        z = np.array(fig.data[0].z)
        assert np.allclose(z, z.T, atol=1e-6)

    def test_log_transform_toggle(self, deseq2_df, canon_deseq2):
        from figures.sample_distance import render
        fig_log   = render(deseq2_df, canon_deseq2, {"log_transform": True})
        fig_raw   = render(deseq2_df, canon_deseq2, {"log_transform": False})
        z_log = np.array(fig_log.data[0].z)
        z_raw = np.array(fig_raw.data[0].z)
        # Log-transformed distances should differ from raw
        assert not np.allclose(z_log, z_raw)

    def test_expression_matrix_mode(self, expr_df, canon_expr):
        from figures.sample_distance import render
        fig = render(expr_df, canon_expr, {})
        assert isinstance(fig, go.Figure)
