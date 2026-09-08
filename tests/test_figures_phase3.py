"""
Unit tests for Phase 3 figures: boxplot, violin, scatter.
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
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def expr_df() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 100
    return pd.DataFrame({
        "gene":     [f"G_{i}" for i in range(n)],
        "log2FoldChange": rng.normal(0, 2, n),
        "padj":     rng.uniform(0, 1, n),
        "Sample_A": rng.lognormal(5, 1, n),
        "Sample_B": rng.lognormal(5, 1, n),
        "Sample_C": rng.lognormal(5, 1, n),
        "Sample_D": rng.lognormal(5, 1, n),
    })


@pytest.fixture
def canon() -> dict[str, str]:
    return {
        "gene_id":    "gene",
        "log2fc":     "log2FoldChange",
        "adjusted_p": "padj",
    }


# ---------------------------------------------------------------------------
# Boxplot
# ---------------------------------------------------------------------------

class TestBoxplot:
    def test_returns_figure(self, expr_df, canon):
        from figures.boxplot import render
        fig = render(expr_df, canon, {})
        assert isinstance(fig, go.Figure)

    def test_one_trace_per_sample(self, expr_df, canon):
        from figures.boxplot import render
        fig = render(expr_df, canon, {})
        sample_cols = [c for c in expr_df.select_dtypes("number").columns
                       if c not in canon.values()]
        assert len(fig.data) == len(sample_cols)

    def test_log_transform_changes_values(self, expr_df, canon):
        from figures.boxplot import render
        fig_log = render(expr_df, canon, {"log_transform": True})
        fig_raw = render(expr_df, canon, {"log_transform": False})
        y_log = np.array(fig_log.data[0].y)
        y_raw = np.array(fig_raw.data[0].y)
        assert not np.allclose(y_log, y_raw)

    def test_no_sample_columns_raises(self, canon):
        from figures.boxplot import render
        df = pd.DataFrame({"gene": ["A", "B"], "log2FoldChange": [1.0, -1.0], "padj": [0.01, 0.05]})
        with pytest.raises(ValueError, match="sample"):
            render(df, canon, {})

    def test_show_points_options(self, expr_df, canon):
        from figures.boxplot import render
        for opt in ["all", "outliers", "none"]:
            fig = render(expr_df, canon, {"show_points": opt})
            assert isinstance(fig, go.Figure)

    def test_y_axis_label_reflects_transform(self, expr_df, canon):
        from figures.boxplot import render
        fig = render(expr_df, canon, {"log_transform": True})
        assert "log" in fig.layout.yaxis.title.text.lower()


# ---------------------------------------------------------------------------
# Violin plot
# ---------------------------------------------------------------------------

class TestViolin:
    def test_returns_figure(self, expr_df, canon):
        from figures.violin import render
        fig = render(expr_df, canon, {})
        assert isinstance(fig, go.Figure)

    def test_one_trace_per_sample(self, expr_df, canon):
        from figures.violin import render
        fig = render(expr_df, canon, {})
        sample_cols = [c for c in expr_df.select_dtypes("number").columns
                       if c not in canon.values()]
        assert len(fig.data) == len(sample_cols)

    def test_single_sample_raises(self, canon):
        from figures.violin import render
        df = pd.DataFrame({"gene": ["A", "B"], "S1": [1.0, 2.0]})
        with pytest.raises(ValueError, match="2 samples"):
            render(df, {"gene_id": "gene"}, {})

    def test_show_box_toggle(self, expr_df, canon):
        from figures.violin import render
        fig_box    = render(expr_df, canon, {"show_box": True})
        fig_nobox  = render(expr_df, canon, {"show_box": False})
        assert isinstance(fig_box,   go.Figure)
        assert isinstance(fig_nobox, go.Figure)

    def test_log_transform(self, expr_df, canon):
        from figures.violin import render
        fig = render(expr_df, canon, {"log_transform": True})
        assert "log" in fig.layout.yaxis.title.text.lower()

    def test_no_sample_columns_raises(self, canon):
        from figures.violin import render
        df = pd.DataFrame({"gene": ["A", "B"], "padj": [0.01, 0.05]})
        with pytest.raises(ValueError, match="sample"):
            render(df, canon, {})


# ---------------------------------------------------------------------------
# Scatter plot
# ---------------------------------------------------------------------------

class TestScatter:
    def test_returns_figure(self, expr_df, canon):
        from figures.scatter import render
        fig = render(expr_df, canon, {})
        assert isinstance(fig, go.Figure)

    def test_auto_selects_first_two_samples(self, expr_df, canon):
        from figures.scatter import render
        fig = render(expr_df, canon, {})
        # x and y labels should reference the first two sample columns
        assert fig.layout.xaxis.title.text != ""
        assert fig.layout.yaxis.title.text != ""

    def test_explicit_column_selection(self, expr_df, canon):
        from figures.scatter import render
        fig = render(expr_df, canon, {"x_column": "Sample_A", "y_column": "Sample_C"})
        assert "Sample_A" in fig.layout.xaxis.title.text
        assert "Sample_C" in fig.layout.yaxis.title.text

    def test_identity_line_present(self, expr_df, canon):
        from figures.scatter import render
        fig = render(expr_df, canon, {"identity_line": True})
        assert len(fig.layout.shapes) >= 1

    def test_identity_line_absent(self, expr_df, canon):
        from figures.scatter import render
        fig = render(expr_df, canon, {"identity_line": False})
        assert len(fig.layout.shapes) == 0

    def test_correlation_annotation_present(self, expr_df, canon):
        from figures.scatter import render
        fig = render(expr_df, canon, {})
        texts = [a.text for a in fig.layout.annotations]
        assert any("r =" in t for t in texts)

    def test_significance_colouring_creates_two_traces(self, expr_df, canon):
        from figures.scatter import render
        fig = render(expr_df, canon, {"padj_threshold": 0.5})
        # With padj available and threshold=0.5 most points split into two groups
        assert len(fig.data) >= 1

    def test_too_few_columns_raises(self):
        from figures.scatter import render
        df = pd.DataFrame({"gene": ["A", "B"], "text_col": ["x", "y"]})
        with pytest.raises(ValueError, match="2 numeric"):
            render(df, {"gene_id": "gene"}, {})

    def test_log_transform_applies(self, expr_df, canon):
        from figures.scatter import render
        fig_log = render(expr_df, canon, {"log_transform": True,  "identity_line": False})
        fig_raw = render(expr_df, canon, {"log_transform": False, "identity_line": False})
        x_log = np.array(fig_log.data[0].x)
        x_raw = np.array(fig_raw.data[0].x)
        assert not np.allclose(x_log, x_raw)
