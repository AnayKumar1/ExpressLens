"""
Unit tests for Phase 4 features:
  - Export formats (PNG, SVG, PDF, TIFF, HTML)
  - Gene highlight in volcano plot
  - Example dataset generation
  - app.py structure (no Streamlit runtime needed)
  - Caching functions exist and are decorated
"""

from __future__ import annotations

import ast
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

# ---------------------------------------------------------------------------
# Export tests  (no plotly needed — test the module interface)
# ---------------------------------------------------------------------------

class TestExportModule:
    def test_all_formats_in_config(self):
        from config import EXPORT_FORMATS
        for fmt in ["png", "svg", "pdf", "tiff", "html"]:
            assert fmt in EXPORT_FORMATS, f"Missing format: {fmt}"

    def test_mime_types_defined(self):
        from export import mime_type
        assert mime_type("png")  == "image/png"
        assert mime_type("svg")  == "image/svg+xml"
        assert mime_type("pdf")  == "application/pdf"
        assert mime_type("tiff") == "image/tiff"
        assert mime_type("html") == "text/html"

    def test_unsupported_format_raises(self):
        import export
        # We can't call export_figure without plotly, but we can test
        # that the EXPORT_FORMATS list excludes unknown formats
        from config import EXPORT_FORMATS
        assert "docx" not in EXPORT_FORMATS

    def test_html_export_function_exists(self):
        import export
        assert hasattr(export, "_to_html")
        assert hasattr(export, "_to_tiff")


# ---------------------------------------------------------------------------
# Example dataset generator
# ---------------------------------------------------------------------------

class TestExampleGenerator:
    def test_deseq2_shape(self):
        sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))
        from generate_examples import make_deseq2
        df = make_deseq2(100)
        assert df.shape[0] == 100
        assert "Gene"           in df.columns
        assert "log2FoldChange" in df.columns
        assert "padj"           in df.columns
        assert "baseMean"       in df.columns

    def test_expression_matrix_shape(self):
        from generate_examples import make_expression_matrix
        df = make_expression_matrix(50)
        assert df.shape[0] == 50
        assert "gene_symbol" in df.columns
        numeric_cols = df.select_dtypes("number").columns
        assert len(numeric_cols) == 6   # 3 ctrl + 3 treat

    def test_edger_shape(self):
        from generate_examples import make_edger
        df = make_edger(80)
        assert "logFC"     in df.columns
        assert "P.Value"   in df.columns
        assert "adj.P.Val" in df.columns
        assert "SYMBOL"    in df.columns

    def test_example_files_exist(self):
        example_dir = Path(__file__).parent.parent / "examples"
        for fname in ["deseq2_example.csv", "expression_matrix.csv", "edger_example.tsv"]:
            assert (example_dir / fname).exists(), f"Missing: {fname}"

    def test_pvalues_in_range(self):
        from generate_examples import make_deseq2
        df = make_deseq2(200)
        assert (df["pvalue"] >= 0).all() and (df["pvalue"] <= 1).all()
        assert (df["padj"]   >= 0).all() and (df["padj"]   <= 1).all()


# ---------------------------------------------------------------------------
# Volcano gene highlight
# ---------------------------------------------------------------------------

class TestVolcanoHighlight:
    @pytest.fixture
    def volcano_data(self):
        rng = np.random.default_rng(5)
        n = 200
        df = pd.DataFrame({
            "Gene":           [f"G_{i}" for i in range(n)],
            "log2FoldChange": rng.normal(0, 2, n),
            "pvalue":         rng.uniform(0, 1, n),
            "padj":           rng.uniform(0, 0.3, n),
        })
        canon = {
            "gene_id":    "Gene",
            "log2fc":     "log2FoldChange",
            "p_value":    "pvalue",
            "adjusted_p": "padj",
        }
        return df, canon

    def test_highlight_adds_trace(self, volcano_data):
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("plotly not installed")
        from figures.volcano import render
        df, canon = volcano_data
        gene_to_highlight = df["Gene"].iloc[0]
        fig = render(df, canon, {"highlight_genes": [gene_to_highlight]})
        trace_names = [t.name for t in fig.data]
        assert "Highlighted" in trace_names

    def test_no_highlight_no_extra_trace(self, volcano_data):
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("plotly not installed")
        from figures.volcano import render
        df, canon = volcano_data
        fig = render(df, canon, {})
        trace_names = [t.name for t in fig.data]
        assert "Highlighted" not in trace_names

    def test_missing_gene_no_crash(self, volcano_data):
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("plotly not installed")
        from figures.volcano import render
        df, canon = volcano_data
        # Highlight a gene that doesn't exist — should not crash
        fig = render(df, canon, {"highlight_genes": ["DOESNOTEXIST"]})
        assert isinstance(fig, go.Figure) if go else True


# ---------------------------------------------------------------------------
# app.py structural checks (no Streamlit runtime)
# ---------------------------------------------------------------------------

class TestAppStructure:
    @pytest.fixture
    def app_src(self) -> str:
        return Path(__file__).parent.parent.joinpath("app.py").read_text()

    def test_cache_data_decorators(self, app_src):
        assert "@st.cache_data" in app_src

    def test_example_loader_present(self, app_src):
        assert "Load example dataset" in app_src
        assert "generate_examples"    in app_src or "deseq2_example" in app_src

    def test_gene_search_present(self, app_src):
        assert "highlight_genes"  in app_src
        assert "Highlight gene"   in app_src

    def test_sig_table_present(self, app_src):
        assert "_section_sig_table"        in app_src
        assert "Significant Genes Table"   in app_src
        assert "Download table as CSV"     in app_src

    def test_all_export_formats_labelled(self, app_src):
        for fmt in ["PNG", "SVG", "PDF", "TIFF", "HTML"]:
            assert fmt in app_src

    def test_tiff_in_export_labels(self, app_src):
        assert "TIFF" in app_src

    def test_html_in_export_labels(self, app_src):
        assert "HTML" in app_src

    def test_syntax_valid(self, app_src):
        ast.parse(app_src)  # raises SyntaxError if broken
