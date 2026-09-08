"""Unit tests for detector.py."""

from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import pandas as pd
import pytest

from detector import ColumnMapping, DetectionResult, detect, _normalise, _match_single_column


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def deseq2_df() -> pd.DataFrame:
    return pd.DataFrame({
        "Gene": ["TP53", "BRCA1", "MYC"],
        "log2FoldChange": [1.5, -2.3, 0.8],
        "pvalue": [0.001, 0.0001, 0.05],
        "padj": [0.01, 0.002, 0.2],
        "baseMean": [100.0, 250.0, 80.0],
    })


@pytest.fixture
def expression_matrix_df() -> pd.DataFrame:
    return pd.DataFrame({
        "gene_symbol": ["TP53", "BRCA1", "MYC"],
        "Sample_A": [10.5, 20.1, 5.0],
        "Sample_B": [11.2, 18.9, 6.3],
        "Sample_C": [9.8,  22.0, 4.7],
    })


# ---------------------------------------------------------------------------
# Column detection tests
# ---------------------------------------------------------------------------

class TestColumnDetection:
    def test_exact_alias_log2fc(self, deseq2_df):
        result = detect(deseq2_df)
        canon_map = result.canonical_map()
        assert "log2fc" in canon_map
        assert canon_map["log2fc"] == "log2FoldChange"

    def test_exact_alias_padj(self, deseq2_df):
        result = detect(deseq2_df)
        canon_map = result.canonical_map()
        assert "adjusted_p" in canon_map
        assert canon_map["adjusted_p"] == "padj"

    def test_gene_detected(self, deseq2_df):
        result = detect(deseq2_df)
        canon_map = result.canonical_map()
        assert "gene_id" in canon_map

    def test_fuzzy_match_logfc_variant(self):
        df = pd.DataFrame({
            "logFC": [1.0, -1.0],
            "P.Value": [0.01, 0.05],
            "adj.P.Val": [0.05, 0.2],
        })
        result = detect(df)
        assert "log2fc" in result.canonical_map()

    def test_unmatched_columns_present(self, deseq2_df):
        result = detect(deseq2_df)
        unmatched = [m for m in result.column_mappings if m.method == "unmatched"]
        # baseMean should match, so expect 0 unmatched in deseq2_df
        assert len(unmatched) == 0


# ---------------------------------------------------------------------------
# Dataset classification tests
# ---------------------------------------------------------------------------

class TestDatasetClassification:
    def test_deseq2_classified(self, deseq2_df):
        result = detect(deseq2_df)
        assert result.dataset_type == "DESeq2"

    def test_expression_matrix_classified(self, expression_matrix_df):
        result = detect(expression_matrix_df)
        assert result.dataset_type == "Expression Matrix"

    def test_recommended_figures_populated(self, deseq2_df):
        result = detect(deseq2_df)
        assert len(result.recommended_figures) > 0
        assert "volcano" in result.recommended_figures


# ---------------------------------------------------------------------------
# Normalise helper
# ---------------------------------------------------------------------------

class TestNormalise:
    def test_lowercases(self):
        assert _normalise("Log2FoldChange") == "log2foldchange"

    def test_removes_dots(self):
        assert _normalise("adj.P.Val") == "adjpval"

    def test_removes_spaces(self):
        assert _normalise("p value") == "pvalue"
