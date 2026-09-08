"""Unit tests for analysis.py."""

from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import pandas as pd
import pytest

import analysis
import detector


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def clean_deseq2_df() -> pd.DataFrame:
    return pd.DataFrame({
        "Gene": ["TP53", "BRCA1", "MYC", "EGFR"],
        "log2FoldChange": [1.5, -2.3, 0.8, -0.5],
        "pvalue": [0.001, 0.0001, 0.05, 0.3],
        "padj": [0.01, 0.002, 0.2, 0.8],
        "baseMean": [100.0, 250.0, 80.0, 120.0],
    })


@pytest.fixture
def detection(clean_deseq2_df):
    return detector.detect(clean_deseq2_df)


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------

class TestValidation:
    def test_clean_data_is_valid(self, clean_deseq2_df, detection):
        report = analysis.validate(clean_deseq2_df, detection)
        assert report.is_valid

    def test_empty_dataframe_produces_error(self, detection):
        empty_df = pd.DataFrame()
        report = analysis.validate(empty_df, detection)
        assert not report.is_valid
        assert any("empty" in e.lower() for e in report.errors)

    def test_missing_values_produce_warning(self, clean_deseq2_df, detection):
        df = clean_deseq2_df.copy()
        df.loc[0, "pvalue"] = None
        report = analysis.validate(df, detection)
        assert len(report.warnings) > 0 or len(report.info) > 0

    def test_invalid_pvalues_produce_error(self, clean_deseq2_df, detection):
        df = clean_deseq2_df.copy()
        df.loc[0, "pvalue"] = 1.5  # Invalid — > 1
        report = analysis.validate(df, detection)
        assert not report.is_valid
        assert any("invalid p-values" in e for e in report.errors)

    def test_duplicate_genes_warn(self, clean_deseq2_df, detection):
        df = clean_deseq2_df.copy()
        df.loc[1, "Gene"] = "TP53"  # Duplicate
        report = analysis.validate(df, detection)
        assert any("duplicate" in w.lower() for w in report.warnings)

    def test_summary_returns_correct_counts(self, clean_deseq2_df):
        summary = analysis.summarise(clean_deseq2_df)
        assert summary.n_rows == 4
        assert summary.n_cols == 5
        assert summary.duplicate_rows == 0
        assert summary.missing_fraction == 0.0
