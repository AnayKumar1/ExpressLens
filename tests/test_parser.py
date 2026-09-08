"""Unit tests for parser.py."""

from __future__ import annotations

import io

import pandas as pd
import pytest

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from parser import ParseResult, parse_uploaded_file


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_bytes(text: str) -> io.BytesIO:
    return io.BytesIO(text.encode("utf-8"))


CSV_TEXT = "gene,log2FoldChange,pvalue,padj\nTP53,1.5,0.001,0.01\nBRCA1,-2.3,0.0001,0.002\n"
TSV_TEXT = "gene\tlog2FoldChange\tpvalue\tpadj\nTP53\t1.5\t0.001\t0.01\nBRCA1\t-2.3\t0.0001\t0.002\n"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestParseCSV:
    def test_returns_parse_result(self):
        result = parse_uploaded_file(_to_bytes(CSV_TEXT), "results.csv")
        assert isinstance(result, ParseResult)

    def test_correct_shape(self):
        result = parse_uploaded_file(_to_bytes(CSV_TEXT), "results.csv")
        assert result.df.shape == (2, 4)

    def test_format_label(self):
        result = parse_uploaded_file(_to_bytes(CSV_TEXT), "results.csv")
        assert result.format_label == "CSV"

    def test_delimiter(self):
        result = parse_uploaded_file(_to_bytes(CSV_TEXT), "results.csv")
        assert result.delimiter == ","


class TestParseTSV:
    def test_correct_shape(self):
        result = parse_uploaded_file(_to_bytes(TSV_TEXT), "results.tsv")
        assert result.df.shape == (2, 4)

    def test_format_label(self):
        result = parse_uploaded_file(_to_bytes(TSV_TEXT), "results.tsv")
        assert result.format_label == "TSV"

    def test_delimiter(self):
        result = parse_uploaded_file(_to_bytes(TSV_TEXT), "results.tsv")
        assert result.delimiter == "\t"


class TestParseEdgeCases:
    def test_empty_file_raises(self):
        with pytest.raises(ValueError, match="empty"):
            parse_uploaded_file(_to_bytes(""), "empty.csv")

    def test_single_column_raises(self):
        with pytest.raises(ValueError):
            parse_uploaded_file(_to_bytes("gene\nTP53\nBRCA1\n"), "single.csv")

    def test_txt_sniff_tsv(self):
        result = parse_uploaded_file(_to_bytes(TSV_TEXT), "data.txt")
        assert result.delimiter == "\t"
