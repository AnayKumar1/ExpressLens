"""
analysis.py
-----------
Data validation and summary statistics.

Responsibilities
----------------
- Validate a DataFrame for common RNA-seq data quality issues.
- Produce a human-readable validation report.
- Compute basic summary statistics for the dataset preview.

This module does NOT generate figures or mutate data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from detector import DetectionResult


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Errors are blocking; warnings are not."""
        return len(self.errors) == 0

    def summary(self) -> str:
        parts = (
            [f" {e}" for e in self.errors]
            + [f" {w}" for w in self.warnings]
            + [f"ℹ️ {i}" for i in self.info]
        )
        return "\n".join(parts) if parts else " No issues detected."


@dataclass
class DatasetSummary:
    n_rows: int
    n_cols: int
    numeric_cols: list[str]
    text_cols: list[str]
    missing_fraction: float   # 0.0 – 1.0 across entire DataFrame
    duplicate_rows: int


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate(df: pd.DataFrame, detection: DetectionResult) -> ValidationReport:
    """
    Run all validation checks and return a consolidated report.

    Parameters
    ----------
    df:
        Raw DataFrame from parser.py.
    detection:
        DetectionResult from detector.py.

    Returns
    -------
    ValidationReport
    """
    report = ValidationReport()

    _check_empty(df, report)
    if not report.is_valid:
        return report  # No point continuing on an empty file

    _check_missing_values(df, report)
    _check_duplicate_rows(df, report)
    _check_duplicate_gene_column(df, detection, report)
    _check_p_value_range(df, detection, report)
    _check_numeric_columns(df, detection, report)
    _add_detection_warnings(detection, report)

    return report


def summarise(df: pd.DataFrame) -> DatasetSummary:
    """Compute lightweight summary statistics for the UI preview."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    text_cols = df.select_dtypes(include="object").columns.tolist()
    total_cells = df.size
    missing_cells = int(df.isna().sum().sum())
    dup_rows = int(df.duplicated().sum())

    return DatasetSummary(
        n_rows=len(df),
        n_cols=len(df.columns),
        numeric_cols=numeric_cols,
        text_cols=text_cols,
        missing_fraction=missing_cells / total_cells if total_cells else 0.0,
        duplicate_rows=dup_rows,
    )


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def _check_empty(df: pd.DataFrame, report: ValidationReport) -> None:
    if df.empty:
        report.errors.append("The file is empty.")
    elif len(df) < 2:
        report.warnings.append("The file has fewer than 2 rows — results may be unreliable.")


def _check_missing_values(df: pd.DataFrame, report: ValidationReport) -> None:
    missing = df.isna().sum()
    cols_with_missing = missing[missing > 0]
    if not cols_with_missing.empty:
        for col, count in cols_with_missing.items():
            pct = count / len(df) * 100
            msg = f"Column '{col}' has {count} missing values ({pct:.1f}%)."
            if pct > 20:
                report.warnings.append(msg)
            else:
                report.info.append(msg)


def _check_duplicate_rows(df: pd.DataFrame, report: ValidationReport) -> None:
    n_dup = df.duplicated().sum()
    if n_dup > 0:
        report.warnings.append(f"{n_dup} fully duplicate rows detected.")


def _check_duplicate_gene_column(
    df: pd.DataFrame,
    detection: DetectionResult,
    report: ValidationReport,
) -> None:
    canon_map = detection.canonical_map()
    gene_col = canon_map.get("gene_id")
    if gene_col and gene_col in df.columns:
        n_dup = df[gene_col].duplicated().sum()
        if n_dup > 0:
            report.warnings.append(
                f"Gene identifier column '{gene_col}' contains {n_dup} duplicate values."
            )


def _check_p_value_range(
    df: pd.DataFrame,
    detection: DetectionResult,
    report: ValidationReport,
) -> None:
    canon_map = detection.canonical_map()
    for p_col_key in ("p_value", "adjusted_p"):
        raw_col = canon_map.get(p_col_key)
        if raw_col and raw_col in df.columns:
            col = pd.to_numeric(df[raw_col], errors="coerce")
            out_of_range = ((col < 0) | (col > 1)).sum()
            if out_of_range > 0:
                report.errors.append(
                    f"Column '{raw_col}' has {out_of_range} values outside [0, 1] — "
                    "invalid p-values."
                )


def _check_numeric_columns(
    df: pd.DataFrame,
    detection: DetectionResult,
    report: ValidationReport,
) -> None:
    canon_map = detection.canonical_map()
    numeric_expected = {"log2fc", "p_value", "adjusted_p", "base_mean", "stat"}
    for canonical in numeric_expected:
        raw_col = canon_map.get(canonical)
        if raw_col and raw_col in df.columns:
            n_non_numeric = pd.to_numeric(df[raw_col], errors="coerce").isna().sum()
            real_nulls = df[raw_col].isna().sum()
            n_coerced = n_non_numeric - real_nulls
            if n_coerced > 0:
                report.warnings.append(
                    f"Column '{raw_col}' (mapped to '{canonical}') contains "
                    f"{n_coerced} non-numeric values."
                )


def _add_detection_warnings(
    detection: DetectionResult, report: ValidationReport
) -> None:
    for w in detection.warnings:
        report.warnings.append(w)
