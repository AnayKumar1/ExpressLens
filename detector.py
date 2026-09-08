"""
detector.py
-----------
Automatic column detection and dataset type classification.

Responsibilities
----------------
- Map raw column names to canonical names using aliases + fuzzy matching.
- Assign a confidence score to each mapping.
- Classify the DataFrame as a known RNA-seq dataset type.
- Return structured results; never mutate the input DataFrame.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

try:
    from rapidfuzz import fuzz, process as _rf_process

    def _fuzzy_best_match(query: str, choices: list[str]) -> tuple[str, float] | None:
        result = _rf_process.extractOne(query, choices, scorer=fuzz.ratio)
        if result is None:
            return None
        best, score, _ = result
        return best, float(score)

except ImportError:
    import difflib

    def _fuzzy_best_match(query: str, choices: list[str]) -> tuple[str, float] | None:  # type: ignore[misc]
        matches = difflib.get_close_matches(query, choices, n=1, cutoff=0.0)
        if not matches:
            return None
        best = matches[0]
        score = difflib.SequenceMatcher(None, query, best).ratio() * 100
        return best, score

from config import (
    COLUMN_ALIASES,
    DATASET_TYPE_RULES,
    EXPRESSION_MATRIX_MIN_NUMERIC_COLS,
    FUZZY_CONFIDENCE_THRESHOLD,
    RAW_COUNT_INTEGER_THRESHOLD,
    RAW_COUNT_ZERO_THRESHOLD,
    RECOMMENDED_FIGURES,
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ColumnMapping:
    raw_name: str         # Original column name in the file
    canonical: str        # Mapped canonical name (e.g. "log2fc")
    confidence: float     # 0.0 – 1.0
    method: str           # "exact", "alias", "fuzzy", "unmatched"


@dataclass
class DetectionResult:
    column_mappings: list[ColumnMapping]
    dataset_type: str
    recommended_figures: list[str]
    warnings: list[str] = field(default_factory=list)

    # Convenience accessor
    def canonical_map(self) -> dict[str, str]:
        """Return {canonical_name: raw_column_name} for matched columns.
        Respects user overrides set via _override_map."""
        base = {
            m.canonical: m.raw_name
            for m in self.column_mappings
            if m.method != "unmatched"
        }
        # Apply user overrides if set
        override = getattr(self, "_override_map", None)
        if override:
            base.update(override)
        return base

    def low_confidence_mappings(self) -> list[ColumnMapping]:
        return [m for m in self.column_mappings if 0 < m.confidence < 0.8]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect(df: pd.DataFrame) -> DetectionResult:
    """
    Run full auto-detection on *df*.

    Parameters
    ----------
    df:
        Raw DataFrame from parser.py.

    Returns
    -------
    DetectionResult
    """
    mappings = _map_columns(df.columns.tolist())
    detected_canonicals = {m.canonical for m in mappings if m.method != "unmatched"}
    dataset_type = _classify_dataset(df, detected_canonicals)
    recommended = RECOMMENDED_FIGURES.get(dataset_type, [])
    warnings = _build_warnings(mappings)

    return DetectionResult(
        column_mappings=mappings,
        dataset_type=dataset_type,
        recommended_figures=recommended,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Column mapping
# ---------------------------------------------------------------------------

def _map_columns(raw_columns: list[str]) -> list[ColumnMapping]:
    """
    Attempt to match every raw column to a canonical name.
    Strategy (in order): exact -> alias dict -> fuzzy -> unmatched.
    """
    # Pre-build a flat lookup: normalised_alias -> canonical
    alias_lookup: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            alias_lookup[alias] = canonical

    results: list[ColumnMapping] = []
    used_canonicals: set[str] = set()

    for raw in raw_columns:
        mapping = _match_single_column(raw, alias_lookup, used_canonicals)
        if mapping.method != "unmatched":
            used_canonicals.add(mapping.canonical)
        results.append(mapping)

    return results


def _match_single_column(
    raw: str,
    alias_lookup: dict[str, str],
    used_canonicals: set[str],
) -> ColumnMapping:
    normalised = _normalise(raw)

    # 1. Exact match in alias table
    if normalised in alias_lookup:
        canonical = alias_lookup[normalised]
        if canonical not in used_canonicals:
            return ColumnMapping(raw, canonical, 1.0, "alias")

    # 2. Fuzzy match against all known aliases
    all_aliases = list(alias_lookup.keys())
    match = _fuzzy_best_match(normalised, all_aliases)
    if match is not None:
        best_alias, score = match
        if score >= FUZZY_CONFIDENCE_THRESHOLD:
            canonical = alias_lookup[best_alias]
            if canonical not in used_canonicals:
                return ColumnMapping(raw, canonical, score / 100.0, "fuzzy")

    return ColumnMapping(raw, "unknown", 0.0, "unmatched")


def _normalise(name: str) -> str:
    """Lowercase, strip spaces, remove dots and underscores for comparison."""
    return name.lower().replace(" ", "").replace(".", "").replace("-", "")


# ---------------------------------------------------------------------------
# Dataset classification
# ---------------------------------------------------------------------------

def _classify_dataset(df: pd.DataFrame, detected: set[str]) -> str:
    """
    Apply ordered heuristic rules to name the dataset type.
    Distinguishes raw count matrices from normalised expression matrices.
    """
    for label, required in DATASET_TYPE_RULES:
        if label == "Raw Counts":
            if _looks_like_raw_counts(df, detected):
                return label
        elif label == "Expression Matrix":
            if _looks_like_expression_matrix(df, detected):
                return label
        elif all(col in detected for col in required):
            return label

    return "Unknown"


def _get_sample_cols(df: pd.DataFrame, detected: set[str]) -> list[str]:
    """Return numeric columns that are not known annotation fields."""
    annotation_canonicals = {"gene_id", "log2fc", "p_value", "adjusted_p", "base_mean", "stat"}
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    return [c for c in numeric_cols if _normalise(c) not in annotation_canonicals]


def _looks_like_raw_counts(df: pd.DataFrame, detected: set[str]) -> bool:
    """
    Heuristic: integer-valued columns with a meaningful fraction of zeros.
    HTSeq-count, featureCounts, Salmon (est_counts), Kallisto all produce
    non-negative integers with many zero-count genes.
    """
    sample_cols = _get_sample_cols(df, detected)
    if len(sample_cols) < EXPRESSION_MATRIX_MIN_NUMERIC_COLS:
        return False

    sample_data = df[sample_cols].apply(pd.to_numeric, errors="coerce").dropna()
    if sample_data.empty:
        return False

    flat = sample_data.values.flatten().astype(float)

    # Must be predominantly non-negative integers
    integer_fraction = (flat == flat.astype(int)).mean()
    if integer_fraction < RAW_COUNT_INTEGER_THRESHOLD:
        return False

    # Must have a meaningful fraction of zeros (unexpressed genes)
    zero_fraction = (flat == 0).mean()
    return zero_fraction >= RAW_COUNT_ZERO_THRESHOLD


def _looks_like_expression_matrix(df: pd.DataFrame, detected: set[str]) -> bool:
    """
    Heuristic: many numeric columns that aren't known annotation fields.
    Normalised matrices (TPM, FPKM, VST) have fractional values and fewer zeros.
    """
    sample_cols = _get_sample_cols(df, detected)
    return len(sample_cols) >= EXPRESSION_MATRIX_MIN_NUMERIC_COLS


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------

def _build_warnings(mappings: list[ColumnMapping]) -> list[str]:
    warnings: list[str] = []
    for m in mappings:
        if m.method == "fuzzy" and m.confidence < 0.85:
            warnings.append(
                f"Column '{m.raw_name}' was mapped to '{m.canonical}' "
                f"with {m.confidence:.0%} confidence — please verify."
            )
    return warnings
