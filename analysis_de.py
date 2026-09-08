"""
analysis_de.py
--------------
Differential expression analysis using PyDESeq2 — a Python reimplementation
of DESeq2 that produces equivalent results to the R package.

Responsibilities
----------------
- Accept a raw count matrix DataFrame + user-defined condition assignments.
- Run DESeq2 normalisation and Wald test.
- Return a results DataFrame with canonical column names the rest of the
  app already understands (log2FoldChange, pvalue, padj, baseMean).
- Merge results back onto the original DataFrame so gene metadata
  (gene name, gene type, etc.) is preserved for figures.

This module is intentionally isolated — the rest of the app treats the
merged results DataFrame exactly like an uploaded DESeq2 CSV.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class DECondition:
    """Maps sample column names to their condition label."""
    sample_name: str
    condition:   str


@dataclass
class DESettings:
    reference_condition: str          # the "control" group / reference timepoint
    test_condition:      str          # the "treatment" / KO group / test timepoint
    min_count:           int  = 10    # genes with lower total count are filtered
    alpha:               float = 0.05 # significance threshold for summary
    lfc_threshold:       float = 0.0  # minimum |log2FC| for significance
    batch_factor:        dict[str, str] | None = None  # {sample: batch_label} for paired/batch design
    subject_factor:      dict[str, str] | None = None  # {sample: subject_id} for repeated measures
    analysis_type:       str = "standard"  # "standard", "paired", "timeseries"


@dataclass
class DEResult:
    results_df:  pd.DataFrame          # full results merged with original metadata
    summary:     dict[str, Any]        # n_sig, n_up, n_down, etc.
    warnings:    list[str] = field(default_factory=list)
    error:       str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_deseq2(
    df: pd.DataFrame,
    canon_map: dict[str, str],
    conditions: list[DECondition],
    settings:   DESettings,
) -> DEResult:
    """
    Run PyDESeq2 on *df* using the provided condition assignments.

    Parameters
    ----------
    df:
        Raw count matrix. Gene annotation columns may be present.
    canon_map:
        {canonical -> raw_column_name} from DetectionResult.
    conditions:
        List of DECondition mapping each sample column to a condition label.
    settings:
        DE analysis settings (reference condition, thresholds, etc.).

    Returns
    -------
    DEResult
        results_df contains all original columns plus:
        baseMean, log2FoldChange, lfcSE, stat, pvalue, padj
    """
    try:
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.ds  import DeseqStats
    except ImportError:
        return DEResult(
            results_df = pd.DataFrame(),
            summary    = {},
            error      = (
                "PyDESeq2 is not installed. "
                "Run: pip install pydeseq2"
            ),
        )

    warnings: list[str] = []

    # ── 1. Build count matrix ─────────────────────────────────────────────
    sample_cols = [c.sample_name for c in conditions]
    gene_col    = canon_map.get("gene_id")

    count_matrix, gene_ids, warnings = _build_count_matrix(
        df, sample_cols, gene_col, settings.min_count, warnings
    )

    if count_matrix is None:
        return DEResult(
            results_df = pd.DataFrame(),
            summary    = {},
            warnings   = warnings,
            error      = "Could not build count matrix. Check that sample columns contain integer counts.",
        )

    # ── 2. Build metadata DataFrame ───────────────────────────────────────
    meta_dict: dict[str, list] = {
        "condition": [c.condition for c in conditions]
    }

    # Add batch factor (paired/batch-corrected analysis)
    if settings.batch_factor:
        meta_dict["batch"] = [
            settings.batch_factor.get(s, "unknown") for s in sample_cols
        ]

    # Add subject factor (repeated measures / time series)
    if settings.subject_factor:
        meta_dict["subject"] = [
            settings.subject_factor.get(s, f"subject_{i}") for i, s in enumerate(sample_cols)
        ]

    metadata = pd.DataFrame(meta_dict, index=sample_cols)

    # ── 3. Validate conditions ────────────────────────────────────────────
    unique_conds = metadata["condition"].unique().tolist()
    if settings.reference_condition not in unique_conds:
        return DEResult(
            results_df=pd.DataFrame(), summary={},
            error=f"Reference condition '{settings.reference_condition}' not found in assignments.",
        )
    if settings.test_condition not in unique_conds:
        return DEResult(
            results_df=pd.DataFrame(), summary={},
            error=f"Test condition '{settings.test_condition}' not found in assignments.",
        )
    if settings.reference_condition == settings.test_condition:
        return DEResult(
            results_df=pd.DataFrame(), summary={},
            error="Reference and test conditions must be different.",
        )

    n_ref  = (metadata["condition"] == settings.reference_condition).sum()
    n_test = (metadata["condition"] == settings.test_condition).sum()
    if n_ref < 2 or n_test < 2:
        warnings.append(
            f"Fewer than 2 replicates in one condition "
            f"(ref={n_ref}, test={n_test}). "
            "Results will be unreliable — DESeq2 requires replicates."
        )

    # ── 4. Run PyDESeq2 ───────────────────────────────────────────────────
    try:
        # Build design factors based on analysis type
        if settings.subject_factor and settings.analysis_type == "timeseries":
            # Repeated measures / time series: ~ subject + condition
            # subject blocks individual variation, condition tests timepoint effect
            design_factors = ["subject", "condition"]
            subjects = sorted(set(settings.subject_factor.values()))
            ref_level = [
                ["subject",   subjects[0]],
                ["condition", settings.reference_condition],
            ]
        elif settings.batch_factor:
            # Batch correction / paired: ~ batch + condition
            design_factors = ["batch", "condition"]
            ref_level      = [
                ["batch",     sorted(set(settings.batch_factor.values()))[0]],
                ["condition", settings.reference_condition],
            ]
        else:
            # Standard: ~ condition
            design_factors = "condition"
            ref_level      = ["condition", settings.reference_condition]

        dds = DeseqDataSet(
            counts         = count_matrix,
            metadata       = metadata,
            design_factors = design_factors,
            ref_level      = ref_level,
            quiet          = True,
        )
        dds.deseq2()

        stat_res = DeseqStats(
            dds,
            contrast       = ["condition", settings.test_condition,
                              settings.reference_condition],
            alpha          = settings.alpha,
            quiet          = True,
        )
        stat_res.summary()

        de_df: pd.DataFrame = stat_res.results_df.copy()

    except Exception as exc:
        return DEResult(
            results_df = pd.DataFrame(),
            summary    = {},
            warnings   = warnings,
            error      = f"PyDESeq2 failed: {exc}",
        )

    # ── 5. Merge back with original gene metadata ─────────────────────────
    de_df.index.name = "_deseq2_gene_id"
    de_df = de_df.reset_index()

    # Standardise column names so all downstream figures work
    de_df = de_df.rename(columns={
        "_deseq2_gene_id": "Gene_ID_deseq2",
        "baseMean":        "baseMean",
        "log2FoldChange":  "log2FoldChange",
        "lfcSE":           "lfcSE",
        "stat":            "stat",
        "pvalue":          "pvalue",
        "padj":            "padj",
    })

    # Merge with original df to recover gene name, type, etc.
    merged = _merge_with_original(df, de_df, gene_col, gene_ids, sample_cols)

    # ── 6. Summary statistics ─────────────────────────────────────────────
    padj_series = pd.to_numeric(merged.get("padj", pd.Series()), errors="coerce")
    lfc_series  = pd.to_numeric(merged.get("log2FoldChange", pd.Series()), errors="coerce")
    sig_mask    = padj_series < settings.alpha
    condition_map = {c.sample_name: c.condition for c in conditions}
    summary = {
        "n_genes_tested":  len(merged),
        "n_significant":   int(sig_mask.sum()),
        "n_up":            int((sig_mask & (lfc_series > settings.lfc_threshold)).sum()),
        "n_down":          int((sig_mask & (lfc_series < -settings.lfc_threshold)).sum()),
        "reference":       settings.reference_condition,
        "test":            settings.test_condition,
        "alpha":           settings.alpha,
        "_condition_map":  condition_map,
    }

    return DEResult(results_df=merged, summary=summary, warnings=warnings)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_count_matrix(
    df:         pd.DataFrame,
    sample_cols: list[str],
    gene_col:   str | None,
    min_count:  int,
    warnings:   list[str],
) -> tuple[pd.DataFrame | None, list[str], list[str]]:
    """
    Extract and validate the integer count matrix.
    Returns (count_df, gene_ids, warnings).
    count_df has samples as rows, genes as columns (PyDESeq2 convention).
    """
    try:
        counts = df[sample_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        counts = counts.astype(int)
    except Exception as exc:
        warnings.append(f"Could not convert counts to integers: {exc}")
        return None, [], warnings

    # Gene identifiers for the count matrix index
    if gene_col and gene_col in df.columns:
        gene_ids = df[gene_col].astype(str).tolist()
    else:
        gene_ids = [str(i) for i in df.index]

    # Make unique if needed
    if len(set(gene_ids)) != len(gene_ids):
        warnings.append("Duplicate gene IDs detected — making unique by appending index.")
        gene_ids = [f"{g}_{i}" if gene_ids.count(g) > 1 else g
                    for i, g in enumerate(gene_ids)]

    counts.index = gene_ids

    # Filter low-count genes (standard DESeq2 pre-filter)
    total_counts = counts.sum(axis=1)
    keep = total_counts >= min_count
    n_filtered = (~keep).sum()
    if n_filtered > 0:
        warnings.append(
            f"{n_filtered:,} genes with total count < {min_count} were filtered out "
            f"({keep.sum():,} genes remain)."
        )
    counts = counts[keep]

    if counts.empty:
        warnings.append("No genes remain after filtering. Try lowering the minimum count threshold.")
        return None, [], warnings

    # PyDESeq2 expects: rows=samples, cols=genes
    count_df = counts.T

    remaining_gene_ids = counts.index.tolist()
    return count_df, remaining_gene_ids, warnings


def _merge_with_original(
    original_df: pd.DataFrame,
    de_df:       pd.DataFrame,
    gene_col:    str | None,
    gene_ids:    list[str],
    sample_cols: list[str],
) -> pd.DataFrame:
    """
    Merge DE results back with original metadata AND sample expression columns.
    Sample columns are log2(count + 1) transformed for display in heatmap/boxplot.
    """
    if gene_col and gene_col in original_df.columns:
        # Keep ALL original columns including sample counts
        meta = original_df.copy()
        meta["Gene_ID_deseq2"] = original_df[gene_col].astype(str)

        # Keep raw counts as-is — figures handle their own transformation
        # (heatmap z-scores from raw, boxplot/violin log2 on render)
        merged = de_df.merge(meta, on="Gene_ID_deseq2", how="left")
    else:
        merged = de_df.copy()

    return merged.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Condition auto-inference
# ---------------------------------------------------------------------------

def infer_conditions_from_columns(sample_cols: list[str]) -> dict[str, list[str]]:
    """
    Automatically group sample columns into Control and Treatment
    based on biological keywords in the column names.

    Control keywords: WT, wildtype, control, ctrl, con, neg, vehicle,
                      untreated, normal, mock, non-OA, healthy
    Treatment keywords: KO, knockout, KD, knockdown, mut, treated,
                        drug, si, OA, overexpression, OE

    Always returns Control before Treatment so the UI defaults correctly.
    Returns {condition_label: [sample_col, ...]}
    """
    # Ordered from most specific to least specific to avoid false matches
    # Use word-boundary style matching (check prefix/suffix/whole-word)
    control_patterns = [
        "wildtype", "wild_type", "wild-type",
        "untreated", "vehicle", "normal", "healthy",
        "non-oa", "nonoa", "non_oa",
        "mock", "ctrl", "control",
        "neg",
    ]
    # WT checked separately — it's 2 chars so needs careful matching
    treat_patterns = [
        "knockout", "knock_out", "knock-out",
        "knockdown", "knock_down", "knock-down",
        "overexpression", "over_expression",
        "treated", "treatment",
        "mut", "mutant",
    ]
    # Short keywords checked as word-boundary matches only
    control_short = {"wt", "con"}
    treat_short   = {"ko", "kd", "oe", "si", "oa"}

    control_cols:   list[str] = []
    treatment_cols: list[str] = []
    unknown_cols:   list[str] = []

    for col in sample_cols:
        lower = col.lower()
        # Remove digits and underscores for token extraction
        import re as _re
        tokens = set(
            t for t in _re.split(r"[_\-\s\d]", lower) if t
        )

        matched = False

        # Check long patterns first (more specific)
        for pat in control_patterns:
            if pat in lower:
                control_cols.append(col)
                matched = True
                break

        if not matched:
            for pat in treat_patterns:
                if pat in lower:
                    treatment_cols.append(col)
                    matched = True
                    break

        # Short keyword token matching — check if any token STARTS WITH the keyword
        # This handles cases like "wtbcsp" containing "wt" or "kobcsp" containing "ko"
        if not matched:
            for token in tokens:
                if any(token.startswith(kw) or token == kw for kw in control_short):
                    control_cols.append(col)
                    matched = True
                    break
            if not matched:
                for token in tokens:
                    if any(token.startswith(kw) or token == kw for kw in treat_short):
                        treatment_cols.append(col)
                        matched = True
                        break

        # Final fallback: check if the raw column name starts with a short keyword
        if not matched:
            lower_start = lower.split("_")[0] if "_" in lower else lower[:6]
            if any(lower_start.startswith(kw) for kw in control_short):
                control_cols.append(col)
                matched = True
            elif any(lower_start.startswith(kw) for kw in treat_short):
                treatment_cols.append(col)
                matched = True

        if not matched:
            unknown_cols.append(col)

    # Always return Control first, then Treatment
    result: dict[str, list[str]] = {}
    if control_cols:
        result["Control"] = control_cols
    if treatment_cols:
        result["Treatment"] = treatment_cols
    if unknown_cols:
        result["Unknown"] = unknown_cols

    # If nothing matched at all, split 50/50 as best guess
    if not result:
        mid = len(sample_cols) // 2
        result["Control"]   = sample_cols[:mid]
        result["Treatment"] = sample_cols[mid:]

    return result
