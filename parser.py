"""
parser.py
---------
Reads uploaded files into pandas DataFrames.

Handles:
- CSV, TSV, TXT (auto-detects delimiter)
- Excel (.xlsx, .xls)
- Files with blank first header cell (gene ID as index, no column name)
- Multiple files merged into one count matrix
"""

from __future__ import annotations

import gzip
import io
import csv
from pathlib import Path
from typing import NamedTuple

import pandas as pd


class ParseResult(NamedTuple):
    df:           pd.DataFrame
    format_label: str
    delimiter:    str


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_uploaded_file(file_obj: io.BytesIO, filename: str) -> ParseResult:
    """
    Parse a single file into a DataFrame.
    Handles blank first header cell (common in count matrices).
    """
    suffix = Path(filename).suffix.lower()

    if suffix in {".xlsx", ".xls"}:
        return _parse_excel(file_obj)

    raw_bytes = file_obj.read()

    # Decompress gzip files transparently
    if suffix == ".gz" or raw_bytes[:2] == b"\x1f\x8b":
        try:
            raw_bytes = gzip.decompress(raw_bytes)
            # Update suffix based on inner filename
            inner = Path(filename.replace(".gz", "")).suffix.lower()
            suffix = inner if inner else ".txt"
        except Exception as exc:
            raise ValueError(f"Could not decompress '{filename}': {exc}") from exc

    text = _decode(raw_bytes, filename)

    if not text.strip():
        raise ValueError("The uploaded file is empty.")

    # Detect Agilent microarray format before trying delimiter detection
    if _is_agilent_format(text):
        df = _parse_agilent(text)
        _validate_not_empty(df)
        return ParseResult(df=df, format_label="Agilent Microarray", delimiter="	")

    delimiter = _detect_delimiter(text, suffix)
    df        = _parse_text(text, delimiter)
    fmt       = "TSV" if delimiter == "\t" else "CSV"
    return ParseResult(df=df, format_label=fmt, delimiter=delimiter)


def merge_count_files(
    file_objs: list[tuple[io.BytesIO, str]]
) -> ParseResult:
    """
    Merge multiple count matrix files into one combined DataFrame.

    Each file should have:
      - One gene ID column (first column, possibly with blank header)
      - One or more sample count columns

    Genes are matched by their ID across files. Only genes present in ALL
    files are kept (inner join). Sample columns are combined side by side.

    Parameters
    ----------
    file_objs:
        List of (BytesIO, filename) tuples.

    Returns
    -------
    ParseResult with merged DataFrame.
    """
    if not file_objs:
        raise ValueError("No files provided.")

    dfs: list[pd.DataFrame] = []
    all_delimiters: list[str] = []

    for file_obj, filename in file_objs:
        result = parse_uploaded_file(file_obj, filename)
        dfs.append(result.df)
        all_delimiters.append(result.delimiter)

    if len(dfs) == 1:
        return ParseResult(
            df=dfs[0],
            format_label="TSV" if all_delimiters[0] == "\t" else "CSV",
            delimiter=all_delimiters[0],
        )

    merged = _merge_dataframes(dfs)
    return ParseResult(df=merged, format_label="Merged", delimiter="\t")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _decode(raw: bytes, filename: str) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode '{filename}'. Try saving as UTF-8.")


def _parse_agilent(text: str) -> pd.DataFrame:
    """
    Parse Agilent microarray format.
    Finds the FEATURES row for column names, reads DATA rows only,
    filters out control probes (ControlType != 0),
    and returns a tidy DataFrame with ProbeName, SystematicName,
    and gProcessedSignal (the normalised signal intensity).
    """
    lines = text.splitlines()

    header_cols: list[str] = []
    header_idx: int = -1
    for i, line in enumerate(lines):
        if line.startswith("FEATURES	"):
            header_cols = line.split("	")[1:]
            header_idx  = i
            break

    if header_idx == -1 or not header_cols:
        raise ValueError(
            "Could not find FEATURES header row in Agilent file. "
            "Make sure this is a valid Agilent Feature Extraction output."
        )

    data_rows = []
    for line in lines[header_idx + 1:]:
        if line.startswith("DATA	"):
            parts = line.split("	")[1:]
            if len(parts) == len(header_cols):
                data_rows.append(parts)

    if not data_rows:
        raise ValueError("No DATA rows found in Agilent file.")

    df = pd.DataFrame(data_rows, columns=header_cols)

    # Filter out control probes (ControlType = 0 means real probes)
    if "ControlType" in df.columns:
        df = df[df["ControlType"] == "0"].copy()

    # Keep only useful columns
    keep = [c for c in [
        "ProbeName", "SystematicName", "gProcessedSignal",
        "gIsPosAndSignif", "gIsWellAboveBG", "gBGSubSignal",
    ] if c in df.columns]
    df = df[keep].reset_index(drop=True)

    # Rename to standard names the rest of the tool understands
    df = df.rename(columns={
        "ProbeName":        "Gene_ID",
        "SystematicName":   "Gene_name",
        "gProcessedSignal": "Signal",
    })

    # Convert signal to numeric
    if "Signal" in df.columns:
        df["Signal"] = pd.to_numeric(df["Signal"], errors="coerce")

    return df


def _parse_featurecounts(df: pd.DataFrame) -> pd.DataFrame:
    """
    featureCounts output has annotation columns before sample columns:
    Geneid, Chr, Start, End, Strand, Length, sample1, sample2...
    Strip the annotation columns and keep gene ID + samples.
    """
    annotation = {"Chr","Start","End","Strand","Length","chr","start","end","strand","length"}
    drop_cols   = [c for c in df.columns if c in annotation]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    # Rename Geneid -> Gene_ID
    if "Geneid" in df.columns:
        df = df.rename(columns={"Geneid": "Gene_ID"})
    return df.reset_index(drop=True)


def _parse_salmon_kallisto(df: pd.DataFrame) -> pd.DataFrame:
    """
    Salmon/Kallisto output: Name, Length, EffectiveLength, TPM, NumReads
    For a count matrix we want Name + NumReads (or est_counts).
    """
    count_col = next(
        (c for c in df.columns if c.lower() in {"numreads","num_reads","est_counts","estimatedcounts","expected_count"}),
        None
    )
    name_col = next(
        (c for c in df.columns if c.lower() in {"name","target_id","transcript_id","gene_id"}),
        None
    )
    if name_col and count_col:
        result = df[[name_col, count_col]].copy()
        result = result.rename(columns={name_col: "Gene_ID", count_col: "Count"})
        return result.reset_index(drop=True)
    return df


def _is_featurecounts(df: pd.DataFrame) -> bool:
    """featureCounts has Chr, Start, End, Strand, Length columns."""
    fc_cols = {"Chr","Start","End","Strand","Length"}
    return len(fc_cols & set(df.columns)) >= 3


def _is_salmon_kallisto(df: pd.DataFrame) -> bool:
    """Salmon/Kallisto has TPM and NumReads/est_counts columns."""
    salmon_cols = {"TPM","NumReads","EffectiveLength","effective_length","est_counts","tpm"}
    return len(salmon_cols & set(df.columns)) >= 2


def _is_agilent_format(text: str) -> bool:
    """Check if file looks like Agilent Feature Extraction output."""
    first_lines = text[:2000]
    return "FEPARAMS" in first_lines or "FEATURES\t" in first_lines

def _detect_delimiter(text: str, suffix: str) -> str:
    if suffix == ".tsv":
        return "\t"
    if suffix == ".csv":
        return ","

    # For .txt and others, sniff — but check first line manually
    # to handle blank-first-cell TSV files
    first_line = text.split("\n")[0]
    tabs   = first_line.count("\t")
    commas = first_line.count(",")

    if tabs > 2:
        return "\t"
    if commas > 2:
        return ","

    # Fall back to csv.Sniffer
    try:
        sample  = text[:4096]
        dialect = csv.Sniffer().sniff(sample, delimiters="\t,;|")
        return dialect.delimiter
    except csv.Error:
        return "\t" if tabs >= commas else ","


def _parse_text(text: str, delimiter: str) -> pd.DataFrame:
    """
    Parse text into DataFrame, handling blank first header cell.
    A blank first cell means gene IDs are the row index with no column name.
    """
    buf = io.StringIO(text)
    first_line = text.split("\n")[0]

    # Detect blank first cell: line starts with delimiter
    blank_first_cell = first_line.startswith(delimiter)

    try:
        if blank_first_cell:
            # Read with index_col=0 so gene IDs become the index
            df = pd.read_csv(
                buf,
                sep=delimiter,
                index_col=0,
                engine="python",
            )
            # Reset index to make gene IDs a regular column named "Gene_ID"
            df = df.reset_index()
            df = df.rename(columns={df.columns[0]: "Gene_ID"})
        else:
            df = pd.read_csv(buf, sep=delimiter, engine="python")
    except Exception as exc:
        raise ValueError(f"Could not parse file: {exc}") from exc

    _validate_not_empty(df)

    # Strip unnamed row-number columns (e.g. from R write.csv or Excel export)
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed:") or str(c) == ""]
    if unnamed:
        df = df.drop(columns=unnamed)

    # Rename common gene ID column variants to Gene_ID
    for col in df.columns:
        if str(col).lower() in {"geneid", "gene_id", "gene.id"}:
            df = df.rename(columns={col: "Gene_ID"})
            break

    # Auto-convert known formats
    if _is_featurecounts(df):
        df = _parse_featurecounts(df)
    elif _is_salmon_kallisto(df):
        df = _parse_salmon_kallisto(df)

    return df


def _parse_excel(file_obj: io.BytesIO) -> ParseResult:
    try:
        df = pd.read_excel(file_obj, engine="openpyxl")
    except Exception as exc:
        raise ValueError(f"Could not read Excel file: {exc}") from exc
    _validate_not_empty(df)
    return ParseResult(df=df, format_label="Excel", delimiter="")


def _validate_not_empty(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("The uploaded file is empty.")
    if df.shape[1] < 2:
        raise ValueError(
            "The file appears to have only one column. "
            "Check that the correct delimiter is used."
        )


def _merge_dataframes(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    """
    Merge list of count DataFrames on their gene ID column.
    Detects which column is the gene ID (first non-numeric column).
    """
    processed: list[pd.DataFrame] = []

    for i, df in enumerate(dfs):
        # Find gene ID column — first text/object column
        gene_col = None
        for col in df.columns:
            if df[col].dtype == object or str(df[col].dtype) == "object":
                gene_col = col
                break

        if gene_col is None:
            # All numeric — use index
            df = df.copy()
            df.insert(0, "Gene_ID", df.index.astype(str))
            gene_col = "Gene_ID"

        # Rename gene col to standard name for merging
        df = df.rename(columns={gene_col: "_gene_id_merge"})

        # Make sample columns unique if same name appears in multiple files
        sample_cols = [c for c in df.columns if c != "_gene_id_merge"]
        rename_map  = {}
        for col in sample_cols:
            # Only add suffix if column name would clash
            rename_map[col] = col
        df = df.rename(columns=rename_map)

        processed.append(df)

    # Merge all on gene ID
    merged = processed[0]
    for df in processed[1:]:
        # Find overlapping sample columns and rename to avoid clash
        existing_cols = set(merged.columns) - {"_gene_id_merge"}
        new_cols      = set(df.columns) - {"_gene_id_merge"}
        overlap       = existing_cols & new_cols

        if overlap:
            # This shouldn't happen if files have different sample names
            # but handle it gracefully
            suffix = f"_file{len(processed)}"
            df = df.rename(columns={c: f"{c}{suffix}" for c in overlap})

        merged = pd.merge(merged, df, on="_gene_id_merge", how="inner")

    merged = merged.rename(columns={"_gene_id_merge": "Gene_ID"})
    _validate_not_empty(merged)
    return merged
