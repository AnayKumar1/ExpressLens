"""
analysis_enrichment.py
-----------------------
GO and KEGG enrichment via direct Enrichr API calls.

Bypasses gseapy entirely to avoid version compatibility issues.
Uses the Enrichr REST API directly — requires internet connection.
"""

from __future__ import annotations

import json
import ssl
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

import pandas as pd

try:
    import requests as _requests
    _HAS_REQUESTS = True
except ImportError:
    _HAS_REQUESTS = False


ENRICHR_BASE = "https://maayanlab.cloud/Enrichr"

# Mac SSL fix — Python on Mac often lacks system certificates
# This is safe for the Enrichr academic API
_SSL_CONTEXT = ssl.create_default_context()
try:
    import certifi
    _SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    _SSL_CONTEXT.check_hostname = False
    _SSL_CONTEXT.verify_mode = ssl.CERT_NONE

GENE_SET_LIBRARIES = {
    "mouse": {
        "GO Biological Process": "GO_Biological_Process_2023",
        "GO Molecular Function": "GO_Molecular_Function_2023",
        "GO Cellular Component": "GO_Cellular_Component_2023",
        "KEGG Pathways":         "KEGG_2019_Mouse",
    },
    "human": {
        "GO Biological Process": "GO_Biological_Process_2023",
        "GO Molecular Function": "GO_Molecular_Function_2023",
        "GO Cellular Component": "GO_Cellular_Component_2023",
        "KEGG Pathways":         "KEGG_2021_Human",
    },
}


@dataclass
class EnrichmentResult:
    database:   str
    results_df: pd.DataFrame
    top_df:     pd.DataFrame
    error:      str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None and not self.results_df.empty


@dataclass
class EnrichmentRun:
    gene_list: list[str]
    organism:  str
    results:   dict[str, EnrichmentResult] = field(default_factory=dict)
    warnings:  list[str]                   = field(default_factory=list)
    error:     str | None                  = None

    @property
    def succeeded(self) -> bool:
        return self.error is None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_enrichment(
    gene_list:   list[str],
    databases:   list[str],
    organism:    str   = "mouse",
    top_n:       int   = 20,
    p_threshold: float = 0.05,
) -> EnrichmentRun:

    gene_list = _clean_gene_list(gene_list)
    if len(gene_list) < 5:
        return EnrichmentRun(
            gene_list=gene_list, organism=organism,
            error=f"Only {len(gene_list)} valid gene symbols. Need at least 5.",
        )

    run = EnrichmentRun(gene_list=gene_list, organism=organism)

    # Step 1: submit gene list to Enrichr, get user_list_id
    try:
        user_list_id = _submit_gene_list(gene_list)
    except Exception as exc:
        return EnrichmentRun(
            gene_list=gene_list, organism=organism,
            error=(
                f"Could not connect to Enrichr: {exc}. "
                "Check your internet connection."
            ),
        )

    # Step 2: query each database
    libs = GENE_SET_LIBRARIES.get(organism, GENE_SET_LIBRARIES["mouse"])
    for db_label in databases:
        lib_name = libs.get(db_label)
        if not lib_name:
            run.warnings.append(f"Unknown database '{db_label}' — skipped.")
            continue

        try:
            df = _query_enrichr(user_list_id, lib_name, len(gene_list))
            if df.empty:
                run.results[db_label] = EnrichmentResult(
                    database=db_label,
                    results_df=pd.DataFrame(),
                    top_df=pd.DataFrame(),
                    error=f"No results returned for {db_label}.",
                )
                continue

            # Filter by adjusted p-value
            if "Adjusted P-value" in df.columns:
                df_sig = df[df["Adjusted P-value"] < p_threshold].copy()
            else:
                df_sig = df.copy()

            if df_sig.empty:
                run.results[db_label] = EnrichmentResult(
                    database=db_label,
                    results_df=pd.DataFrame(),
                    top_df=pd.DataFrame(),
                    error=f"No significant terms in {db_label} at p < {p_threshold}. Try raising threshold.",
                )
                continue

            # Sort by Fold Enrichment descending (most enriched first)
            # padj already used as filter above — now rank by effect size
            if "Fold Enrichment" in df_sig.columns:
                df_sig = df_sig.sort_values("Fold Enrichment", ascending=False)
            else:
                df_sig = df_sig.sort_values("Adjusted P-value", ascending=True)
            run.results[db_label] = EnrichmentResult(
                database   = db_label,
                results_df = df_sig,
                top_df     = df_sig.head(top_n),
            )

            # Small delay to be polite to the API
            time.sleep(0.3)

        except Exception as exc:
            run.results[db_label] = EnrichmentResult(
                database=db_label,
                results_df=pd.DataFrame(),
                top_df=pd.DataFrame(),
                error=str(exc),
            )

    return run


def get_significant_genes(
    de_results_df: pd.DataFrame,
    canon_map:     dict[str, str],
    padj_threshold: float = 0.05,
    lfc_threshold:  float = 0.0,
    direction:      str   = "both",
) -> list[str]:
    padj_col  = canon_map.get("adjusted_p") or canon_map.get("p_value")
    lfc_col   = canon_map.get("log2fc")
    label_col = _get_label_col(canon_map, de_results_df.columns.tolist())

    if not padj_col or padj_col not in de_results_df.columns:
        return []
    if not label_col:
        return []

    padj = pd.to_numeric(de_results_df[padj_col], errors="coerce")
    mask = padj < padj_threshold

    if lfc_col and lfc_col in de_results_df.columns and lfc_threshold > 0:
        lfc = pd.to_numeric(de_results_df[lfc_col], errors="coerce")
        mask &= lfc.abs() > lfc_threshold

    if direction == "up" and lfc_col and lfc_col in de_results_df.columns:
        lfc = pd.to_numeric(de_results_df[lfc_col], errors="coerce")
        mask &= lfc > 0
    elif direction == "down" and lfc_col and lfc_col in de_results_df.columns:
        lfc = pd.to_numeric(de_results_df[lfc_col], errors="coerce")
        mask &= lfc < 0

    genes = de_results_df[mask][label_col].dropna().astype(str).tolist()
    return _clean_gene_list(genes)


def detect_organism(gene_list: list[str]) -> str:
    if not gene_list:
        return "mouse"
    sample = [g for g in gene_list[:50] if g.isalpha()]
    if not sample:
        return "mouse"
    upper = sum(1 for g in sample if g.isupper())
    return "human" if upper / len(sample) > 0.6 else "mouse"


# ---------------------------------------------------------------------------
# Enrichr API helpers
# ---------------------------------------------------------------------------

def _submit_gene_list(gene_list: list[str]) -> int:
    """Submit gene list to Enrichr and return user_list_id.

    Uses requests library with files= parameter — this is the exact
    format the Enrichr API expects (multipart with filename field).
    Falls back to urllib if requests is not available.
    """
    gene_str = "\n".join(gene_list)
    url = f"{ENRICHR_BASE}/addList"

    if _HAS_REQUESTS:
        # requests files= sends correct multipart/form-data with filename
        resp = _requests.post(
            url,
            files={
                "list":        (None, gene_str),
                "description": (None, "RNASeqVisualizer"),
            },
            timeout=30,
            verify=False,   # handles Mac SSL certificate issues
        )
        resp.raise_for_status()
        result = resp.json()
    else:
        # urllib fallback
        import urllib.parse
        data = urllib.parse.urlencode([
            ("list", gene_str),
            ("description", "RNASeqVisualizer"),
        ]).encode("utf-8")
        req = urllib.request.Request(
            url, data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        with urllib.request.urlopen(req, timeout=30, context=_SSL_CONTEXT) as r:
            result = json.loads(r.read().decode("utf-8"))

    user_list_id = result.get("userListId")
    if not user_list_id:
        raise ValueError(f"Enrichr did not return userListId: {result}")
    return int(user_list_id)


def _query_enrichr(user_list_id: int, lib_name: str, query_size: int = 0) -> pd.DataFrame:
    """Query Enrichr for enrichment results."""
    url = f"{ENRICHR_BASE}/enrich?userListId={user_list_id}&backgroundType={lib_name}"

    if _HAS_REQUESTS:
        resp = _requests.get(url, timeout=30, verify=False)
        resp.raise_for_status()
        data = resp.json()
    else:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=30, context=_SSL_CONTEXT) as r:
            data = json.loads(r.read().decode("utf-8"))

    terms = data.get(lib_name, [])
    if not terms:
        return pd.DataFrame()

    BACKGROUND_SIZE = 21_000
    rows = []
    for t in terms:
        try:
            genes_list = t[5] if isinstance(t[5], list) else str(t[5]).split(";")
            k = len(genes_list)
            K = int(t[7]) if len(t) > 7 else 0
            n = query_size
            fold_enrichment = round((k / n) / (K / BACKGROUND_SIZE), 3) if n > 0 and K > 0 else 0.0
            rows.append({
                "Term":             t[1],
                "Overlap":          f"{k}/{K}" if K > 0 else str(k),
                "P-value":          float(t[2]),
                "Adjusted P-value": float(t[6]),
                "Fold Enrichment":  fold_enrichment,
                "Combined Score":   float(t[4]),
                "Genes":            ";".join(genes_list),
            })
        except (IndexError, TypeError, ValueError):
            continue
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# Gene list helpers
# ---------------------------------------------------------------------------

def _clean_gene_list(genes: list[str]) -> list[str]:
    sep_fixes = {f"{i}-Sep": f"Sept{i}" for i in range(1, 15)}
    cleaned = []
    seen: set[str] = set()
    for g in genes:
        g = str(g).strip()
        if not g or g.lower() in {"nan", "none", ""}: continue
        if g.upper().startswith("ENS"): continue
        if g.endswith("Rik") or g.endswith("Rik2"): continue
        if g in sep_fixes:
            g = sep_fixes[g]
        if g in seen: continue
        seen.add(g)
        cleaned.append(g)
    return cleaned


def _get_label_col(canon_map: dict[str, str], columns: list[str]) -> str | None:
    for role in ("gene_name", "gene_id"):
        col = canon_map.get(role)
        if col and col in columns:
            return col
    return None
