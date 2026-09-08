"""
analysis_ai.py
--------------
AI-powered biological interpretation of RNA-seq results using Claude.

Sends top differentially expressed genes to the Claude API and returns
a plain-English biological interpretation covering:
  - What pathways/processes are likely affected
  - Whether the pattern makes biological sense
  - Key genes of interest and their known functions
  - Potential downstream implications

Also supports follow-up questions about the results.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class AIInterpretation:
    interpretation: str
    genes_discussed: list[str]
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None and bool(self.interpretation)


@dataclass
class ConversationMessage:
    role: str    # "user" or "assistant"
    content: str


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def interpret_results(
    de_results_df: pd.DataFrame,
    canon_map:     dict[str, str],
    organism:      str = "mouse",
    context:       dict[str, Any] | None = None,
    n_genes:       int = 50,
) -> AIInterpretation:
    """
    Generate a biological interpretation of DE results using Claude.

    Parameters
    ----------
    de_results_df:
        DataFrame with DESeq2 results (log2FC, padj, gene names).
    canon_map:
        Column mapping from detector.
    organism:
        "mouse" or "human".
    context:
        Optional dict with extra info: cell_type, comparison, experiment_notes.
    n_genes:
        Number of top genes to send (split up/down).
    """
    try:
        gene_summary = _build_gene_summary(de_results_df, canon_map, n_genes)
        prompt       = _build_prompt(gene_summary, organism, context or {})
        response     = _call_claude(prompt)
        genes        = _extract_gene_names(gene_summary)
        return AIInterpretation(interpretation=response, genes_discussed=genes)
    except Exception as exc:
        return AIInterpretation(
            interpretation="",
            genes_discussed=[],
            error=str(exc),
        )


def ask_followup(
    question:      str,
    history:       list[ConversationMessage],
    de_results_df: pd.DataFrame,
    canon_map:     dict[str, str],
    organism:      str = "mouse",
    context:       dict[str, Any] | None = None,
) -> AIInterpretation:
    """
    Ask a follow-up question about the results, maintaining conversation history.
    """
    try:
        gene_summary = _build_gene_summary(de_results_df, canon_map, n_genes=30)
        messages     = _build_conversation(history, question, gene_summary, organism, context or {})
        response     = _call_claude_conversation(messages)
        return AIInterpretation(interpretation=response, genes_discussed=[])
    except Exception as exc:
        return AIInterpretation(
            interpretation="",
            genes_discussed=[],
            error=str(exc),
        )


# ---------------------------------------------------------------------------
# Gene summary builder
# ---------------------------------------------------------------------------

def _build_gene_summary(
    df:        pd.DataFrame,
    canon_map: dict[str, str],
    n_genes:   int,
) -> dict[str, Any]:
    """Extract top up/down regulated genes and key statistics."""
    padj_col  = canon_map.get("adjusted_p") or canon_map.get("p_value")
    lfc_col   = canon_map.get("log2fc")
    label_col = _get_label_col(canon_map, df.columns.tolist())

    if not padj_col or not lfc_col or not label_col:
        return {"error": "Missing required columns"}

    padj = pd.to_numeric(df[padj_col], errors="coerce")
    lfc  = pd.to_numeric(df[lfc_col],  errors="coerce")

    sig = df[padj < 0.05].copy()
    sig["_padj"] = padj[padj < 0.05]
    sig["_lfc"]  = lfc[padj < 0.05]

    half = max(5, n_genes // 2)

    up   = sig[sig["_lfc"] > 0].nsmallest(half, "_padj")
    down = sig[sig["_lfc"] < 0].nsmallest(half, "_padj")

    def gene_list(subset: pd.DataFrame) -> list[dict]:
        rows = []
        for _, row in subset.iterrows():
            rows.append({
                "gene":   str(row[label_col]),
                "log2fc": round(float(row["_lfc"]), 2),
                "padj":   float(row["_padj"]),
            })
        return rows

    return {
        "n_significant": int((padj < 0.05).sum()),
        "n_up":          int(((padj < 0.05) & (lfc > 0)).sum()),
        "n_down":        int(((padj < 0.05) & (lfc < 0)).sum()),
        "top_up":        gene_list(up),
        "top_down":      gene_list(down),
    }


def _extract_gene_names(summary: dict) -> list[str]:
    genes = []
    for g in summary.get("top_up", []):
        genes.append(g["gene"])
    for g in summary.get("top_down", []):
        genes.append(g["gene"])
    return genes


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def _build_prompt(
    gene_summary: dict[str, Any],
    organism:     str,
    context:      dict[str, Any],
) -> str:
    org_name  = "Mus musculus (mouse)" if organism == "mouse" else "Homo sapiens (human)"
    cell_type = context.get("cell_type", "unknown cell type")
    comparison= context.get("comparison", "treatment vs control")
    notes     = context.get("experiment_notes", "")

    up_genes   = gene_summary.get("top_up",   [])
    down_genes = gene_summary.get("top_down", [])
    n_sig      = gene_summary.get("n_significant", 0)
    n_up       = gene_summary.get("n_up", 0)
    n_down     = gene_summary.get("n_down", 0)

    up_str = "\n".join(
        f"  - {g['gene']} (log2FC={g['log2fc']:+.2f}, padj={g['padj']:.2e})"
        for g in up_genes[:20]
    ) or "  None"

    down_str = "\n".join(
        f"  - {g['gene']} (log2FC={g['log2fc']:+.2f}, padj={g['padj']:.2e})"
        for g in down_genes[:20]
    ) or "  None"

    prompt = f"""You are an expert RNA-seq bioinformatician and molecular biologist.
A researcher has performed differential expression analysis and needs help interpreting the biological meaning of their results.

EXPERIMENT DETAILS:
- Organism: {org_name}
- Cell type / tissue: {cell_type}
- Comparison: {comparison}
- Additional notes: {notes if notes else "None provided"}

DIFFERENTIAL EXPRESSION SUMMARY:
- Total significant genes (padj < 0.05): {n_sig}
- Upregulated in test condition: {n_up}
- Downregulated in test condition: {n_down}

TOP UPREGULATED GENES (positive log2FC = higher in test condition):
{up_str}

TOP DOWNREGULATED GENES (negative log2FC = lower in test condition):
{down_str}

Please provide a clear biological interpretation of these results. Include:

1. **Overall pattern** — What does the overall direction and magnitude of changes suggest?
2. **Key pathways and processes** — What biological pathways or cellular processes do these genes implicate? Group related genes together.
3. **Notable genes** — Highlight 3-5 specific genes that are most biologically interesting and explain what they do.
4. **Biological coherence** — Do the up and downregulated genes tell a consistent biological story? Any surprising findings?
5. **Suggested next steps** — What follow-up experiments or analyses would you recommend?

Write in clear language accessible to a wet-lab researcher who understands biology but may not know every gene. Be specific about the genes in this dataset rather than speaking generally."""

    return prompt


def _build_conversation(
    history:      list[ConversationMessage],
    new_question: str,
    gene_summary: dict[str, Any],
    organism:     str,
    context:      dict[str, Any],
) -> list[dict[str, str]]:
    """Build message list for follow-up conversation."""
    messages = []

    # Include brief context as system-level first message if no history yet
    if not history:
        ctx = f"Context: {organism} RNA-seq, {context.get('comparison','treatment vs control')}, {context.get('cell_type','')}"
        n_sig = gene_summary.get("n_significant", 0)
        genes = [g["gene"] for g in gene_summary.get("top_up", [])[:10]]
        genes += [g["gene"] for g in gene_summary.get("top_down", [])[:10]]
        messages.append({
            "role": "user",
            "content": (
                f"I'm analysing RNA-seq data. {ctx}. "
                f"{n_sig} significant genes including: {', '.join(genes[:15])}. "
                "Please keep this context for our conversation."
            )
        })
        messages.append({
            "role": "assistant",
            "content": "Understood. I have the context of your RNA-seq experiment. What would you like to know?"
        })

    # Add conversation history
    for msg in history:
        messages.append({"role": msg.role, "content": msg.content})

    # Add new question
    messages.append({"role": "user", "content": new_question})
    return messages


# ---------------------------------------------------------------------------
# Claude API calls
# ---------------------------------------------------------------------------

def _call_claude(prompt: str) -> str:
    """Single-turn interpretation call."""
    import urllib.request, json, ssl

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode    = ssl.CERT_NONE

    payload = json.dumps({
        "model":      "claude-sonnet-4-6",
        "max_tokens": 1500,
        "messages":   [{"role": "user", "content": prompt}],
    }).encode()

    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data    = payload,
        headers = {"Content-Type": "application/json"},
        method  = "POST",
    )

    with urllib.request.urlopen(req, timeout=60, context=ctx) as r:
        data = json.loads(r.read())

    return data["content"][0]["text"]


def _call_claude_conversation(messages: list[dict]) -> str:
    """Multi-turn conversation call."""
    import urllib.request, json, ssl

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode    = ssl.CERT_NONE

    payload = json.dumps({
        "model":      "claude-sonnet-4-6",
        "max_tokens": 800,
        "messages":   messages,
    }).encode()

    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data    = payload,
        headers = {"Content-Type": "application/json"},
        method  = "POST",
    )

    with urllib.request.urlopen(req, timeout=60, context=ctx) as r:
        data = json.loads(r.read())

    return data["content"][0]["text"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_label_col(canon_map: dict[str, str], columns: list[str]) -> str | None:
    for role in ("gene_name", "gene_id"):
        col = canon_map.get(role)
        if col and col in columns:
            return col
    return None
