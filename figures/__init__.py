"""
figures/__init__.py
-------------------
Plugin registry for visualization modules.

Every figure module must expose:
    FIGURE_ID   : str   — unique snake_case identifier, matches filename
    FIGURE_LABEL: str   — human-readable display name
    render(df, canon_map, settings) -> go.Figure

To add a new figure:
    1. Create figures/<name>.py with the three exports above.
    2. Add the module name to FIGURE_MODULES below.
    3. Done — no other file needs to change.
"""

from __future__ import annotations

import importlib
import types
from typing import Any

import pandas as pd

try:
    import plotly.graph_objects as go
    _PLOTLY_AVAILABLE = True
except ImportError:
    _PLOTLY_AVAILABLE = False
    go = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Registry — add new figure module names here only
# ---------------------------------------------------------------------------

FIGURE_MODULES: list[str] = [
    "volcano",
    "ma_plot",
    "heatmap",
    "pca",
    "histogram",
    "correlation",
    "sample_distance",
    "boxplot",
    "violin",
    "scatter",
    "gene_boxplot",
    "enrichment",
    "deg_bar",
]


# ---------------------------------------------------------------------------
# Auto-loaded registry
# ---------------------------------------------------------------------------

def _load_registry() -> dict[str, types.ModuleType]:
    registry: dict[str, types.ModuleType] = {}
    for name in FIGURE_MODULES:
        try:
            mod = importlib.import_module(f"figures.{name}")
            required = ("FIGURE_ID", "FIGURE_LABEL", "render")
            for attr in required:
                if not hasattr(mod, attr):
                    raise AttributeError(
                        f"figures/{name}.py is missing required attribute '{attr}'."
                    )
            registry[mod.FIGURE_ID] = mod  # type: ignore[attr-defined]
        except ModuleNotFoundError:
            pass  # Module not yet implemented — silently skip
    return registry


_REGISTRY: dict[str, types.ModuleType] = _load_registry()


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def available_figures() -> list[dict[str, str]]:
    """Return [{id, label}] for all registered figures."""
    return [
        {"id": mod.FIGURE_ID, "label": mod.FIGURE_LABEL}  # type: ignore[attr-defined]
        for mod in _REGISTRY.values()
    ]


def render_figure(
    figure_id: str,
    df: pd.DataFrame,
    canon_map: dict[str, str],
    settings: dict[str, Any],
) -> go.Figure:
    """
    Dispatch to the correct figure module.

    Parameters
    ----------
    figure_id:
        FIGURE_ID of the target module.
    df:
        Raw DataFrame (modules should use canon_map for column access).
    canon_map:
        {canonical_name: raw_column_name} from DetectionResult.
    settings:
        Dict of user-controlled plot settings (title, colours, etc.).

    Raises
    ------
    KeyError
        If *figure_id* is not in the registry.
    """
    if figure_id not in _REGISTRY:
        raise KeyError(
            f"No figure registered for id='{figure_id}'. "
            f"Available: {list(_REGISTRY.keys())}"
        )
    mod = _REGISTRY[figure_id]
    return mod.render(df=df, canon_map=canon_map, settings=settings)  # type: ignore[attr-defined]


def is_available(figure_id: str) -> bool:
    return figure_id in _REGISTRY
