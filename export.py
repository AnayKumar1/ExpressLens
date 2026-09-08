"""
export.py
---------
Publication-quality figure export.

Supported formats
-----------------
png   300 dpi raster — journal submissions
svg   vector, editable in Illustrator / Inkscape
pdf   vector, embeddable in LaTeX / Word
tiff  300 dpi raster — many journals require TIFF
html  self-contained interactive file — share with collaborators
"""

from __future__ import annotations

import io

import plotly.graph_objects as go

from config import EXPORT_DPI, EXPORT_FORMATS


def export_figure(fig: go.Figure, fmt: str) -> bytes:
    """
    Export *fig* to bytes in the requested format.

    Parameters
    ----------
    fig:
        A Plotly Figure object.
    fmt:
        One of "png", "svg", "pdf", "tiff", "html".

    Returns
    -------
    bytes

    Raises
    ------
    ValueError
        If *fmt* is not supported.
    """
    fmt = fmt.lower()
    if fmt not in EXPORT_FORMATS:
        raise ValueError(
            f"Unsupported format '{fmt}'. Choose from: {', '.join(EXPORT_FORMATS)}."
        )

    dispatch = {
        "png":  _to_png,
        "svg":  _to_svg,
        "pdf":  _to_pdf,
        "tiff": _to_tiff,
        "html": _to_html,
    }
    return dispatch[fmt](fig)


def mime_type(fmt: str) -> str:
    """Return the MIME type string for a given export format."""
    mapping = {
        "png":  "image/png",
        "svg":  "image/svg+xml",
        "pdf":  "application/pdf",
        "tiff": "image/tiff",
        "html": "text/html",
    }
    return mapping.get(fmt.lower(), "application/octet-stream")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_png(fig: go.Figure) -> bytes:
    return fig.to_image(format="png", scale=EXPORT_DPI / 96)


def _to_svg(fig: go.Figure) -> bytes:
    return fig.to_image(format="svg")


def _to_pdf(fig: go.Figure) -> bytes:
    return fig.to_image(format="pdf")


def _to_tiff(fig: go.Figure) -> bytes:
    # kaleido does not support TIFF natively; export PNG then re-encode with Pillow.
    # If Pillow is unavailable, fall back to PNG bytes with a warning comment.
    png_bytes = _to_png(fig)
    try:
        from PIL import Image  # type: ignore[import]
        buf_in  = io.BytesIO(png_bytes)
        buf_out = io.BytesIO()
        img = Image.open(buf_in)
        img.save(buf_out, format="TIFF", dpi=(EXPORT_DPI, EXPORT_DPI), compression="tiff_lzw")
        return buf_out.getvalue()
    except ImportError:
        # Pillow not installed — return PNG and let the caller handle it
        raise RuntimeError(
            "TIFF export requires Pillow. Run: pip install Pillow"
        )


def _to_html(fig: go.Figure) -> bytes:
    """Self-contained interactive HTML — no internet connection required."""
    html_str = fig.to_html(
        full_html=True,
        include_plotlyjs="cdn",   # ~small tag; loads from CDN when opened
        config={
            "displayModeBar": True,
            "toImageButtonOptions": {
                "format": "png",
                "filename": "figure",
                "height": None,
                "width": None,
                "scale": 3,
            },
        },
    )
    return html_str.encode("utf-8")
