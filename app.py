"""
app.py
------
RNA-seq Visualizer — Streamlit application entry point.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

import analysis
import analysis_de
import analysis_enrichment
import detector
import export
import parser
from config import APP_ICON, APP_SUBTITLE, APP_TITLE, EXPORT_FORMATS
from figures import available_figures, is_available, render_figure
from figures._gene_selector import get_all_gene_names, MAX_RENDER_GENES
from figures._base import PlotSettings

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": f"**{APP_TITLE}** — RNA-seq visualization and analysis platform.",
    }
)



EXAMPLE_DIR = Path(__file__).parent / "examples"

# ---------------------------------------------------------------------------
# Cached pipeline steps — re-run only when inputs change
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _cached_parse(file_bytes: bytes, filename: str) -> tuple[pd.DataFrame, str, str]:
    result = parser.parse_uploaded_file(io.BytesIO(file_bytes), filename)
    return result.df, result.format_label, result.delimiter


@st.cache_data(show_spinner=False)
def _cached_parse_multi(
    file_bytes_list: list[bytes],
    filenames: list[str],
) -> tuple[pd.DataFrame, str, str]:
    file_objs = [
        (io.BytesIO(b), fn)
        for b, fn in zip(file_bytes_list, filenames)
    ]
    result = parser.merge_count_files(file_objs)
    return result.df, result.format_label, result.delimiter


@st.cache_data(show_spinner=False)
def _cached_detect(df: pd.DataFrame) -> detector.DetectionResult:
    return detector.detect(df)


@st.cache_data(show_spinner=False)
def _cached_validate(
    df: pd.DataFrame, detection: detector.DetectionResult
) -> analysis.ValidationReport:
    return analysis.validate(df, detection)


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

def _init_session() -> None:
    defaults: dict[str, Any] = {
        "df":              None,
        "filename":        None,
        "detection":       None,
        "validation":      None,
        "active_figure_id": None,
        "gene_search":     "",
        "de_result":       None,
        "enrichment_run":  None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def _render_sidebar() -> dict[str, Any]:


    st.sidebar.header(" Plot Settings")

    active = st.session_state.active_figure_id

    # Always show which figure is active so user knows sidebar is correct
    if active:
        st.sidebar.info(f"Active figure: **{active.replace('_', ' ').title()}**")
    else:
        st.sidebar.caption("Click a figure button to load its settings here.")

    base = PlotSettings(
        title    = st.sidebar.text_input("Title", value=""),
        x_label  = st.sidebar.text_input("X-axis label", value=""),
        y_label  = st.sidebar.text_input("Y-axis label", value=""),
        font_size= st.sidebar.slider("Font size", 10, 24, 14),
        width    = st.sidebar.slider("Width (px)",  400, 1600, 900, step=50),
        height   = st.sidebar.slider("Height (px)", 300, 1200, 650, step=50),
        template = st.sidebar.selectbox(
            "Theme",
            ["plotly_white", "plotly", "simple_white", "ggplot2", "seaborn"],
        ),
    )
    s = base.to_dict()

    # gene selector
    df_now = st.session_state.df
    det_now = st.session_state.detection
    if df_now is not None and det_now is not None:
        st.sidebar.divider()
        st.sidebar.subheader(" Gene Selection")
        select_mode = st.sidebar.radio(
            "Selection mode",
            options=["top_var", "top_de", "top_count", "manual"],
            format_func=lambda x: {
                "top_var":   "Top variable genes",
                "top_de":    "Top DE genes (by p-value)",
                "top_count": "Top expressed genes",
                "manual":    "Manual gene list",
            }[x],
        )
        if select_mode == "manual":
            all_genes = get_all_gene_names(df_now, det_now.canonical_map())
            if all_genes:
                chosen = st.sidebar.multiselect(
                    "Select genes",
                    options=all_genes,
                    default=[],
                    placeholder="Type to search...",
                )
                s["gene_list"]   = chosen if chosen else None
                s["select_mode"] = "manual"
            else:
                st.sidebar.info("No gene name column detected.")
                s["gene_list"]   = None
                s["select_mode"] = "top_var"
        else:
            s["gene_list"]   = None
            s["select_mode"] = select_mode
            cap = MAX_RENDER_GENES if select_mode != "top_var" else 5000
            s["top_n"] = st.sidebar.slider(
                "Number of genes",
                min_value=10,
                max_value=min(cap, len(df_now)),
                value=min(50, len(df_now)),
                step=10,
            )

    # ── significance threshold (shared by several figures) ──────────────────
    if active in {"ma_plot", "heatmap", "scatter", "histogram"}:
        st.sidebar.divider()
        st.sidebar.subheader("Significance")
        s["padj_threshold"] = st.sidebar.select_slider(
            "adj. p-value threshold",
            options=[0.001, 0.01, 0.05, 0.1, 0.2],
            value=0.05,
        )

    if active in {"ma_plot", "scatter"}:
        s["top_n_labels"] = st.sidebar.slider(
            "Label top N genes", min_value=0, max_value=30, value=0, step=1,
            help="Label the most significant/extreme genes. 0 = off.",
        )

    # ── volcano ─────────────────────────────────────────────────────────────
    if active == "volcano":
        st.sidebar.divider()
        st.sidebar.subheader("Significance")
        s["padj_threshold"] = st.sidebar.select_slider(
            "adj. p-value threshold",
            options=[0.001, 0.01, 0.05, 0.1, 0.2],
            value=0.05,
        )
        s["fc_threshold"] = st.sidebar.slider(
            "|log₂FC| threshold", 0.0, 4.0, 0.0, step=0.25,
            help="Set to 0 to colour all significant genes regardless of fold change. "
                 "Increase to only highlight genes with large effects.",
        )
        st.sidebar.caption(
            "Genes are coloured if they pass BOTH thresholds. "
            "Set |log₂FC| to 0 to use p-value only."
        )
        st.sidebar.divider()
        st.sidebar.subheader("Gene Labels")
        s["top_n_labels"] = st.sidebar.slider(
            "Label top N genes", min_value=0, max_value=30, value=0, step=1,
            help="Automatically label the most significant up and downregulated genes. Set to 0 to disable.",
        )
        st.sidebar.divider()
        st.sidebar.subheader("Colours")
        s["color_up"]   = st.sidebar.color_picker("Up-regulated",    "#d6604d")
        s["color_down"] = st.sidebar.color_picker("Down-regulated",  "#2166ac")
        s["color_ns"]   = st.sidebar.color_picker("Not significant", "#bababa")

    # ── histogram ───────────────────────────────────────────────────────────
    if active == "histogram":
        st.sidebar.divider()
        st.sidebar.subheader("Histogram")
        s["n_bins"] = st.sidebar.slider("Number of bins", 10, 150, 60, step=5)
        s["mode"]   = st.sidebar.radio(
            "Show panels",
            ["both", "fc", "pvalue"],
            format_func=lambda x: {
                "both": "Both", "fc": "Fold Change only", "pvalue": "P-value only"
            }[x],
        )

    # ── PCA ─────────────────────────────────────────────────────────────────
    if active == "pca":
        st.sidebar.divider()
        st.sidebar.subheader("PCA")
        s["scale_features"] = st.sidebar.checkbox("Scale features (recommended)", True)

    # ── correlation / sample distance ────────────────────────────────────────
    if active in {"correlation", "sample_distance"}:
        st.sidebar.divider()
        st.sidebar.subheader("Clustering")
        s["colorscale"] = st.sidebar.selectbox(
            "Colour scale", ["RdBu", "Blues_r", "Viridis", "RdYlBu", "Greens_r"]
        )
    if active == "correlation":
        s["corr_method"] = st.sidebar.selectbox(
            "Correlation method", ["pearson", "spearman", "kendall"]
        )
    if active == "sample_distance":
        s["log_transform"] = st.sidebar.checkbox("Log₂ transform before distance", True)

    # ── boxplot / violin ────────────────────────────────────────────────────
    if active in {"boxplot", "violin", "scatter"}:
        st.sidebar.divider()
        st.sidebar.subheader("Expression")
        s["log_transform"] = st.sidebar.checkbox("Log₂ transform (recommended)", True)

    if active in {"boxplot", "violin"}:
        # Gene selector — switches between per-gene and per-sample mode
        df_now  = st.session_state.df
        det_now = st.session_state.detection
        de_res  = st.session_state.de_result
        if df_now is not None and det_now is not None:
            de_df     = de_res.results_df if (de_res and de_res.succeeded) else df_now
            all_genes = get_all_gene_names(de_df, det_now.canonical_map())
            if all_genes:
                s["selected_gene"] = st.sidebar.selectbox(
                    "Gene (optional)",
                    options=[""] + all_genes,
                    format_func=lambda x: "— All samples (QC mode) —" if x == "" else x,
                    help="Select a gene to plot its expression per condition. Leave blank for QC view.",
                )
            else:
                s["selected_gene"] = ""

        s["show_points"] = st.sidebar.radio(
            "Individual points",
            ["all", "outliers", "none"],
            format_func=lambda x: {
                "outliers": "Outliers only", "all": "All points", "none": "None"
            }[x],
        )

    if active == "violin":
        s["show_box"] = st.sidebar.checkbox("Show inner box plot", True)

    # ── scatter ─────────────────────────────────────────────────────────────
    if active == "scatter":
        st.sidebar.divider()
        st.sidebar.subheader("Columns")
        df: pd.DataFrame | None = st.session_state.df
        if df is not None:
            num_cols = df.select_dtypes(include="number").columns.tolist()
            if len(num_cols) >= 2:
                s["x_column"] = st.sidebar.selectbox("X axis column", num_cols, index=0)
                s["y_column"] = st.sidebar.selectbox(
                    "Y axis column", num_cols,
                    index=min(1, len(num_cols) - 1),
                )
        s["identity_line"] = st.sidebar.checkbox("Show identity line (y = x)", True)


    if active == "deg_bar":
        st.sidebar.divider()
        st.sidebar.subheader("Tier 1 — Significance")
        s["padj_threshold"] = st.sidebar.select_slider(
            "adj. p-value threshold",
            options=[0.001, 0.01, 0.05, 0.1, 0.2],
            value=0.05,
        )
        st.sidebar.caption("All genes with padj below this threshold.")
        st.sidebar.divider()
        st.sidebar.subheader("Tier 2 — Effect Size")
        s["lfc_threshold"] = st.sidebar.slider(
            "|log₂FC| threshold", 0.0, 4.0, 1.0, step=0.25,
            help="Subset of significant genes also passing this fold-change cutoff.",
        )
        st.sidebar.caption("Significant genes that also have a large fold change.")
        st.sidebar.divider()
        st.sidebar.subheader("Colours")
        s["color_up"]   = st.sidebar.color_picker("Upregulated",   "#d6604d")
        s["color_down"] = st.sidebar.color_picker("Downregulated", "#2166ac")

    if active == "enrichment":
        st.sidebar.divider()
        st.sidebar.subheader("Enrichment Chart")
        s["top_n"] = st.sidebar.slider(
            "Terms per database", min_value=5, max_value=30, value=15, step=1,
        )

    if active == "gene_boxplot":
        st.sidebar.divider()
        st.sidebar.subheader("Gene")
        df_now  = st.session_state.df
        det_now = st.session_state.detection
        de_res  = st.session_state.de_result
        if df_now is not None and det_now is not None:
            de_df     = de_res.results_df if (de_res and de_res.succeeded) else df_now
            all_genes = get_all_gene_names(de_df, det_now.canonical_map())
            if all_genes:
                s["selected_gene"] = st.sidebar.selectbox(
                    "Select gene",
                    options=[""] + all_genes,
                    format_func=lambda x: "— choose a gene —" if x == "" else x,
                )
            else:
                s["selected_gene"] = st.sidebar.text_input("Gene name / ID", value="")
        st.sidebar.divider()
        st.sidebar.subheader("Statistics")
        s["stat_test"] = st.sidebar.radio(
            "Significance test",
            options=["wilcoxon", "ttest"],
            format_func=lambda x: {
                "wilcoxon": "Wilcoxon (non-parametric)",
                "ttest":    "Welch t-test",
            }[x],
        )
        s["show_points"] = st.sidebar.checkbox("Show individual points", value=True)
        st.sidebar.divider()
        st.sidebar.subheader("Colours")
        s["color_palette"] = [
            st.sidebar.color_picker("Control colour",   "#4393c3"),
            st.sidebar.color_picker("Treatment colour", "#d6604d"),
        ]

    if active == "heatmap":
        st.sidebar.divider()
        st.sidebar.subheader("Heatmap")
        s["colorscale"] = st.sidebar.selectbox(
            "Colour scale", ["RdBu_r", "Viridis", "Plasma", "RdYlBu_r", "PiYG"]
        )
        s["cluster_cols"] = st.sidebar.checkbox(
            "Cluster columns (samples)", value=False,
            help="Off keeps condition groups in order; on clusters by similarity",
        )
        st.sidebar.divider()
        st.sidebar.subheader("Sample Selection & Order")
        df_now  = st.session_state.df
        det_now = st.session_state.detection
        de_res  = st.session_state.de_result
        if df_now is not None and det_now is not None:
            active_df = de_res.results_df if (de_res and de_res.succeeded) else df_now
            annotation_raw = set(det_now.canonical_map().values())
            from figures._gene_selector import _is_de_stat_col
            all_samples = [
                c for c in active_df.select_dtypes(include="number").columns
                if c not in annotation_raw and not _is_de_stat_col(c)
            ]
            if all_samples:
                # Initialise order in session state if not set
                if "heatmap_sample_order" not in st.session_state:
                    st.session_state["heatmap_sample_order"] = list(all_samples)
                if "heatmap_sample_visible" not in st.session_state:
                    st.session_state["heatmap_sample_visible"] = {smp: True for smp in all_samples}

                # Sync new samples
                for smp in all_samples:
                    if smp not in st.session_state["heatmap_sample_visible"]:
                        st.session_state["heatmap_sample_visible"][smp] = True
                    if smp not in st.session_state["heatmap_sample_order"]:
                        st.session_state["heatmap_sample_order"].append(smp)

                order = [smp for smp in st.session_state["heatmap_sample_order"] if smp in all_samples]

                # Quick sort buttons
                qc1, qc2 = st.sidebar.columns(2)
                if qc1.button("A -> Z", key="sort_az", use_container_width=True):
                    st.session_state["heatmap_sample_order"] = sorted(all_samples)
                    st.session_state["heatmap_sample_visible"] = {smp: True for smp in all_samples}
                    st.rerun()
                if qc2.button("Reset", key="sort_reset", use_container_width=True):
                    st.session_state["heatmap_sample_order"] = list(all_samples)
                    st.session_state["heatmap_sample_visible"] = {smp: True for smp in all_samples}
                    st.rerun()

                st.sidebar.caption("^ = move left in heatmap  |  v = move right  |  check = show/hide")

                # Render buttons — operate on session state directly
                for i_s, smp in enumerate(order):
                    vis = st.session_state["heatmap_sample_visible"].get(smp, True)
                    c_up, c_dn, c_chk, c_lbl = st.sidebar.columns([0.12, 0.12, 0.12, 0.64])

                    if c_up.button("^", key=f"up_{smp}", disabled=(i_s == 0), use_container_width=True):
                        new_order = list(order)
                        new_order[i_s], new_order[i_s-1] = new_order[i_s-1], new_order[i_s]
                        st.session_state["heatmap_sample_order"] = new_order
                        st.rerun()

                    if c_dn.button("v", key=f"dn_{smp}", disabled=(i_s == len(order)-1), use_container_width=True):
                        new_order = list(order)
                        new_order[i_s], new_order[i_s+1] = new_order[i_s+1], new_order[i_s]
                        st.session_state["heatmap_sample_order"] = new_order
                        st.rerun()

                    new_vis = c_chk.checkbox("", value=vis, key=f"chk_{smp}", label_visibility="collapsed")
                    if new_vis != vis:
                        st.session_state["heatmap_sample_visible"][smp] = new_vis
                        st.rerun()

                    style = "" if vis else "color:grey;text-decoration:line-through;"
                    c_lbl.markdown(
                        f'<span style="font-size:0.8rem;{style}">{i_s+1}. {smp}</span>',
                        unsafe_allow_html=True
                    )

                # Build final order from current session state (after any button press)
                current_order = [smp for smp in st.session_state["heatmap_sample_order"] if smp in all_samples]
                final_order = [
                    smp for smp in current_order
                    if st.session_state["heatmap_sample_visible"].get(smp, True)
                ]
                s["selected_samples"] = final_order if final_order else all_samples



    return s


# ---------------------------------------------------------------------------
# Section: upload / example loader
# ---------------------------------------------------------------------------

def _section_upload() -> None:
    st.header(" Upload Dataset")

    tab_upload, tab_multi, tab_example = st.tabs([
        "Upload one file", "Upload multiple files", "Load example dataset"
    ])

    # ── single file upload ───────────────────────────────────────────────────
    with tab_upload:
        uploaded = st.file_uploader(
            "Choose a file",
            type=["csv", "tsv", "txt", "xlsx", "xls", "gz"],
            help="Columns are detected automatically — no renaming required. Supports .gz compressed files.",
        )
        if uploaded and st.session_state.filename != uploaded.name:
            _load_file(uploaded.getvalue(), uploaded.name)

    # ── multi-file upload ────────────────────────────────────────────────────
    with tab_multi:
        st.markdown(
            "Upload multiple count matrix files (e.g. one per sample or batch). "
            "They will be merged into one combined matrix matched on gene IDs."
        )
        uploaded_multi = st.file_uploader(
            "Choose files (select all at once or one by one)",
            type=["csv", "tsv", "txt", "xlsx", "xls", "gz"],
            accept_multiple_files=True,
            help="Each file should have gene IDs in the first column and sample counts in the remaining columns.",
            key="multi_uploader",
        )
        if uploaded_multi:
            filenames  = [f.name for f in uploaded_multi]
            cache_key  = "_".join(sorted(filenames))
            if st.session_state.get("filename") != f"merged:{cache_key}":
                if st.button(
                    f"Run Merge {len(uploaded_multi)} files",
                    type="primary",
                    use_container_width=True,
                ):
                    with st.spinner(f"Merging {len(uploaded_multi)} files…"):
                        try:
                            file_bytes_list = [f.getvalue() for f in uploaded_multi]
                            df, fmt, delim  = _cached_parse_multi(file_bytes_list, filenames)
                            detection  = _cached_detect(df)
                            validation = _cached_validate(df, detection)
                            st.session_state.df               = df
                            st.session_state.filename         = f"merged:{cache_key}"
                            st.session_state.detection        = detection
                            st.session_state.validation       = validation
                            st.session_state.active_figure_id = None
                            st.session_state.gene_search      = ""
                            st.session_state.de_result        = None
                            st.session_state.enrichment_run   = None
                            st.session_state.pop("heatmap_sample_order",   None)
                            st.session_state.pop("heatmap_sample_visible", None)
                            st.success(
                                f" Merged {len(uploaded_multi)} files — "
                                f"{len(df):,} genes × {len(df.columns)} columns"
                            )
                            st.rerun()
                        except ValueError as exc:
                            st.error(f"Could not merge files: {exc}")
            else:
                st.success(
                    f" {len(uploaded_multi)} files merged — "
                    f"{len(st.session_state.df):,} genes × {len(st.session_state.df.columns)} columns"
                )

    # ── example datasets ─────────────────────────────────────────────────────
    with tab_example:
        examples = {
            "DESeq2 results (1 000 genes, 6 samples)": "deseq2_example.csv",
            "Expression matrix — VST normalised (1 000 genes, 6 samples)": "expression_matrix.csv",
            "edgeR results — different column names (auto-detection demo)": "edger_example.tsv",
        }
        choice = st.selectbox("Choose an example", ["— select —"] + list(examples.keys()))
        if st.button("Load example", disabled=(choice == "— select —")):
            fname = examples[choice]
            fpath = EXAMPLE_DIR / fname
            if fpath.exists():
                _load_file(fpath.read_bytes(), fname)
            else:
                st.warning(
                    f"Example file not found. Run `python examples/generate_examples.py` first."
                )


def _load_file(file_bytes: bytes, filename: str) -> None:
    with st.spinner(f"Reading {filename}…"):
        try:
            df, fmt, delim = _cached_parse(file_bytes, filename)
        except ValueError as exc:
            st.error(f"Could not read file: {exc}")
            return

        detection  = _cached_detect(df)
        validation = _cached_validate(df, detection)

    st.session_state.df               = df
    st.session_state.filename         = filename
    st.session_state.detection        = detection
    st.session_state.validation       = validation
    st.session_state.active_figure_id = None
    st.session_state.gene_search      = ""
    st.session_state.de_result        = None
    st.session_state.enrichment_run   = None
    st.session_state.pop("heatmap_sample_order",   None)
    st.session_state.pop("heatmap_sample_visible", None)
    st.session_state.pop("pinned_labels", None)
    st.session_state.pop("col_overrides", None)

    # Detect specific sub-format for user feedback
    from parser import _is_featurecounts, _is_salmon_kallisto
    fmt_detail = fmt
    if _is_featurecounts(df):
        fmt_detail = "featureCounts"
    elif _is_salmon_kallisto(df):
        fmt_detail = "Salmon/Kallisto"

    st.success(
        f" Loaded **{filename}** ({fmt_detail}) — "
        f"{len(df):,} rows × {len(df.columns)} columns"
    )


# ---------------------------------------------------------------------------
# Section: dataset preview
# ---------------------------------------------------------------------------

def _section_preview(df: pd.DataFrame) -> None:
    with st.expander(" Dataset Preview", expanded=True):
        st.dataframe(df.head(20), use_container_width=True)
        s = analysis.summarise(df)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows",            f"{s.n_rows:,}")
        c2.metric("Columns",         s.n_cols)
        c3.metric("Missing values",  f"{s.missing_fraction:.1%}")
        c4.metric("Duplicate rows",  s.duplicate_rows)


# ---------------------------------------------------------------------------
# Section: detection info
# ---------------------------------------------------------------------------

def _section_detection(det: detector.DetectionResult) -> None:
    with st.expander(" Detected Dataset Information", expanded=True):
        st.subheader(f"Dataset type: **{det.dataset_type}**")
        rows = [
            {
                "Original column": m.raw_name,
                "Mapped to":       m.canonical if m.method != "unmatched" else "—",
                "Confidence":      f"{m.confidence:.0%}" if m.confidence > 0 else "—",
                "Method":          m.method,
            }
            for m in det.column_mappings
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Column override — let user fix wrong mappings
        st.divider()
        st.caption("Override column assignments if the auto-detection is wrong:")

        all_cols = ["(auto)"] + list(det.source_df.columns if hasattr(det, "source_df") else [])

        # Get df from session state for column list
        _df_cols = ["(auto)"]
        if st.session_state.get("df") is not None:
            _df_cols = ["(auto)"] + list(st.session_state.df.columns)

        _ov = st.session_state.get("col_overrides", {})

        ov_col1, ov_col2 = st.columns(2)
        with ov_col1:
            _ov["gene_name"] = st.selectbox(
                "Gene name column",
                options=_df_cols,
                index=_df_cols.index(_ov.get("gene_name", "(auto)")) if _ov.get("gene_name") in _df_cols else 0,
                key="ov_gene_name",
            )
            _ov["log2fc"] = st.selectbox(
                "log2 Fold Change column",
                options=_df_cols,
                index=_df_cols.index(_ov.get("log2fc", "(auto)")) if _ov.get("log2fc") in _df_cols else 0,
                key="ov_log2fc",
            )
        with ov_col2:
            _ov["gene_id"] = st.selectbox(
                "Gene ID column",
                options=_df_cols,
                index=_df_cols.index(_ov.get("gene_id", "(auto)")) if _ov.get("gene_id") in _df_cols else 0,
                key="ov_gene_id",
            )
            _ov["adjusted_p"] = st.selectbox(
                "Adjusted p-value column",
                options=_df_cols,
                index=_df_cols.index(_ov.get("adjusted_p", "(auto)")) if _ov.get("adjusted_p") in _df_cols else 0,
                key="ov_adjusted_p",
            )

        # Store overrides
        st.session_state["col_overrides"] = {k: v for k, v in _ov.items() if v != "(auto)"}



# ---------------------------------------------------------------------------
# Section: validation
# ---------------------------------------------------------------------------

def _section_validation(val: analysis.ValidationReport) -> None:
    with st.expander(" Data Validation", expanded=not val.is_valid):
        for e in val.errors:   st.error(e)
        for w in val.warnings: st.warning(w)
        for i in val.info:     st.info(i)
        if val.is_valid and not val.warnings and not val.info:
            st.success("No issues detected.")


# ---------------------------------------------------------------------------
# Section: figure picker + render
# ---------------------------------------------------------------------------

def _section_de_analysis(
    df: pd.DataFrame,
    det: detector.DetectionResult,
) -> None:
    """DE analysis section — shown only for Raw Count datasets."""
    st.header(" Differential Expression Analysis")
    st.info(
        "Raw count matrix detected. Run PyDESeq2 below to calculate log₂ fold changes, "
        "p-values, and adjusted p-values. Results will feed directly into all DE figures."
    )

    canon_map  = det.canonical_map()
    annotation = set(canon_map.values())
    from figures._gene_selector import _is_de_stat_col
    sample_cols = [
        c for c in df.select_dtypes(include="number").columns
        if c not in annotation and not _is_de_stat_col(c)
    ]

    if not sample_cols:
        st.error(
            "No numeric sample columns detected. "
            "Make sure your file has count columns (one per sample)."
        )
        return

    # ── Auto-infer conditions ─────────────────────────────────────────────
    auto_groups = analysis_de.infer_conditions_from_columns(sample_cols)

    # Always put Control as ref and Treatment as test regardless of detection order
    # If inference found specific names (e.g. "Control", "Treatment"), use those
    # but always ensure Control/WT is reference and KO/Treatment is test
    _inferred_keys = list(auto_groups.keys())
    _control_key   = next(
        (k for k in _inferred_keys if k == "Control"),
        _inferred_keys[0] if _inferred_keys else "Control"
    )
    _treatment_key = next(
        (k for k in _inferred_keys if k == "Treatment"),
        _inferred_keys[1] if len(_inferred_keys) > 1 else "Treatment"
    )

    with st.expander(" Condition Setup", expanded=True):
        st.markdown(
            "Assign each sample to a condition. "
            "The tool has made a best guess based on sample names — adjust if needed."
        )

        # Build a per-sample condition assignment UI
        condition_assignments: dict[str, str] = {}

        # Sample exclusion — let user remove samples before DESeq2
        st.markdown("**Exclude samples (optional):**")
        excluded = st.multiselect(
            "Remove these samples from the analysis",
            options=sample_cols,
            default=[],
            help="Excluded samples won't be used in DESeq2. Useful for outliers or samples you want to ignore.",
            key="deseq_exclude_samples",
        )
        if excluded:
            sample_cols = [s for s in sample_cols if s not in excluded]
            st.info(f"Using {len(sample_cols)} samples (excluded: {', '.join(excluded)})")

        if len(sample_cols) < 2:
            st.error("Need at least 2 samples to run DESeq2.")
            return

        st.divider()
        # Let user define condition names — Control always on left as reference
        col1, col2 = st.columns(2)
        with col1:
            ref_cond = st.text_input(
                "Reference condition name (control / WT)",
                value=_control_key,
            )
        with col2:
            test_cond = st.text_input(
                "Test condition name (treatment / KO)",
                value=_treatment_key,
            )


        st.divider()
        import re as _re

        analysis_mode = st.radio(
            "Analysis type",
            options=["standard", "paired", "timeseries"],
            format_func=lambda x: {
                "standard":   "Standard  (~ condition)",
                "paired":     "Paired / Batch corrected  (~ batch + condition)",
                "timeseries": "Time series / Repeated measures  (~ subject + condition)",
            }[x],
            horizontal=True,
        )

        batch_assignments:   dict[str, str] = {}
        subject_assignments: dict[str, str] = {}

        def _auto_num(col, prefix):
            m = _re.search(r"(round|rep|batch|run|day|week|month|hour|t)[\s_-]?(\d+)", col.lower())
            if m: return f"{prefix}{m.group(2)}"
            m2 = _re.search(r"_(\d+)$", col)
            if m2: return f"{prefix}{m2.group(1)}"
            return f"{prefix}1"

        if analysis_mode == "paired":
            st.info("Assigns batch covariate to each sample. DESeq2 design: **~ batch + condition**")
            st.markdown("**Assign samples to batches:**")
            bcols = st.columns(min(4, len(sample_cols)))
            for i, s in enumerate(sample_cols):
                val = bcols[i % len(bcols)].text_input(s, value=_auto_num(s, "batch"), key=f"batch_{s}")
                batch_assignments[s] = val
            ub = sorted(set(batch_assignments.values()))
            st.caption(f"Batches: {', '.join(ub)}")
            if len(ub) < 2:
                st.warning("Need at least 2 different batch labels.")

        elif analysis_mode == "timeseries":
            st.info(
                "For the same patient/animal measured at multiple timepoints. "
                "DESeq2 design: **~ subject + condition**  "
                "Blocks individual variation, tests timepoint effect."
            )
            st.markdown("**Assign samples to subjects (patient / animal ID):**")
            scols = st.columns(min(4, len(sample_cols)))
            for i, s in enumerate(sample_cols):
                default = s.split("_")[0] if "_" in s else s[:6]
                val = scols[i % len(scols)].text_input(s, value=default, key=f"subj_{s}")
                subject_assignments[s] = val
            us = sorted(set(subject_assignments.values()))
            st.caption(f"Subjects: {', '.join(us)}")
            if len(us) < 2:
                st.warning("Need at least 2 different subjects for repeated measures.")
            st.info("Assign timepoints as conditions below (e.g. Reference = Day0, Test = Day14).")

        st.divider()
        st.markdown("**Assign samples to conditions:**")
        st.markdown("**Assign samples to conditions:**")
        cols_per_row = min(4, len(sample_cols))
        rows = [sample_cols[i:i+cols_per_row] for i in range(0, len(sample_cols), cols_per_row)]

        for row in rows:
            ui_cols = st.columns(len(row))
            for ui_col, sample in zip(ui_cols, row):
                # Auto-detect default
                # Default: map inferred Control group -> ref_cond, Treatment -> test_cond
                default_cond = ref_cond
                for grp, members in auto_groups.items():
                    if sample in members:
                        if grp == "Control":
                            default_cond = ref_cond
                        elif grp == "Treatment":
                            default_cond = test_cond
                        elif grp == _control_key:
                            default_cond = ref_cond
                        else:
                            default_cond = test_cond
                        break

                chosen = ui_col.selectbox(
                    sample,
                    options=[ref_cond, test_cond],
                    index=0 if default_cond == ref_cond else 1,
                    key=f"cond_{sample}",
                )
                condition_assignments[sample] = chosen

        # Advanced settings
        with st.expander("Advanced settings"):
            adv1, adv2, adv3 = st.columns(3)
            min_count  = adv1.number_input("Min total count filter", min_value=0, value=10, step=1)
            alpha      = adv2.number_input("Significance threshold (α)", min_value=0.001,
                                           max_value=0.2, value=0.05, step=0.001, format="%.3f")
            lfc_thresh = adv3.number_input("|log₂FC| threshold", min_value=0.0,
                                           max_value=4.0, value=0.0, step=0.25)

    # ── Run button ────────────────────────────────────────────────────────
    n_ref  = sum(1 for c in condition_assignments.values() if c == ref_cond)
    n_test = sum(1 for c in condition_assignments.values() if c == test_cond)
    st.markdown(
        f"**{n_ref}** {ref_cond} samples · **{n_test}** {test_cond} samples"
    )

    if st.button("Run Run DESeq2 Analysis", type="primary", use_container_width=True):
        conditions = [
            analysis_de.DECondition(sample_name=s, condition=c)
            for s, c in condition_assignments.items()
        ]
        de_settings = analysis_de.DESettings(
            reference_condition = ref_cond,
            test_condition      = test_cond,
            min_count           = int(min_count),
            alpha               = float(alpha),
            lfc_threshold       = float(lfc_thresh),
            analysis_type       = analysis_mode,
            batch_factor        = batch_assignments if (analysis_mode == "paired" and len(set(batch_assignments.values())) >= 2) else None,
            subject_factor      = subject_assignments if (analysis_mode == "timeseries" and len(set(subject_assignments.values())) >= 2) else None,
        )

        with st.spinner(
            f"Running DESeq2: {test_cond} vs {ref_cond} "
            f"({len(sample_cols)} samples, may take 30–60s for large datasets)…"
        ):
            result = analysis_de.run_deseq2(df, canon_map, conditions, de_settings)

        st.session_state.de_result = result

    # ── Show results ──────────────────────────────────────────────────────
    de_res: analysis_de.DEResult | None = st.session_state.de_result
    if de_res is None:
        return

    if not de_res.succeeded:
        st.error(f"DESeq2 failed: {de_res.error}")
        return

    for w in de_res.warnings:
        st.warning(w)

    s = de_res.summary
    st.success(
        f" DESeq2 complete — **{s['n_genes_tested']:,}** genes tested · "
        f"**{s['n_significant']:,}** significant (padj < {s['alpha']}) · "
        f"**{s['n_up']:,}** up · **{s['n_down']:,}** down"
    )

    with st.expander(" DE Results Preview", expanded=False):
        display_cols = [c for c in [
            "Gene_name", "Gene_ID_deseq2", "Gene_type",
            "baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj"
        ] if c in de_res.results_df.columns]
        st.dataframe(de_res.results_df[display_cols].head(50), use_container_width=True)

        csv = de_res.results_df[display_cols].to_csv(index=False).encode()
        st.download_button(
            " Download full DE results CSV",
            data      = csv,
            file_name = f"deseq2_{test_cond}_vs_{ref_cond}.csv",
            mime      = "text/csv",
        )

    st.divider()
    st.markdown(" **DE figures are now unlocked below** — scroll down to explore.")


def _section_enrichment(
    df: pd.DataFrame,
    det: detector.DetectionResult,
) -> None:
    """GO and KEGG enrichment section — shown after DE results are available."""
    st.header(" GO & KEGG Enrichment")

    de_res = st.session_state.de_result
    canon_map = det.canonical_map()

    # Work out which df to use — DE results if available, else raw
    if de_res and de_res.succeeded:
        active_df = de_res.results_df
    else:
        active_df = df

    # ── Settings ──────────────────────────────────────────────────────────
    with st.expander(" Enrichment Settings", expanded=True):
        col1, col2, col3 = st.columns(3)

        direction = col1.radio(
            "Gene direction",
            options=["both", "up", "down"],
            format_func=lambda x: {
                "both": "All significant", "up": "Upregulated only", "down": "Downregulated only"
            }[x],
        )
        padj_thresh = col2.select_slider(
            "adj. p-value cutoff",
            options=[0.001, 0.01, 0.05, 0.1, 0.2],
            value=0.05,
        )
        lfc_thresh = col3.slider(
            "|log₂FC| cutoff", 0.0, 4.0, 0.0, step=0.25,
            help="0 = no fold change filter",
        )

        # Database selection
        st.markdown("**Databases to query:**")
        db_cols = st.columns(4)
        databases = []
        db_options = [
            "GO Biological Process",
            "GO Molecular Function",
            "GO Cellular Component",
            "KEGG Pathways",
        ]
        defaults = [True, False, False, True]
        for i, (db, default) in enumerate(zip(db_options, defaults)):
            if db_cols[i].checkbox(db, value=default, key=f"db_{i}"):
                databases.append(db)

        # Organism
        organism = st.radio(
            "Organism",
            options=["mouse", "human"],
            format_func=lambda x: "Mouse (Mus musculus)" if x == "mouse" else "Human (Homo sapiens)",
            horizontal=True,
        )

    # ── Gene list preview ─────────────────────────────────────────────────
    gene_list = analysis_enrichment.get_significant_genes(
        active_df, canon_map,
        padj_threshold=padj_thresh,
        lfc_threshold=lfc_thresh,
        direction=direction,
    )

    # Auto-detect organism if not manually set
    auto_org = analysis_enrichment.detect_organism(gene_list)
    if auto_org != organism:
        st.info(f" Gene names look like **{auto_org}** — make sure the organism is set correctly.")

    if gene_list:
        st.success(f"**{len(gene_list)}** genes selected for enrichment")
        with st.expander("Preview gene list"):
            st.write(", ".join(gene_list[:50]) + (f"... (+{len(gene_list)-50} more)" if len(gene_list) > 50 else ""))
    else:
        st.warning(
            "No significant genes found with current settings. "
            "Try relaxing the p-value threshold, or run DESeq2 first."
        )

    if not databases:
        st.warning("Select at least one database above.")

    # ── Run button ────────────────────────────────────────────────────────
    can_run = bool(gene_list) and bool(databases)
    if st.button(
        "Run Run GO & KEGG Enrichment",
        type="primary",
        disabled=not can_run,
        use_container_width=True,
    ):
        with st.spinner(
            f"Querying Enrichr for {len(gene_list)} genes across {len(databases)} database(s)… "
            "(requires internet connection)"
        ):
            run = analysis_enrichment.run_enrichment(
                gene_list   = gene_list,
                databases   = databases,
                organism    = organism,
                top_n       = 20,
                p_threshold = padj_thresh,
            )
        st.session_state.enrichment_run = run
        if run.error:
            st.error(f"Enrichment failed: {run.error}")
        else:
            st.rerun()

    # ── Show results ──────────────────────────────────────────────────────
    enr_run = st.session_state.enrichment_run
    if enr_run is None:
        return

    if enr_run.error:
        st.error(enr_run.error)
        return

    for w in enr_run.warnings:
        st.warning(w)

    n_sig_dbs = sum(1 for r in enr_run.results.values() if r.succeeded)
    if n_sig_dbs == 0:
        st.error("No enrichment results found.")
        # Show the actual errors from each database
        for db, res in enr_run.results.items():
            if res.error:
                st.warning(f"**{db}**: {res.error}")
        st.info(
            f"**{len(enr_run.gene_list)} genes submitted.** "
            f"First 10: {', '.join(enr_run.gene_list[:10])}"
        )
        st.markdown("""
**Common fixes:**
- Check your internet connection (Enrichr is a web API)
- Try raising the adj. p-value cutoff to 0.2 to get more genes
- Make sure organism is set to Mouse for mouse data
- Wait a minute and try again if Enrichr is down
        """)
        return

    st.success(f" Enrichment complete — significant terms found in {n_sig_dbs} database(s)")

    st.success(f" Enrichment complete — significant terms found in {n_sig_dbs} database(s)")

    # Show results table per database
    for db_label, result in enr_run.results.items():
        if not result.succeeded:
            if result.error:
                st.warning(f"{db_label}: {result.error}")
            continue

        with st.expander(f" {db_label} ({len(result.results_df)} significant terms)", expanded=True):
            display_cols = [c for c in [
                "Term", "Overlap", "Fold Enrichment", "Adjusted P-value", "P-value",
                "Combined Score", "Genes"
            ] if c in result.top_df.columns]
            top_display = result.top_df[display_cols].copy()
            # Sort by Fold Enrichment descending (most enriched first)
            # padj used as filter already — rank by effect size
            if "Fold Enrichment" in top_display.columns:
                top_display = top_display.sort_values("Fold Enrichment", ascending=False)
            elif "Adjusted P-value" in top_display.columns:
                top_display = top_display.sort_values("Adjusted P-value", ascending=True)
            top_display.insert(0, "Rank", range(1, len(top_display) + 1))
            st.dataframe(top_display, use_container_width=True, hide_index=True)

            csv = result.results_df[display_cols].to_csv(index=False).encode()
            st.download_button(
                f" Download {db_label} results",
                data      = csv,
                file_name = f"enrichment_{db_label.replace(' ', '_').lower()}.csv",
                mime      = "text/csv",
                key       = f"dl_{db_label}",
            )

    st.divider()
    st.markdown(" **Click 'GO & KEGG Enrichment' figure below** to see the bar chart.")


def _section_data_explorer(
    df: pd.DataFrame,
    det: detector.DetectionResult,
) -> None:
    """
    Interactive data explorer — sort, filter, and graph any data.
    Works on raw counts, normalised matrices, or DE results.
    """
    st.header(" Data Explorer")
    st.caption("Sort and filter your data, then visualise any selection as a bar chart, line plot, or table.")

    canon_map = det.canonical_map()
    gene_col  = canon_map.get("gene_name") or canon_map.get("gene_id")

    from figures._gene_selector import _is_de_stat_col
    annotation_raw = set(canon_map.values())
    sample_cols = [
        c for c in df.select_dtypes(include="number").columns
        if c not in annotation_raw and not _is_de_stat_col(c)
    ]

    if not sample_cols:
        st.warning("No numeric sample columns found.")
        return

    # ── Sort & Filter controls ────────────────────────────────────────────
    with st.expander(" Sort & Filter", expanded=True):
        ctrl1, ctrl2, ctrl3 = st.columns(3)

        sort_by = ctrl1.selectbox(
            "Sort genes by",
            options=[
                "Mean expression",
                "Variance (most variable)",
                "Total count",
                "Max expression",
                "Gene name (A->Z)",
                "Specific sample",
            ] + (["log2FC", "Adjusted p-value"] if canon_map.get("log2fc") else []),
        )

        if sort_by == "Specific sample":
            sort_sample = ctrl2.selectbox("Which sample", options=sample_cols)
        else:
            sort_sample = None

        sort_dir = ctrl2.radio("Order", ["Descending", "Ascending"], horizontal=True)
        ascending = sort_dir == "Ascending"

        top_n = ctrl3.slider("Show top N genes", min_value=5, max_value=200, value=20, step=5)

        # Gene type filter if available
        type_filter = None
        if "Gene_type" in df.columns:
            all_types  = sorted(df["Gene_type"].dropna().unique().tolist())
            type_filter = st.multiselect(
                "Filter by gene type",
                options=all_types,
                default=[],
                placeholder="All types (leave blank)",
            )

        # Search filter
        search = st.text_input(
            "Search genes",
            placeholder="e.g. Bmp, Il, Cyp — filters gene names containing this text",
        )

        # Log transform toggle
        log_transform = st.checkbox("Log₂ transform values for display", value=True)

    # ── Apply sorting and filtering ───────────────────────────────────────
    work = df.copy()

    # Gene type filter
    if type_filter and "Gene_type" in work.columns:
        work = work[work["Gene_type"].isin(type_filter)]

    # Search filter
    if search.strip() and gene_col and gene_col in work.columns:
        work = work[
            work[gene_col].astype(str).str.lower().str.contains(
                search.strip().lower(), regex=False
            )
        ]

    if work.empty:
        st.warning("No genes match the current filters.")
        return

    # Compute sort key
    import numpy as np
    numeric = work[sample_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    if sort_by == "Mean expression":
        sort_vals = numeric.mean(axis=1)
    elif sort_by == "Variance (most variable)":
        sort_vals = numeric.var(axis=1)
    elif sort_by == "Total count":
        sort_vals = numeric.sum(axis=1)
    elif sort_by == "Max expression":
        sort_vals = numeric.max(axis=1)
    elif sort_by == "Gene name (A->Z)":
        if gene_col and gene_col in work.columns:
            sort_vals = work[gene_col].astype(str)
        else:
            sort_vals = pd.Series(range(len(work)), index=work.index)
        ascending = True
    elif sort_by == "Specific sample" and sort_sample:
        sort_vals = pd.to_numeric(work[sort_sample], errors="coerce").fillna(0)
    elif sort_by == "log2FC":
        lfc_col = canon_map.get("log2fc")
        sort_vals = pd.to_numeric(work[lfc_col], errors="coerce").abs().fillna(0)
    elif sort_by == "Adjusted p-value":
        padj_col = canon_map.get("adjusted_p")
        sort_vals = pd.to_numeric(work[padj_col], errors="coerce").fillna(1)
        ascending = True
    else:
        sort_vals = numeric.mean(axis=1)

    work["_sort"] = sort_vals.values
    work = work.sort_values("_sort", ascending=ascending).head(top_n).drop(columns=["_sort"])

    # Log transform
    display_df = work.copy()
    if log_transform:
        for col in sample_cols:
            if col in display_df.columns:
                display_df[col] = np.log2(
                    pd.to_numeric(display_df[col], errors="coerce").fillna(0) + 1
                )

    # Gene labels for x axis
    if gene_col and gene_col in display_df.columns:
        gene_labels = display_df[gene_col].astype(str).tolist()
    else:
        gene_labels = [str(i) for i in range(len(display_df))]

    # ── Chart type ────────────────────────────────────────────────────────
    st.divider()
    chart_col1, chart_col2 = st.columns([3, 1])
    chart_type = chart_col1.radio(
        "Chart type",
        ["Bar chart", "Line plot", "Dot plot", "Table only"],
        horizontal=True,
    )
    selected_samples = chart_col2.multiselect(
        "Samples to show",
        options=sample_cols,
        default=sample_cols[:min(4, len(sample_cols))],
    ) or sample_cols[:4]

    y_label = "log₂(count + 1)" if log_transform else "Expression"

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if chart_type != "Table only":
        fig = go.Figure()

        # Colour palette
        palette = [
            "#2166ac","#d6604d","#4dac26","#984ea3",
            "#ff7f00","#e7298a","#a6761d","#1b9e77",
        ]

        for i, sample in enumerate(selected_samples):
            if sample not in display_df.columns:
                continue
            vals = pd.to_numeric(display_df[sample], errors="coerce").fillna(0)
            color = palette[i % len(palette)]

            if chart_type == "Bar chart":
                fig.add_trace(go.Bar(
                    name         = sample,
                    x            = gene_labels,
                    y            = vals,
                    marker_color = color,
                    opacity      = 0.85,
                ))
            elif chart_type == "Line plot":
                fig.add_trace(go.Scatter(
                    name = sample,
                    x    = gene_labels,
                    y    = vals,
                    mode = "lines+markers",
                    line = dict(color=color, width=2),
                    marker = dict(size=6, color=color),
                ))
            elif chart_type == "Dot plot":
                fig.add_trace(go.Scatter(
                    name   = sample,
                    x      = gene_labels,
                    y      = vals,
                    mode   = "markers",
                    marker = dict(size=10, color=color, opacity=0.8),
                ))

        if chart_type == "Bar chart":
            fig.update_layout(barmode="group")

        fig.update_layout(
            title    = f"Top {len(display_df)} genes — sorted by {sort_by}",
            xaxis    = dict(tickangle=-45, tickfont=dict(size=10)),
            yaxis    = dict(title=y_label),
            template = "plotly_white",
            height   = 500,
            legend   = dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Table view ────────────────────────────────────────────────────────
    with st.expander(" Data Table", expanded=(chart_type == "Table only")):
        show_cols = (
            [gene_col] if gene_col and gene_col in display_df.columns else []
        ) + selected_samples

        # Add DE stats if present
        for role in ("log2fc", "adjusted_p"):
            raw_col = canon_map.get(role)
            if raw_col and raw_col in work.columns:
                show_cols.append(raw_col)

        show_df = work[[c for c in show_cols if c in work.columns]].reset_index(drop=True)
        show_df.insert(0, "#", range(1, len(show_df) + 1))
        st.dataframe(show_df, use_container_width=True, hide_index=True)

        csv = show_df.to_csv(index=False).encode()
        st.download_button(
            " Download as CSV",
            data=csv,
            file_name="explorer_selection.csv",
            mime="text/csv",
        )


def _section_figures(
    df: pd.DataFrame,
    det: detector.DetectionResult,
    settings: dict[str, Any],
) -> None:
    st.header(" Visualizations")

    all_figs     = available_figures()
    recommended  = [f for f in all_figs if f["id"] in det.recommended_figures]
    others       = [f for f in all_figs if f["id"] not in det.recommended_figures]

    # ── recommended buttons ──────────────────────────────────────────────────
    if recommended:
        st.subheader("Recommended for this dataset")
        cols = st.columns(min(len(recommended), 4))
        for col, fig_meta in zip(cols, recommended):
            _figure_button(col, fig_meta)

    # ── all other figures ────────────────────────────────────────────────────
    if others:
        with st.expander("All other figures"):
            cols = st.columns(min(len(others), 4))
            for col, fig_meta in zip(cols, others):
                _figure_button(col, fig_meta)

    # ── render active figure ─────────────────────────────────────────────────
    active_id: str | None = st.session_state.active_figure_id
    if active_id:
        _render_active_figure(active_id, df, det, settings)


def _figure_button(col: Any, fig_meta: dict[str, str]) -> None:
    fig_id    = fig_meta["id"]
    available = is_available(fig_id)
    label     = f"{'' if available else ''} {fig_meta['label']}"
    with col:
        if st.button(label, key=f"btn_{fig_id}", disabled=not available,
                     use_container_width=True):
            st.session_state.active_figure_id = fig_id
            st.session_state.gene_search      = ""
            # Clear pins when switching to a different figure
            if "pinned_labels" in st.session_state:
                st.session_state["pinned_labels"] = {}
            st.rerun()


def _render_active_figure(
    figure_id: str,
    df: pd.DataFrame,
    det: detector.DetectionResult,
    settings: dict[str, Any],
) -> None:
    st.divider()

    # ── gene search / highlight ──────────────────────────────────────────────
    gene_col = det.canonical_map().get("gene_id")
    search_term = ""
    if gene_col and gene_col in df.columns:
        search_term = st.text_input(
            " Highlight gene(s)",
            value=st.session_state.gene_search,
            placeholder="e.g. TP53, BRCA1  (comma-separated)",
            key="gene_search_input",
        )
        st.session_state.gene_search = search_term

    # Pass gene highlight list into settings so figure modules can use it
    if search_term.strip():
        settings["highlight_genes"] = [
            g.strip() for g in search_term.split(",") if g.strip()
        ]

    # Pass enrichment run for enrichment figure
    enr_run = st.session_state.enrichment_run
    if enr_run:
        settings["enrichment_run"] = enr_run

    # Pass condition map for gene_boxplot
    de_res = st.session_state.de_result
    if de_res and de_res.succeeded:
        settings["condition_map"]  = de_res.summary.get("_condition_map", {})
        settings["ref_condition"]  = de_res.summary.get("reference", "Control")
        settings["test_condition"] = de_res.summary.get("test",      "Treatment")
    elif "condition_map" not in settings:
        settings["condition_map"] = {}

    # ── render ───────────────────────────────────────────────────────────────
    canon_map = det.canonical_map()

    try:
        fig = render_figure(
            figure_id = figure_id,
            df        = df,
            canon_map = canon_map,
            settings  = settings,
        )
    except Exception as exc:
        st.error(f"Could not render figure: {exc}")
        import traceback
        st.code(traceback.format_exc())
        return

    # Apply pinned labels
    pinned = st.session_state.get("pinned_labels", {}).get(f"chart_{figure_id}", [])
    for pin in pinned:
        fig.add_annotation(
            x=pin["x"], y=pin["y"],
            text=f"<b>{pin['name']}</b>",
            showarrow=True, arrowhead=2,
            arrowwidth=1.5, arrowcolor="#333",
            font=dict(size=11, color="black"),
            bgcolor="white", bordercolor="#333",
            borderwidth=1, borderpad=3,
        )

    # Render chart with selection enabled
    if "pinned_labels" not in st.session_state:
        st.session_state["pinned_labels"] = {}
    key = f"chart_{figure_id}"
    if key not in st.session_state["pinned_labels"]:
        st.session_state["pinned_labels"][key] = []
    event = st.plotly_chart(
        fig,
        use_container_width=True,
        on_select="rerun",
        key=key,
    )

    # Handle click events — pin or unpin gene labels
    if event and event.selection and event.selection.get("points"):
        for pt in event.selection["points"]:
            x    = pt.get("x")
            y    = pt.get("y")
            name = (
                pt.get("customdata", [None])[0]
                or pt.get("text")
                or f"({x:.2f}, {y:.2f})"
            )
            if name:
                # Toggle: if already pinned, unpin it; otherwise pin it
                existing = [p for p in pinned if p["name"] == name]
                if existing:
                    st.session_state["pinned_labels"][key] = [
                        p for p in pinned if p["name"] != name
                    ]
                else:
                    st.session_state["pinned_labels"][key].append(
                        {"x": x, "y": y, "name": name}
                    )
                st.rerun()

    # Clear pins button
    if pinned:
        if st.button(f"Clear {len(pinned)} pinned label(s)", key=f"clear_{key}"):
            st.session_state["pinned_labels"][key] = []
            st.rerun()

    # ── significant genes table ───────────────────────────────────────────────
    _section_sig_table(df, det)

    # ── export ───────────────────────────────────────────────────────────────
    _section_export(fig, figure_id)


# ---------------------------------------------------------------------------
# Section: significant genes table
# ---------------------------------------------------------------------------

def _section_sig_table(
    df: pd.DataFrame,
    det: detector.DetectionResult,
) -> None:
    """Show a sortable table of significant genes beneath the figure."""
    canon = det.canonical_map()
    padj_col   = canon.get("adjusted_p") or canon.get("p_value")
    log2fc_col = canon.get("log2fc")
    gene_col   = canon.get("gene_id")

    if not padj_col or padj_col not in df.columns:
        return  # Not a DE dataset — skip

    with st.expander(" Significant Genes Table", expanded=False):
        thresh = st.slider(
            "adj. p-value filter", 0.001, 0.2, 0.05, step=0.001,
            key="sig_table_thresh",
        )

        padj_num = pd.to_numeric(df[padj_col], errors="coerce")
        sig_df   = df[padj_num < thresh].copy()

        # Sort by padj first (most significant), then |log2FC| (largest effect)
        sort_cols, sort_asc = [], []
        if padj_col and padj_col in sig_df.columns:
            sig_df["_padj_sort"] = pd.to_numeric(sig_df[padj_col], errors="coerce")
            sort_cols.append("_padj_sort"); sort_asc.append(True)
        if log2fc_col and log2fc_col in sig_df.columns:
            sig_df["_fc_abs"] = pd.to_numeric(sig_df[log2fc_col], errors="coerce").abs()
            sort_cols.append("_fc_abs"); sort_asc.append(False)
        if sort_cols:
            sig_df = sig_df.sort_values(sort_cols, ascending=sort_asc)
            drop = [c for c in ["_padj_sort", "_fc_abs"] if c in sig_df.columns]
            sig_df = sig_df.drop(columns=drop)

        # Select display columns
        display_cols = []
        for role in ("gene_name", "gene_id", "log2fc", "adjusted_p", "p_value", "base_mean", "stat"):
            raw = canon.get(role)
            if raw and raw in sig_df.columns:
                display_cols.append(raw)
        if not display_cols:
            display_cols = sig_df.columns.tolist()[:6]

        st.write(f"**{len(sig_df):,}** genes with adj. p < {thresh}")
        st.dataframe(
            sig_df[display_cols].reset_index(drop=True),
            use_container_width=True,
        )

        # Download as CSV
        csv_bytes = sig_df[display_cols].to_csv(index=False).encode()
        st.download_button(
            " Download table as CSV",
            data=csv_bytes,
            file_name="significant_genes.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Section: export
# ---------------------------------------------------------------------------

def _section_export(fig: Any, figure_id: str) -> None:
    st.subheader(" Export Figure")

    fmt_labels = {
        "png":  "PNG (300 dpi)",
        "svg":  "SVG (vector)",
        "pdf":  "PDF (vector)",
        "tiff": "TIFF (300 dpi)",
        "html": "HTML (interactive)",
    }

    cols = st.columns(len(EXPORT_FORMATS))
    for col, fmt in zip(cols, EXPORT_FORMATS):
        with col:
            try:
                data = export.export_figure(fig, fmt)
                st.download_button(
                    label    = fmt_labels.get(fmt, fmt.upper()),
                    data     = data,
                    file_name= f"{figure_id}.{fmt}",
                    mime     = export.mime_type(fmt),
                    use_container_width=True,
                )
            except RuntimeError as exc:
                st.warning(str(exc))
            except Exception as exc:
                st.warning(f"{fmt.upper()} unavailable: {exc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    _init_session()
    settings = _render_sidebar()

    st.title(f"{APP_ICON} {APP_TITLE}")
    st.caption(APP_SUBTITLE)
    st.divider()

    _section_upload()

    df: pd.DataFrame | None = st.session_state.df
    if df is None:
        return

    det: detector.DetectionResult   = st.session_state.detection
    val: analysis.ValidationReport  = st.session_state.validation

    _section_preview(df)
    _section_detection(det)
    _section_validation(val)

    # Apply any user column overrides to the canonical map
    overrides = st.session_state.get("col_overrides", {})
    if overrides:
        _orig_map = det.canonical_map()
        _patched  = {**_orig_map, **overrides}
        det._override_map = _patched

    if val.is_valid:
        # DESeq2 — first thing after validation so it's easy to find
        _section_de_analysis(df, det)

        # Use DE results if available, otherwise use original df
        de_res = st.session_state.de_result
        active_df  = de_res.results_df if (de_res and de_res.succeeded) else df
        active_det = detector.detect(active_df) if (de_res and de_res.succeeded) else det

        # Figures — main output
        _section_figures(active_df, active_det, settings)

        # Enrichment — after figures
        if de_res and de_res.succeeded:
            _section_enrichment(active_df, active_det)

        # Data explorer — at the bottom, optional
        _section_data_explorer(active_df, active_det)

    else:
        st.error("Fix the errors above before generating figures.")


if __name__ == "__main__":
    main()
