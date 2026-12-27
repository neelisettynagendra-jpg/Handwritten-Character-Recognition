"""Streamlit application for Handwritten Character Recognition (CNN).

Pages
-----
* Home                 - project introduction, CNN explanation, supported chars
* Character Recognition- upload an image, preprocess it and predict
* Drawing Pad          - draw with mouse/touch, clear and predict
* Model Performance    - accuracy/loss curves, confusion matrix, per-class metrics

Run from the project root:
    streamlit run app.py
"""

from __future__ import annotations

import base64
import binascii
import html
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import config
from src.preprocessing import PreprocessResult, PreprocessingError, decode_image_bytes, preprocess_character

# ---------------------------------------------------------------------------
# Streamlit page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Handwritten Character Recognition | CNN",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom local drawing-pad component (vanilla HTML/CSS/JS, no CDN / npm)
# ---------------------------------------------------------------------------
COMPONENT_DIR = config.BASE_DIR / "src" / "components" / "drawing_pad"
_drawing_pad_component = components.declare_component("drawing_pad", path=str(COMPONENT_DIR))

NAV_HOME = "Home"
NAV_RECOGNITION = "Character Recognition"
NAV_DRAWING = "Drawing Pad"
NAV_PERFORMANCE = "Model Performance"
NAV_OPTIONS = [NAV_HOME, NAV_RECOGNITION, NAV_DRAWING, NAV_PERFORMANCE]

ALLOWED_UPLOAD_EXTENSIONS = {f".{ext}" for ext in config.ALLOWED_UPLOAD_EXTENSIONS}

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
CSS = """
<style>
    .block-container {
        padding-top: 2.0rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1240px;
    }
    section[data-testid="stSidebar"] {
        border-right: 1px solid #e5eaf3;
        background: #ffffff;
    }
    section[data-testid="stSidebar"] > div {
        padding-top: 1.25rem;
    }
    .hcr-brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 4px 4px 18px 4px;
    }
    .hcr-logo {
        width: 44px;
        height: 44px;
        border-radius: 13px;
        background: linear-gradient(135deg, #1d4ed8, #3b82f6);
        color: #ffffff;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 1.25rem;
        box-shadow: 0 8px 18px rgba(37, 99, 235, 0.28);
        flex: none;
    }
    .hcr-brand-title {
        font-size: 1.18rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.15;
        letter-spacing: -0.01em;
    }
    .hcr-brand-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 2px;
    }
    .hcr-side-label {
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #94a3b8;
        margin: 8px 4px 2px 4px;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 3px;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        padding: 8px 10px;
        border-radius: 10px;
        border: 1px solid transparent;
        transition: background 0.12s ease, border-color 0.12s ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: #f1f5f9;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: #eff6ff;
        border-color: #bfdbfe;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
        color: #1d4ed8;
        font-weight: 700;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label p {
        font-size: 0.92rem;
    }
    .hcr-side-status {
        display: flex;
        align-items: flex-start;
        gap: 10px;
        margin: 20px 0 6px 0;
        padding: 12px 13px;
        border-radius: 13px;
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
    }
    .hcr-side-status.pending {
        background: #fffbeb;
        border-color: #fde68a;
    }
    .hcr-side-status strong {
        display: block;
        font-size: 0.88rem;
        color: #14532d;
        line-height: 1.25;
    }
    .hcr-side-status.pending strong { color: #92400e; }
    .hcr-side-status span.hcr-side-status-text {
        display: block;
        font-size: 0.78rem;
        color: #475569;
        margin-top: 2px;
        line-height: 1.35;
    }
    .hcr-status-dot {
        width: 9px;
        height: 9px;
        margin-top: 4px;
        border-radius: 50%;
        background: #22c55e;
        box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.16);
        flex: none;
    }
    .hcr-side-status.pending .hcr-status-dot {
        background: #f59e0b;
        box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.16);
    }
    .hcr-side-footer {
        margin-top: 18px;
        padding-top: 14px;
        border-top: 1px solid #e5eaf3;
        color: #94a3b8;
        font-size: 0.74rem;
        line-height: 1.55;
    }

    /* Hero (Home) */
    .hcr-hero {
        position: relative;
        overflow: hidden;
        border-radius: 22px;
        padding: 36px 38px 30px 38px;
        color: #ffffff;
        background:
            radial-gradient(circle at 92% 12%, rgba(96, 165, 250, 0.42), transparent 38%),
            radial-gradient(circle at 4% 100%, rgba(14, 165, 233, 0.25), transparent 40%),
            linear-gradient(135deg, #0b1220 0%, #172554 52%, #1d4ed8 100%);
        box-shadow: 0 20px 45px rgba(15, 23, 42, 0.20);
        margin-bottom: 10px;
    }
    .hcr-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 12px;
        border-radius: 999px;
        border: 1px solid rgba(255, 255, 255, 0.22);
        background: rgba(255, 255, 255, 0.10);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #dbeafe;
    }
    .hcr-hero h1 {
        margin: 18px 0 10px 0;
        font-size: 2.65rem;
        line-height: 1.08;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: #ffffff;
    }
    .hcr-hero p.hcr-hero-lead {
        margin: 0;
        max-width: 760px;
        font-size: 1.03rem;
        line-height: 1.62;
        color: #dbeafe;
    }
    .hcr-hero-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 20px;
    }
    .hcr-hero-chip {
        padding: 6px 12px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.11);
        border: 1px solid rgba(255, 255, 255, 0.18);
        font-size: 0.80rem;
        color: #eff6ff;
        font-weight: 550;
    }
    .hcr-hero-stats {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px;
        margin-top: 26px;
    }
    .hcr-hero-stat {
        padding: 14px 16px;
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.09);
        border: 1px solid rgba(255, 255, 255, 0.16);
    }
    .hcr-hero-stat strong {
        display: block;
        font-size: 1.5rem;
        line-height: 1.15;
        font-weight: 800;
        color: #ffffff;
    }
    .hcr-hero-stat span {
        display: block;
        margin-top: 4px;
        font-size: 0.72rem;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        color: #bfdbfe;
        font-weight: 650;
    }

    /* Section headings */
    .hcr-section {
        margin: 30px 0 14px 0;
    }
    .hcr-section-title {
        font-size: 1.42rem;
        font-weight: 800;
        color: #0f172a;
        letter-spacing: -0.018em;
        line-height: 1.25;
    }
    .hcr-section-sub {
        margin-top: 5px;
        color: #64748b;
        font-size: 0.94rem;
        line-height: 1.55;
        max-width: 860px;
    }
    .hcr-page-header {
        margin-bottom: 18px;
    }
    .hcr-page-header h1 {
        margin: 0 0 6px 0;
        font-size: 2.0rem;
        line-height: 1.15;
        font-weight: 800;
        color: #0f172a;
        letter-spacing: -0.025em;
    }
    .hcr-page-header p {
        margin: 0;
        color: #64748b;
        font-size: 0.98rem;
        line-height: 1.55;
        max-width: 820px;
    }

    /* Cards and grids */
    .hcr-grid {
        display: grid;
        gap: 16px;
    }
    .hcr-grid-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .hcr-grid-6 { grid-template-columns: repeat(6, minmax(0, 1fr)); }
    .hcr-grid-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
    .hcr-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 20px 20px 18px 20px;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.045);
    }
    .hcr-card h3 {
        margin: 10px 0 3px 0;
        font-size: 1.06rem;
        font-weight: 750;
        color: #0f172a;
    }
    .hcr-card p {
        margin: 7px 0 0 0;
        color: #64748b;
        font-size: 0.88rem;
        line-height: 1.55;
    }
    .hcr-card-count {
        font-size: 0.82rem;
        color: #64748b;
        font-weight: 600;
    }
    .hcr-icon {
        width: 38px;
        height: 38px;
        border-radius: 11px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 0.80rem;
        letter-spacing: -0.02em;
    }
    .hcr-icon-blue { background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; }
    .hcr-icon-emerald { background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; }
    .hcr-icon-violet { background: #f5f3ff; color: #6d28d9; border: 1px solid #ddd6fe; }
    .hcr-icon-amber { background: #fffbeb; color: #b45309; border: 1px solid #fde68a; }
    .hcr-char-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 5px;
        margin-top: 13px;
    }
    .hcr-char-chip {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-width: 27px;
        height: 27px;
        padding: 0 5px;
        border-radius: 7px;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        color: #1e293b;
        font-family: "Cascadia Mono", "Consolas", "SFMono-Regular", monospace;
        font-size: 0.82rem;
        font-weight: 650;
    }
    .hcr-pipeline-card {
        padding: 16px 15px 15px 15px;
    }
    .hcr-step-num {
        width: 28px;
        height: 28px;
        border-radius: 9px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        background: #1d4ed8;
        color: #ffffff;
        font-size: 0.78rem;
        font-weight: 800;
    }
    .hcr-pipeline-card h3 {
        font-size: 0.94rem;
        margin: 10px 0 2px 0;
        line-height: 1.3;
    }
    .hcr-pipeline-card p {
        font-size: 0.81rem;
        line-height: 1.5;
        margin-top: 5px;
    }
    .hcr-kv {
        display: flex;
        justify-content: space-between;
        gap: 10px;
        padding: 6px 0;
        border-bottom: 1px dashed #e2e8f0;
        font-size: 0.86rem;
        color: #475569;
    }
    .hcr-kv:last-child { border-bottom: none; }
    .hcr-kv strong { color: #0f172a; text-align: right; }

    /* Result card */
    .hcr-result-card {
        background: linear-gradient(160deg, #ffffff 0%, #f8fbff 100%);
        border: 1px solid #dbe6f5;
        border-radius: 18px;
        padding: 22px 24px 20px 24px;
        box-shadow: 0 10px 28px rgba(37, 99, 235, 0.08);
        text-align: center;
    }
    .hcr-result-kicker {
        font-size: 0.72rem;
        font-weight: 750;
        letter-spacing: 0.10em;
        text-transform: uppercase;
        color: #64748b;
    }
    .hcr-result-char {
        margin: 4px 0 0 0;
        font-size: 6.2rem;
        line-height: 1.08;
        font-weight: 800;
        color: #0f172a;
        letter-spacing: -0.03em;
    }
    .hcr-result-type {
        color: #475569;
        font-size: 0.88rem;
        font-weight: 600;
        margin-bottom: 14px;
    }
    .hcr-confidence-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        font-size: 0.86rem;
        color: #475569;
        margin-bottom: 6px;
    }
    .hcr-confidence-row strong {
        font-size: 1.22rem;
        color: #0f172a;
        font-weight: 800;
    }
    .hcr-progress-track {
        width: 100%;
        height: 10px;
        border-radius: 999px;
        background: #e2e8f0;
        overflow: hidden;
    }
    .hcr-progress-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #2563eb, #38bdf8);
    }
    .hcr-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        margin-top: 13px;
        padding: 5px 11px;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 700;
    }
    .hcr-badge-good { background: #dcfce7; color: #166534; }
    .hcr-badge-medium { background: #fef3c7; color: #92400e; }
    .hcr-badge-low { background: #fee2e2; color: #991b1b; }

    .hcr-prob-list {
        margin-top: 14px;
    }
    .hcr-prob-row {
        display: grid;
        grid-template-columns: 30px 1fr 58px;
        align-items: center;
        gap: 10px;
        margin: 8px 0;
    }
    .hcr-prob-char {
        font-family: "Cascadia Mono", "Consolas", monospace;
        font-weight: 750;
        font-size: 0.95rem;
        color: #0f172a;
    }
    .hcr-prob-track {
        height: 8px;
        background: #eef2f7;
        border-radius: 999px;
        overflow: hidden;
    }
    .hcr-prob-fill {
        height: 100%;
        border-radius: 999px;
        background: #60a5fa;
    }
    .hcr-prob-fill.top {
        background: #2563eb;
    }
    .hcr-prob-pct {
        text-align: right;
        font-size: 0.82rem;
        font-weight: 650;
        color: #475569;
        font-variant-numeric: tabular-nums;
    }

    /* Callouts / placeholders */
    .hcr-callout {
        border-radius: 14px;
        padding: 16px 18px;
        border: 1px solid #fde68a;
        background: #fffbeb;
        color: #78350f;
        font-size: 0.92rem;
        line-height: 1.55;
    }
    .hcr-callout strong { color: #713f12; }
    .hcr-placeholder {
        border: 1px dashed #cbd5e1;
        border-radius: 16px;
        background: #ffffff;
        padding: 26px 24px;
        color: #64748b;
        min-height: 250px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .hcr-placeholder h3 {
        color: #0f172a;
        font-size: 1.08rem;
        margin: 0 0 6px 0;
    }
    .hcr-placeholder p {
        margin: 0 0 12px 0;
        font-size: 0.9rem;
        line-height: 1.55;
    }
    .hcr-placeholder ol {
        margin: 0;
        padding-left: 20px;
        font-size: 0.88rem;
        line-height: 1.8;
    }
    .hcr-tip-list {
        margin: 8px 0 0 0;
        padding-left: 18px;
        color: #64748b;
        font-size: 0.88rem;
        line-height: 1.7;
    }
    .hcr-tip-list li { margin-bottom: 3px; }
    .hcr-metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 15px;
        padding: 16px 16px 14px 16px;
        box-shadow: 0 5px 16px rgba(15, 23, 42, 0.04);
        min-height: 112px;
    }
    .hcr-metric-label {
        color: #64748b;
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .hcr-metric-value {
        color: #0f172a;
        font-size: 1.7rem;
        font-weight: 800;
        line-height: 1.2;
        margin-top: 6px;
        letter-spacing: -0.02em;
    }
    .hcr-metric-sub {
        color: #94a3b8;
        font-size: 0.76rem;
        line-height: 1.4;
        margin-top: 4px;
    }
    .hcr-footer {
        margin-top: 34px;
        padding-top: 16px;
        border-top: 1px solid #e2e8f0;
        color: #94a3b8;
        font-size: 0.78rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        gap: 8px;
    }
    .hcr-small-note {
        color: #64748b;
        font-size: 0.86rem;
        line-height: 1.55;
    }
    .hcr-panel-title {
        font-size: 1.02rem;
        font-weight: 750;
        color: #0f172a;
        margin: 2px 0 8px 0;
    }

    @media (max-width: 1050px) {
        .hcr-grid-6 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
        .hcr-hero h1 { font-size: 2.2rem; }
    }
    @media (max-width: 800px) {
        .hcr-grid-3, .hcr-grid-4 { grid-template-columns: 1fr; }
        .hcr-grid-6 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .hcr-hero { padding: 26px 22px 22px 22px; }
        .hcr-hero h1 { font-size: 1.9rem; }
        .hcr-hero-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .hcr-page-header h1 { font-size: 1.65rem; }
    }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _esc(value: Any) -> str:
    """Escape text before inserting it into custom HTML."""
    return html.escape(str(value), quote=True)


def _read_json(path: Path) -> dict | None:
    """Read a JSON object, returning None for missing or corrupt files."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _model_available() -> bool:
    return config.MODEL_PATH.exists() and config.MODEL_PATH.stat().st_size > 0


def _metrics() -> dict:
    return _read_json(config.METRICS_JSON_PATH) or {}


def _metadata() -> dict:
    return _read_json(config.MODEL_METADATA_PATH) or {}


@st.cache_resource(show_spinner=False)
def _load_model_cached(model_path: str, modified_ns: int):
    """Load the Keras model once per file version (auto-invalidates on retrain)."""
    from src.model import load_trained_model

    _ = modified_ns  # part of the cache key only
    return load_trained_model(Path(model_path))


@st.cache_data(show_spinner=False)
def _load_class_names_cached(modified_ns: int | None) -> list[str]:
    """Load the ordered class names from models/class_names.json."""
    from src.prediction import load_class_names

    _ = modified_ns  # part of the cache key only
    return load_class_names()


def _get_ui_model():
    path = config.MODEL_PATH.resolve()
    return _load_model_cached(str(path), path.stat().st_mtime_ns)


def _get_ui_class_names() -> list[str]:
    names_path = config.CLASS_NAMES_PATH
    mtime = names_path.stat().st_mtime_ns if names_path.exists() else None
    return _load_class_names_cached(mtime)


def _section_header(title: str, subtitle: str = "") -> None:
    sub = f'<div class="hcr-section-sub">{_esc(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="hcr-section"><div class="hcr-section-title">{_esc(title)}</div>{sub}</div>',
        unsafe_allow_html=True,
    )


def _page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hcr-page-header"><h1>{_esc(title)}</h1><p>{_esc(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def _render_missing_model(commands: str | None = None) -> None:
    st.markdown(
        '<div class="hcr-callout"><strong>Trained model not found.</strong> '
        "The model file <code>models/character_model.keras</code> does not exist yet, "
        "so predictions are disabled until you train it.</div>",
        unsafe_allow_html=True,
    )
    st.markdown("**Run these commands from the project root (`handwritten-recognition`):**")
    st.code(commands or "python train.py\nstreamlit run app.py", language="bat")
    st.caption(
        "The first training run downloads MNIST (~11 MB) and EMNIST ByClass (~562 MB archive) "
        "automatically, trains the CNN from scratch and saves the model plus evaluation graphs."
    )


def _display_rgb(image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV grayscale/BGR/BGRA image to RGB for display."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.ndim == 3 and image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        bgr = image[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
        return cv2.cvtColor(np.clip(bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
    if image.ndim == 3 and image.shape[2] == 1:
        gray = image[:, :, 0]
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2RGB)


def _upscale_nearest(image: np.ndarray, size: int = 224) -> np.ndarray:
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_NEAREST)


def _character_kind(class_index: int) -> str:
    if class_index < 10:
        return "Digit"
    if class_index < 36:
        return "Uppercase letter"
    return "Lowercase letter"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def _render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="hcr-brand">
                <div class="hcr-logo">✍</div>
                <div>
                    <div class="hcr-brand-title">CharCNN</div>
                    <div class="hcr-brand-sub">Handwriting Recognition</div>
                </div>
            </div>
            <div class="hcr-side-label">Navigation</div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation",
            NAV_OPTIONS,
            key="navigation",
            label_visibility="collapsed",
        )

        metrics = _metrics()
        test_acc = _safe_float(metrics.get("test_accuracy"))
        if _model_available():
            detail = (
                f"Test accuracy {test_acc * 100:.1f}% · 62 classes"
                if test_acc is not None
                else "character_model.keras is ready"
            )
            st.markdown(
                f"""
                <div class="hcr-side-status">
                    <span class="hcr-status-dot"></span>
                    <div>
                        <strong>Model ready</strong>
                        <span class="hcr-side-status-text">{_esc(detail)}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="hcr-side-status pending">
                    <span class="hcr-status-dot"></span>
                    <div>
                        <strong>Model not trained</strong>
                        <span class="hcr-side-status-text">Run <code>python train.py</code> to train and save the CNN.</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div class="hcr-side-footer">
                CNN trained from scratch · No pretrained weights<br>
                MNIST + EMNIST ByClass · 62 character classes<br>
                TensorFlow · OpenCV · Streamlit
            </div>
            """,
            unsafe_allow_html=True,
        )
    return page


# ---------------------------------------------------------------------------
# Prediction rendering helpers
# ---------------------------------------------------------------------------
def _render_prediction_card(result) -> None:
    confidence = float(result.confidence)
    if confidence >= 0.85:
        badge_class, badge_text = "hcr-badge-good", "High confidence"
    elif confidence >= 0.55:
        badge_class, badge_text = "hcr-badge-medium", "Moderate confidence"
    else:
        badge_class, badge_text = "hcr-badge-low", "Low confidence"

    width_pct = max(0.0, min(100.0, confidence * 100.0))
    st.markdown(
        f"""
        <div class="hcr-result-card">
            <div class="hcr-result-kicker">Predicted character</div>
            <div class="hcr-result-char">{_esc(result.character)}</div>
            <div class="hcr-result-type">{_esc(_character_kind(result.class_index))}</div>
            <div class="hcr-confidence-row">
                <span>Prediction confidence</span>
                <strong>{confidence * 100:.2f}%</strong>
            </div>
            <div class="hcr-progress-track">
                <div class="hcr-progress-fill" style="width: {width_pct:.2f}%;"></div>
            </div>
            <div class="hcr-badge {badge_class}">{badge_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if confidence < 0.55:
        st.caption(
            "The model is uncertain about this input. Try a clearer, thicker, centred character."
        )


def _render_top_predictions(result) -> None:
    rows = []
    for rank, (name, _, probability) in enumerate(result.top_k):
        pct = max(0.0, min(100.0, float(probability) * 100.0))
        fill_class = "hcr-prob-fill top" if rank == 0 else "hcr-prob-fill"
        rows.append(
            f'<div class="hcr-prob-row">'
            f'<span class="hcr-prob-char">{_esc(name)}</span>'
            f'<div class="hcr-prob-track"><div class="{fill_class}" style="width: {pct:.2f}%;"></div></div>'
            f'<span class="hcr-prob-pct">{pct:.2f}%</span>'
            f"</div>"
        )
    st.markdown(
        '<div class="hcr-prob-list">'
        '<div class="hcr-metric-label">Top 5 probabilities</div>'
        + "".join(rows)
        + "</div>",
        unsafe_allow_html=True,
    )


def _render_preprocessing_steps(prep: PreprocessResult) -> None:
    """Show the OpenCV preprocessing stages side by side."""
    columns = st.columns(4, gap="small")
    with columns[0]:
        st.image(prep.grayscale, caption="1 · Grayscale input", width="stretch", clamp=True)
    with columns[1]:
        st.image(
            prep.thresholded,
            caption="2 · Thresholded + denoised",
            width="stretch",
            clamp=True,
        )
    with columns[2]:
        st.image(prep.cropped, caption="3 · Cropped character", width="stretch", clamp=True)
    with columns[3]:
        st.image(
            _upscale_nearest(prep.padded),
            caption="4 · Centred 28×28 model input",
            width="stretch",
            clamp=True,
        )
    x, y, w, h = prep.bounding_box
    st.caption(
        f"Detected bounding box: x={x}, y={y}, width={w}, height={h} px  ·  "
        f"Background inverted: {'yes' if prep.inverted else 'no'}  ·  "
        f"Foreground pixels in 28×28 input: {prep.foreground_ratio * 100:.1f}%"
    )


def _decode_drawing_data_url(data_url: Any) -> np.ndarray:
    """Decode the PNG data URL sent by the browser drawing canvas."""
    if not isinstance(data_url, str) or "," not in data_url:
        raise ValueError("The drawing could not be read. Please try again.")
    header, encoded = data_url.split(",", 1)
    if "image/png" not in header or ";base64" not in header:
        raise ValueError("The drawing used an unsupported image format.")
    try:
        raw_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("The drawing data is corrupted. Clear the pad and try again.") from exc
    if len(raw_bytes) > 5 * 1024 * 1024:
        raise ValueError("The drawing image is too large.")
    return decode_image_bytes(raw_bytes)


# ---------------------------------------------------------------------------
# Page: Home
# ---------------------------------------------------------------------------
def render_home() -> None:
    metrics = _metrics()
    metadata = _metadata()
    test_acc = _safe_float(metrics.get("test_accuracy"))
    test_samples = metrics.get("num_test_samples") or metadata.get("test_samples") or 126323
    test_acc_text = f"{test_acc * 100:.1f}%" if test_acc is not None else "—"

    st.markdown(
        f"""
        <div class="hcr-hero">
            <div class="hcr-eyebrow">Deep Learning · Convolutional Neural Network</div>
            <h1>Handwritten Character Recognition</h1>
            <p class="hcr-hero-lead">
                A complete deep-learning application that reads handwritten digits and English
                letters from uploaded images or live drawings. A convolutional neural network,
                trained from scratch on MNIST and EMNIST ByClass, recognizes all 62 characters:
                0–9, A–Z and a–z.
            </p>
            <div class="hcr-hero-chips">
                <span class="hcr-hero-chip">TensorFlow / Keras</span>
                <span class="hcr-hero-chip">OpenCV preprocessing</span>
                <span class="hcr-hero-chip">Streamlit UI</span>
                <span class="hcr-hero-chip">Trained from scratch</span>
            </div>
            <div class="hcr-hero-stats">
                <div class="hcr-hero-stat"><strong>62</strong><span>Character classes</span></div>
                <div class="hcr-hero-stat"><strong>28×28</strong><span>Grayscale input</span></div>
                <div class="hcr-hero-stat"><strong>{test_samples:,}</strong><span>Held-out test images</span></div>
                <div class="hcr-hero-stat"><strong>{_esc(test_acc_text)}</strong><span>Test accuracy</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not _model_available():
        st.markdown(
            '<div class="hcr-callout" style="margin-top:16px;"><strong>Model not trained yet.</strong> '
            "Run <code>python train.py</code> from the project root to train the CNN and enable "
            "recognition. After training, start the app with <code>streamlit run app.py</code>.</div>",
            unsafe_allow_html=True,
        )
    elif test_acc is None:
        st.info(
            "The trained model is available, but evaluation metrics were not found yet. "
            "Run `python evaluate.py` to generate the performance page."
        )

    # Supported characters -------------------------------------------------
    _section_header(
        "Supported characters",
        "The classifier outputs exactly one character per image, chosen from 62 classes.",
    )
    digits_html = "".join(f'<span class="hcr-char-chip">{c}</span>' for c in config.CLASS_NAMES[:10])
    upper_html = "".join(f'<span class="hcr-char-chip">{c}</span>' for c in config.CLASS_NAMES[10:36])
    lower_html = "".join(f'<span class="hcr-char-chip">{c}</span>' for c in config.CLASS_NAMES[36:])
    st.markdown(
        f"""
        <div class="hcr-grid hcr-grid-3">
            <div class="hcr-card">
                <span class="hcr-icon hcr-icon-blue">0–9</span>
                <h3>Digits</h3>
                <div class="hcr-card-count">10 classes · 0 through 9</div>
                <div class="hcr-char-chips">{digits_html}</div>
                <p>Handwritten numbers, strengthened with the full MNIST digit dataset.</p>
            </div>
            <div class="hcr-card">
                <span class="hcr-icon hcr-icon-emerald">A–Z</span>
                <h3>Uppercase English letters</h3>
                <div class="hcr-card-count">26 classes · A through Z</div>
                <div class="hcr-char-chips">{upper_html}</div>
                <p>Capital letters learned from EMNIST ByClass handwriting samples.</p>
            </div>
            <div class="hcr-card">
                <span class="hcr-icon hcr-icon-violet">a–z</span>
                <h3>Lowercase English letters</h3>
                <div class="hcr-card-count">26 classes · a through z</div>
                <div class="hcr-char-chips">{lower_html}</div>
                <p>All lowercase letters, including visually similar pairs such as c/C, o/O and s/S.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # CNN explanation ------------------------------------------------------
    _section_header(
        "How the CNN recognizes a character",
        "A Convolutional Neural Network learns visual features directly from pixels instead of "
        "relying on hand-crafted rules. Here is the journey of one 28×28 image through the model.",
    )
    pipeline_steps = [
        ("1", "Input image", "A 28×28 grayscale character, normalized to the range [0, 1] after OpenCV cropping and centring."),
        ("2", "Convolution + ReLU", "24 learned 3×3 filters scan the image for edges, strokes and curves. ReLU adds non-linearity."),
        ("3", "MaxPooling", "Downsamples feature maps (28→14→7→3) to keep the strongest signals and tolerate small shifts."),
        ("4", "Flatten", "Unrolls the final 3×3×96 feature maps into a single 864-value feature vector."),
        ("5", "Dense + Dropout", "A 128-unit ReLU layer combines features into character concepts. Dropout (35%) reduces overfitting."),
        ("6", "Softmax output", "Converts 62 class scores into probabilities. The highest-probability character is predicted."),
    ]
    step_cards = "".join(
        f"""
        <div class="hcr-card hcr-pipeline-card">
            <span class="hcr-step-num">{number}</span>
            <h3>{_esc(title)}</h3>
            <p>{_esc(text)}</p>
        </div>
        """
        for number, title, text in pipeline_steps
    )
    st.markdown(f'<div class="hcr-grid hcr-grid-6">{step_cards}</div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hcr-grid hcr-grid-3" style="margin-top:16px;">
            <div class="hcr-card">
                <span class="hcr-icon hcr-icon-blue">CNN</span>
                <h3>Feature extraction</h3>
                <p>Early convolutional layers detect simple edges and stroke endings. Deeper layers
                combine them into loops, intersections and full letter shapes. Three convolution +
                pooling stages are used: 24 → 48 → 96 filters.</p>
            </div>
            <div class="hcr-card">
                <span class="hcr-icon hcr-icon-amber">REG</span>
                <h3>Regularization</h3>
                <p>Random rotation, translation and zoom augment the training data. Batch normalization
                stabilizes learning, while two Dropout layers (35% each) force the network to avoid
                depending on any single feature.</p>
            </div>
            <div class="hcr-card">
                <span class="hcr-icon hcr-icon-emerald">OUT</span>
                <h3>Classification</h3>
                <p>The final Dense layer has 62 softmax units, one per character. Training minimizes
                sparse categorical cross-entropy with Adam; the predicted character is the class with
                the highest probability, and that probability is shown as confidence.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Datasets & training --------------------------------------------------
    _section_header(
        "Datasets and training",
        "Both datasets are free and open. No pretrained model, paid API or cloud service is used.",
    )
    cap = metadata.get("max_train_per_class")
    pool_after = metadata.get("training_pool_after_cap")
    pool_before = metadata.get("training_pool_before_cap") or 757932
    epochs = metadata.get("epochs_completed")
    best_val = _safe_float(metrics.get("best_val_accuracy") or metadata.get("best_validation_accuracy"))
    if pool_after and cap:
        cap_text = f"a stratified cap of {int(cap):,} images per class"
    elif pool_after:
        cap_text = "the full training pool"
    else:
        cap_text = "the training pool"
    run_bits = []
    if epochs:
        run_bits.append(f"{int(epochs)} epochs")
    if pool_after:
        run_bits.append(f"{int(pool_after):,} training-pool images")
    if best_val is not None:
        run_bits.append(f"{best_val * 100:.2f}% best validation accuracy")
    if test_acc is not None:
        run_bits.append(f"{test_acc * 100:.2f}% test accuracy")
    run_summary = ", ".join(run_bits) if run_bits else "Train the model to see live metrics here."
    cap_note = (
        f"Before the train/validation split, up to {int(cap):,} samples are kept per class "
        f"from the combined {int(pool_before):,}-image pool, so one CPU epoch stays practical. "
        "The 126,323-image test set is always evaluated in full."
        if cap
        else "The full combined training pool is used and the held-out test set is always evaluated in full."
    )

    st.markdown(
        f"""
        <div class="hcr-grid hcr-grid-3">
            <div class="hcr-card">
                <span class="hcr-icon hcr-icon-blue">MNIST</span>
                <h3>MNIST digits</h3>
                <p>70,000 handwritten digits (60,000 train / 10,000 test) at 28×28 pixels.
                Added directly to the digit classes (0–9) to give the model strong digit coverage.</p>
                <div style="margin-top:12px;">
                    <div class="hcr-kv"><span>Classes supplied</span><strong>0–9 (10)</strong></div>
                    <div class="hcr-kv"><span>Train / test</span><strong>60,000 / 10,000</strong></div>
                    <div class="hcr-kv"><span>Image size</span><strong>28×28 grayscale</strong></div>
                </div>
            </div>
            <div class="hcr-card">
                <span class="hcr-icon hcr-icon-emerald">EMNIST</span>
                <h3>EMNIST ByClass</h3>
                <p>814,255 handwritten characters (697,932 train / 116,323 test) spanning digits,
                uppercase and lowercase letters. ByClass is used instead of Balanced because it
                covers all 26 lowercase letters, giving all 62 classes.</p>
                <div style="margin-top:12px;">
                    <div class="hcr-kv"><span>Classes supplied</span><strong>62 (0–9, A–Z, a–z)</strong></div>
                    <div class="hcr-kv"><span>Train / test</span><strong>697,932 / 116,323</strong></div>
                    <div class="hcr-kv"><span>Image size</span><strong>28×28 grayscale</strong></div>
                </div>
            </div>
            <div class="hcr-card">
                <span class="hcr-icon hcr-icon-violet">RUN</span>
                <h3>Training &amp; evaluation</h3>
                <p>{_esc(run_summary)}</p>
                <p>{_esc(cap_note)}</p>
                <div style="margin-top:12px;">
                    <div class="hcr-kv"><span>Saved model</span><strong>character_model.keras</strong></div>
                    <div class="hcr-kv"><span>Validation split</span><strong>10% stratified</strong></div>
                    <div class="hcr-kv"><span>Outputs</span><strong>Metrics, plots, confusion matrix</strong></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Quick usage guide ----------------------------------------------------
    _section_header("Three ways to explore")
    st.markdown(
        """
        <div class="hcr-grid hcr-grid-3">
            <div class="hcr-card">
                <span class="hcr-icon hcr-icon-blue">01</span>
                <h3>Upload an image</h3>
                <p>Open <strong>Character Recognition</strong>, upload a PNG, JPG or JPEG, and see the
                OpenCV preprocessing steps plus the predicted character and confidence.</p>
            </div>
            <div class="hcr-card">
                <span class="hcr-icon hcr-icon-emerald">02</span>
                <h3>Draw with your mouse</h3>
                <p>Open <strong>Drawing Pad</strong>, draw a single digit or letter, press
                <strong>Predict</strong> and use <strong>Clear</strong> to try another character.</p>
            </div>
            <div class="hcr-card">
                <span class="hcr-icon hcr-icon-violet">03</span>
                <h3>Inspect the results</h3>
                <p>Open <strong>Model Performance</strong> for training and validation accuracy, loss
                curves, the 62×62 confusion matrix and per-character precision, recall and F1.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page: Character Recognition (image upload)
# ---------------------------------------------------------------------------
def _upload_guide_cards() -> None:
    st.markdown(
        """
        <div class="hcr-grid hcr-grid-3" style="margin-top:16px;">
            <div class="hcr-card">
                <span class="hcr-icon hcr-icon-blue">ONE</span>
                <h3>One character per image</h3>
                <p>Upload a single handwritten digit or English letter. The image can be a photo,
                scan or screenshot in PNG, JPG or JPEG format.</p>
            </div>
            <div class="hcr-card">
                <span class="hcr-icon hcr-icon-emerald">INK</span>
                <h3>Clear contrast</h3>
                <p>Dark ink on a light background works best; light-on-dark images are detected and
                inverted automatically. Plain paper without ruled lines or grid marks is ideal.</p>
            </div>
            <div class="hcr-card">
                <span class="hcr-icon hcr-icon-violet">BOX</span>
                <h3>Roughly fill the frame</h3>
                <p>The character is detected, cropped, resized to 20×20 and centred on a 28×28 canvas.
                Leave a little empty space around the character and avoid heavy shadows.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_character_recognition() -> None:
    _page_header(
        "Character Recognition",
        "Upload a handwritten digit or English letter. OpenCV cleans and crops the character, "
        "then the trained CNN predicts it and reports its confidence.",
    )

    if not _model_available():
        _render_missing_model("python train.py\nstreamlit run app.py")
        return

    uploaded = st.file_uploader(
        "Upload a handwritten character image (PNG, JPG or JPEG)",
        type=list(config.ALLOWED_UPLOAD_EXTENSIONS),
        key="character_upload",
        help=f"Maximum file size: {config.MAX_UPLOAD_SIZE_MB} MB. Upload one character per image.",
    )

    if uploaded is None:
        _upload_guide_cards()
        return

    # ------------------------------------------------------------------
    # Validate the uploaded file and decode it
    # ------------------------------------------------------------------
    suffix = Path(uploaded.name).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        st.error(
            f"Unsupported file format '{suffix or 'unknown'}'. Please upload a PNG, JPG or JPEG image."
        )
        return

    try:
        raw_bytes = uploaded.getvalue()
    except Exception as exc:
        st.error(f"Could not read the uploaded file: {exc}")
        return

    if len(raw_bytes) == 0:
        st.error("The uploaded file is empty. Please choose a valid PNG, JPG or JPEG image.")
        return
    if len(raw_bytes) > config.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        st.error(
            f"The file is larger than {config.MAX_UPLOAD_SIZE_MB} MB. Please upload a smaller image."
        )
        return

    try:
        image = decode_image_bytes(raw_bytes)
    except PreprocessingError as exc:
        st.error(f"Invalid image file: {exc}")
        return
    except Exception as exc:
        st.error(f"Unexpected error while reading the image: {exc}")
        return

    # ------------------------------------------------------------------
    # Preprocess with OpenCV
    # ------------------------------------------------------------------
    try:
        preprocessing = preprocess_character(image)
    except PreprocessingError as exc:
        st.error(f"Preprocessing failed: {exc}")
        st.caption("Tips: upload one character, make sure ink contrasts with the background, and avoid blank images.")
        return
    except Exception as exc:
        st.error(f"Unexpected preprocessing error: {exc}")
        return

    # ------------------------------------------------------------------
    # Run CNN inference
    # ------------------------------------------------------------------
    try:
        with st.spinner("Running CNN prediction..."):
            model = _get_ui_model()
            class_names = _get_ui_class_names()
            from src.prediction import predict_preprocessed

            result = predict_preprocessed(
                preprocessing.normalized,
                model=model,
                class_names=class_names,
                top_k=5,
            )
    except (PreprocessingError, RuntimeError, FileNotFoundError) as exc:
        st.error(f"Prediction failed: {exc}")
        return
    except Exception as exc:
        st.error(f"Prediction failed unexpectedly: {type(exc).__name__}: {exc}")
        return

    # ------------------------------------------------------------------
    # Display: uploaded image, prediction, probabilities
    # ------------------------------------------------------------------
    st.markdown('<div style="height:6px;"></div>', unsafe_allow_html=True)
    left, right = st.columns([1.05, 1.0], gap="large")
    with left:
        with st.container(border=True):
            st.image(
                _display_rgb(image),
                caption="Uploaded image",
                width="stretch",
            )
        height, width = image.shape[:2]
        st.caption(
            f"File: {uploaded.name} · {len(raw_bytes) / 1024:.1f} KB · {width}×{height} px"
        )
    with right:
        _render_prediction_card(result)
        _render_top_predictions(result)

    _section_header(
        "Preprocessing with OpenCV",
        "Grayscale conversion → denoising → polarity detection → Otsu thresholding → "
        "connected-component noise removal → crop → 28×28 centring → normalization to [0, 1].",
    )
    _render_preprocessing_steps(preprocessing)
    st.caption(
        "Note: the model outputs probabilities over 62 classes, so similar-looking characters "
        "(for example 0/O/o, 1/l/I or 5/S/s) can be genuinely ambiguous for a single handwritten sample."
    )


# ---------------------------------------------------------------------------
# Page: Drawing Pad
# ---------------------------------------------------------------------------
def render_drawing_pad() -> None:
    _page_header(
        "Drawing Pad",
        "Draw a single digit (0–9) or English letter (A–Z, a–z) with your mouse, trackpad, "
        "stylus or finger, then press Predict. Use Clear to start a new character.",
    )

    if not _model_available():
        _render_missing_model("python train.py\nstreamlit run app.py")
        return

    left, right = st.columns([1.0, 1.08], gap="large")

    # The token changes whenever a drawing action has been handled. Streamlit
    # only sends a new render message to the iframe when its arguments change,
    # so passing this token lets the canvas reset its status after a prediction.
    result_token = str(st.session_state.get("drawing_result_token", ""))
    keep_result_on_none = bool(st.session_state.pop("drawing_keep_result_on_none", False))

    with left:
        st.markdown('<div class="hcr-panel-title">Draw your character</div>', unsafe_allow_html=True)
        component_value = _drawing_pad_component(
            key="drawing_pad",
            default=None,
            result_token=result_token,
        )

    # ------------------------------------------------------------------
    # Handle messages from the browser canvas (only once per action nonce)
    # ------------------------------------------------------------------
    rerun_needed = False
    if component_value is None:
        if not keep_result_on_none:
            # Fresh component mount (for example after navigating back to this page).
            st.session_state.pop("drawing_result", None)
            st.session_state.pop("drawing_error", None)
    elif isinstance(component_value, dict):
        nonce = str(component_value.get("nonce", ""))
        if nonce and nonce != st.session_state.get("last_drawing_nonce"):
            st.session_state["last_drawing_nonce"] = nonce
            action = component_value.get("action")
            if action == "clear":
                st.session_state.pop("drawing_result", None)
                st.session_state.pop("drawing_error", None)
            elif action == "predict":
                try:
                    drawing_image = _decode_drawing_data_url(component_value.get("image"))
                    prep = preprocess_character(drawing_image)
                    with st.spinner("Recognizing your drawing..."):
                        model = _get_ui_model()
                        class_names = _get_ui_class_names()
                        from src.prediction import predict_preprocessed

                        result = predict_preprocessed(
                            prep.normalized,
                            model=model,
                            class_names=class_names,
                            top_k=5,
                        )
                    st.session_state["drawing_result"] = {
                        "result": result,
                        "preprocess": prep,
                    }
                    st.session_state.pop("drawing_error", None)
                except Exception as exc:
                    st.session_state["drawing_error"] = f"Could not recognize the drawing: {exc}"
                    st.session_state.pop("drawing_result", None)
            # Re-render once with the new token so the canvas receives a
            # streamlit:render message and leaves the "Sending..." state.
            st.session_state["drawing_result_token"] = nonce
            st.session_state["drawing_keep_result_on_none"] = True
            rerun_needed = True

    if rerun_needed:
        st.rerun()

    with left:
        st.markdown(
            '<div class="hcr-tip-list" style="list-style:none; padding-left:0; margin-top:10px;">'
            "Use one thick, clear stroke style so the character fills most of the box. "
            "Dots on <strong>i</strong> and <strong>j</strong> are kept; tiny stray marks are filtered."
            "</div>",
            unsafe_allow_html=True,
        )

    with right:
        drawing_error = st.session_state.get("drawing_error")
        stored = st.session_state.get("drawing_result")
        if drawing_error:
            st.error(drawing_error)
        if stored:
            result = stored["result"]
            prep = stored["preprocess"]
            _render_prediction_card(result)
            _render_top_predictions(result)
            thumb_cols = st.columns(2, gap="small")
            with thumb_cols[0]:
                st.image(
                    _upscale_nearest(prep.padded),
                    caption="Centred 28×28 model input",
                    width="stretch",
                    clamp=True,
                )
            with thumb_cols[1]:
                st.image(
                    prep.cropped,
                    caption="Cropped + thresholded character",
                    width="stretch",
                    clamp=True,
                )
            x, y, w, h = prep.bounding_box
            st.caption(
                f"Bounding box: x={x}, y={y}, width={w}, height={h} px · "
                f"Background inverted: {'yes' if prep.inverted else 'no'}"
            )
        elif not drawing_error:
            st.markdown(
                """
                <div class="hcr-placeholder">
                    <h3>Your prediction will appear here</h3>
                    <p>Draw one character on the pad, then press <strong>Predict</strong>.</p>
                    <ol>
                        <li>Draw a digit or letter that fills most of the box.</li>
                        <li>Press <strong>Predict</strong> to preprocess and classify it.</li>
                        <li>Press <strong>Clear</strong> to erase the pad and try another character.</li>
                    </ol>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Page: Model Performance
# ---------------------------------------------------------------------------
def _metric_card(label: str, value: str, subtext: str) -> str:
    return (
        '<div class="hcr-metric-card">'
        f'<div class="hcr-metric-label">{_esc(label)}</div>'
        f'<div class="hcr-metric-value">{_esc(value)}</div>'
        f'<div class="hcr-metric-sub">{_esc(subtext)}</div>'
        "</div>"
    )


def _history_fallback_chart(history: dict, columns: list[str], key_prefix: str) -> None:
    """Render a simple Streamlit chart when a saved plot image is unavailable."""
    lengths = [len(history.get(column, [])) for column in columns]
    length = min(lengths) if lengths else 0
    if length == 0:
        st.info("No training history is available for this chart.")
        return
    frame = pd.DataFrame({"Epoch": np.arange(1, length + 1)})
    for column in columns:
        frame[column] = [float(v) for v in history[column][:length]]
    frame = frame.set_index("Epoch")
    frame.columns = [column.replace("_", " ").title() for column in columns]
    st.line_chart(frame)


def _load_classification_report_frame(path: Path) -> pd.DataFrame | None:
    """Load classification_report.csv with character labels forced to strings."""
    if not path.exists():
        return None
    try:
        frame = pd.read_csv(path)
        first_column = frame.columns[0]
        frame[first_column] = frame[first_column].astype(str)
        frame = frame.set_index(first_column)
        return frame
    except Exception:
        return None


def render_model_performance() -> None:
    _page_header(
        "Model Performance",
        "Training and validation accuracy, the loss curve, held-out test accuracy, the confusion "
        "matrix and per-character precision, recall and F1 scores.",
    )

    metrics = _read_json(config.METRICS_JSON_PATH)
    metadata = _metadata()

    if not _model_available():
        _render_missing_model("python train.py\nstreamlit run app.py")
        return
    if metrics is None:
        st.markdown(
            '<div class="hcr-callout"><strong>Evaluation results not found.</strong> '
            "A trained model exists, but <code>outputs/metrics.json</code> is missing. "
            "Regenerate all evaluation artifacts from the saved model without retraining.</div>",
            unsafe_allow_html=True,
        )
        st.code("python evaluate.py", language="bat")
        return

    history = metrics.get("history")
    if not isinstance(history, dict) or not history:
        history = _read_json(config.HISTORY_JSON_PATH) or {}

    # Headline metrics -----------------------------------------------------
    test_acc = _safe_float(metrics.get("test_accuracy"))
    test_loss = _safe_float(metrics.get("test_loss"))
    macro_f1 = _safe_float(metrics.get("macro_f1"))
    num_test = int(metrics.get("num_test_samples") or metadata.get("test_samples") or 0)

    train_acc = _safe_float(metrics.get("final_train_accuracy"))
    if train_acc is None and history.get("accuracy"):
        train_acc = float(history["accuracy"][-1])
    val_acc = _safe_float(metrics.get("final_val_accuracy"))
    if val_acc is None and history.get("val_accuracy"):
        val_acc = float(history["val_accuracy"][-1])
    best_val = _safe_float(metrics.get("best_val_accuracy"))
    val_curve = history.get("val_accuracy") or []
    if best_val is None and val_curve:
        best_val = float(max(val_curve))
    best_epoch = (int(np.argmax(val_curve)) + 1) if val_curve else None

    train_split = metadata.get("train_samples")
    train_sub = f"Final epoch · {int(train_split):,} training images" if train_split else "Final epoch"
    if best_val is not None and best_epoch is not None:
        val_sub = f"Best {best_val * 100:.2f}% · epoch {best_epoch}"
    else:
        val_sub = "Held-out validation split"
    cards = [
        _metric_card(
            "Training accuracy",
            f"{train_acc * 100:.2f}%" if train_acc is not None else "—",
            train_sub,
        ),
        _metric_card(
            "Validation accuracy",
            f"{val_acc * 100:.2f}%" if val_acc is not None else "—",
            val_sub,
        ),
        _metric_card(
            "Test accuracy",
            f"{test_acc * 100:.2f}%" if test_acc is not None else "—",
            f"{num_test:,} held-out test images" if num_test else "Held-out test set",
        ),
        _metric_card(
            "Macro F1 score",
            f"{macro_f1 * 100:.2f}%" if macro_f1 is not None else "—",
            "Unweighted mean across 62 classes",
        ),
        _metric_card(
            "Test loss",
            f"{test_loss:.4f}" if test_loss is not None else "—",
            "Sparse categorical cross-entropy",
        ),
    ]
    # Five columns; use a responsive flex wrapper so cards stay aligned.
    metric_columns = st.columns(5, gap="small")
    for column, card_html in zip(metric_columns, cards):
        with column:
            st.markdown(card_html, unsafe_allow_html=True)

    evaluated_at = metrics.get("evaluated_at_utc")
    epochs_done = metrics.get("epochs_trained") or metadata.get("epochs_completed")
    detail_bits = []
    if epochs_done:
        detail_bits.append(f"{int(epochs_done)} epochs trained")
    if metrics.get("weighted_f1") is not None:
        detail_bits.append(f"weighted F1 {float(metrics['weighted_f1']) * 100:.2f}%")
    if metrics.get("test_error_rate") is not None:
        detail_bits.append(f"error rate {float(metrics['test_error_rate']) * 100:.2f}%")
    if detail_bits:
        st.caption(" · ".join(detail_bits) + (f" · evaluated {evaluated_at}" if evaluated_at else ""))

    # Tabs -----------------------------------------------------------------
    tab_curves, tab_confusion, tab_per_class, tab_examples = st.tabs(
        ["Training Curves", "Confusion Matrix", "Per-Class Metrics", "Test Examples"]
    )

    with tab_curves:
        _section_header(
            "Accuracy and loss over epochs",
            "The blue/green accuracy curves show how well the model fits the training data and "
            "generalizes to the validation split. The loss curves track optimization progress.",
        )
        curve_col_1, curve_col_2 = st.columns(2, gap="large")
        with curve_col_1:
            if config.ACCURACY_PLOT_PATH.exists():
                st.image(str(config.ACCURACY_PLOT_PATH), width="stretch")
            else:
                _history_fallback_chart(history, ["accuracy", "val_accuracy"], "accuracy")
        with curve_col_2:
            if config.LOSS_PLOT_PATH.exists():
                st.image(str(config.LOSS_PLOT_PATH), width="stretch")
            else:
                _history_fallback_chart(history, ["loss", "val_loss"], "loss")

        if history.get("loss"):
            epochs = len(history["loss"])
            history_frame = pd.DataFrame({"Epoch": np.arange(1, epochs + 1)})
            if history.get("accuracy"):
                history_frame["Train accuracy (%)"] = [round(v * 100, 2) for v in history["accuracy"]]
            if history.get("val_accuracy"):
                history_frame["Validation accuracy (%)"] = [round(v * 100, 2) for v in history["val_accuracy"]]
            if history.get("loss"):
                history_frame["Train loss"] = [round(v, 4) for v in history["loss"]]
            if history.get("val_loss"):
                history_frame["Validation loss"] = [round(v, 4) for v in history["val_loss"]]
            with st.expander("Epoch-by-epoch training history"):
                st.dataframe(history_frame, hide_index=True, width="stretch")

    with tab_confusion:
        _section_header(
            "Confusion matrix on the held-out test set",
            "Rows are true characters and columns are predicted characters. Colours and diagonal "
            "numbers show per-class recall; off-diagonal cells labelled ≥ 0.05 reveal the main "
            "confusions between similar-looking characters.",
        )
        if config.CONFUSION_MATRIX_PATH.exists():
            st.image(str(config.CONFUSION_MATRIX_PATH), width="stretch")
            st.caption(
                "With 62 characters the grid is dense: zoom in to read individual cells. "
                "Exact counts for every true/predicted pair are available for download."
            )
        else:
            st.info("Confusion matrix image not found. Run `python evaluate.py` to regenerate it.")

        counts_path = config.CONFUSION_MATRIX_COUNTS_PATH
        if counts_path.exists():
            try:
                counts = pd.read_csv(counts_path, index_col=0).to_numpy(dtype=np.int64)
                if counts.shape == (len(config.CLASS_NAMES), len(config.CLASS_NAMES)):
                    row_totals = counts.sum(axis=1, keepdims=True)
                    pairs = []
                    for true_idx in range(len(config.CLASS_NAMES)):
                        for pred_idx in range(len(config.CLASS_NAMES)):
                            if true_idx == pred_idx:
                                continue
                            count = int(counts[true_idx, pred_idx])
                            if count > 0:
                                total = int(row_totals[true_idx, 0])
                                pairs.append(
                                    {
                                        "True character": config.CLASS_NAMES[true_idx],
                                        "Predicted as": config.CLASS_NAMES[pred_idx],
                                        "Count": count,
                                        "% of true class": round(count / total * 100, 2) if total else 0.0,
                                    }
                                )
                    pairs.sort(key=lambda row: row["Count"], reverse=True)
                    st.markdown('<div class="hcr-panel-title" style="margin-top:14px;">Most frequent confusions</div>', unsafe_allow_html=True)
                    st.dataframe(pd.DataFrame(pairs[:12]), hide_index=True, width="stretch")
            except Exception:
                st.info("Confusion-matrix counts could not be loaded for the top-confusions table.")

        download_cols = st.columns(2)
        with download_cols[0]:
            if config.CONFUSION_MATRIX_PATH.exists():
                st.download_button(
                    "Download confusion matrix (PNG)",
                    data=config.CONFUSION_MATRIX_PATH.read_bytes(),
                    file_name="confusion_matrix.png",
                    mime="image/png",
                    key="download_confusion_png",
                    width="stretch",
                )
        with download_cols[1]:
            if counts_path.exists():
                st.download_button(
                    "Download confusion counts (CSV)",
                    data=counts_path.read_bytes(),
                    file_name="confusion_matrix_counts.csv",
                    mime="text/csv",
                    key="download_confusion_csv",
                    width="stretch",
                )

    with tab_per_class:
        _section_header(
            "Per-character precision, recall and F1",
            "Filter by character group to inspect class-level performance. Rare lowercase letters "
            "are typically harder than digits because they have fewer training examples and more "
            "visually similar shapes.",
        )
        report_frame = _load_classification_report_frame(config.CLASSIFICATION_REPORT_PATH)
        if report_frame is None:
            st.info("Classification report not found. Run `python evaluate.py` to regenerate it.")
        else:
            group_options = {
                "All 62 characters": config.CLASS_NAMES,
                "Digits (0–9)": config.CLASS_NAMES[:10],
                "Uppercase (A–Z)": config.CLASS_NAMES[10:36],
                "Lowercase (a–z)": config.CLASS_NAMES[36:],
            }
            selected_group = st.radio(
                "Character group",
                list(group_options.keys()),
                horizontal=True,
                key="per_class_group",
            )
            group_chars = [c for c in group_options[selected_group] if c in report_frame.index]
            if not group_chars:
                st.info("No metrics are available for this character group.")
            else:
                rows = []
                for character in group_chars:
                    row = report_frame.loc[character]
                    rows.append(
                        {
                            "Character": character,
                            "Precision (%)": round(float(row["precision"]) * 100.0, 2),
                            "Recall (%)": round(float(row["recall"]) * 100.0, 2),
                            "F1-score (%)": round(float(row["f1-score"]) * 100.0, 2),
                            "Support": int(float(row["support"])),
                        }
                    )
                group_frame = pd.DataFrame(rows)
                st.dataframe(
                    group_frame,
                    hide_index=True,
                    width="stretch",
                    height=310,
                    column_config={
                        "Character": st.column_config.TextColumn("Character", width="small"),
                        "Precision (%)": st.column_config.NumberColumn("Precision (%)", format="%.2f%%"),
                        "Recall (%)": st.column_config.NumberColumn("Recall (%)", format="%.2f%%"),
                        "F1-score (%)": st.column_config.NumberColumn("F1-score (%)", format="%.2f%%"),
                        "Support": st.column_config.NumberColumn("Support", format="%d"),
                    },
                )
                chart_frame = group_frame.set_index("Character")[
                    ["Precision (%)", "Recall (%)", "F1-score (%)"]
                ]
                st.markdown('<div class="hcr-panel-title" style="margin-top:14px;">Precision, recall and F1 by character (%)</div>', unsafe_allow_html=True)
                st.bar_chart(chart_frame, height=310, stack=False)

                average_f1 = float(group_frame["F1-score (%)"].mean())
                weakest = group_frame.sort_values("F1-score (%)").head(min(5, len(group_frame)))
                weakest_pairs = [
                    f"{row['Character']} ({row['F1-score (%)']:.1f}%)"
                    for _, row in weakest.iterrows()
                ]
                st.caption(
                    f"Mean F1 in this group: {average_f1:.2f}% · Lowest F1: "
                    + ", ".join(weakest_pairs)
                )
                st.download_button(
                    "Download full classification report (CSV)",
                    data=config.CLASSIFICATION_REPORT_PATH.read_bytes(),
                    file_name="classification_report.csv",
                    mime="text/csv",
                    key="download_classification_csv",
                    width="stretch",
                )

    with tab_examples:
        _section_header(
            "Sample predictions on unseen test images",
            "Each panel shows a held-out test image with the predicted character and confidence "
            "above the true label. Green titles are correct predictions; red titles are errors.",
        )
        if config.SAMPLE_PREDICTIONS_PATH.exists():
            st.image(str(config.SAMPLE_PREDICTIONS_PATH), width="stretch")
            st.download_button(
                "Download sample predictions (PNG)",
                data=config.SAMPLE_PREDICTIONS_PATH.read_bytes(),
                file_name="sample_predictions.png",
                mime="image/png",
                key="download_samples_png",
                width="stretch",
            )
        else:
            st.info("Sample predictions image not found. Run `python evaluate.py` to regenerate it.")

    # Architecture and training details -----------------------------------
    with st.expander("Model architecture and training configuration"):
        arch_text = metadata.get("architecture") or (
            "Input(28,28,1) → Conv2D blocks (24, 48, 96 filters) + BatchNorm + ReLU + MaxPool → "
            "Flatten → Dropout → Dense(128, ReLU) → Dropout → Dense(62, Softmax)"
        )
        st.markdown("**CNN architecture**")
        st.code(arch_text, language="text")
        detail_rows = [
            ("Datasets", ", ".join(metadata.get("datasets", [])) or "MNIST + EMNIST ByClass"),
            ("Classes", f"{metadata.get('num_classes', 62)} (0–9, A–Z, a–z)"),
            ("Input shape", str(metadata.get("input_shape", [28, 28, 1]))),
            ("Training pool before cap", f"{int(metadata.get('training_pool_before_cap', 0)):,}" if metadata.get("training_pool_before_cap") else "—"),
            ("Max samples per class (cap)", f"{int(metadata.get('max_train_per_class', 0)):,}" if metadata.get("max_train_per_class") else "No cap (full data)"),
            ("Training samples", f"{int(metadata.get('train_samples', 0)):,}" if metadata.get("train_samples") else "—"),
            ("Validation samples", f"{int(metadata.get('validation_samples', 0)):,}" if metadata.get("validation_samples") else "—"),
            ("Test samples", f"{int(metadata.get('test_samples', 0)):,}" if metadata.get("test_samples") else "—"),
            ("Epochs completed / requested", f"{metadata.get('epochs_completed', '—')} / {metadata.get('epochs_requested', '—')}"),
            ("Batch size / initial learning rate", f"{metadata.get('batch_size', '—')} / {metadata.get('initial_learning_rate', '—')}"),
            ("Data augmentation", "On (rotation, translation, zoom)" if metadata.get("augmentation", True) else "Off"),
            ("Trained at (UTC)", metadata.get("trained_at_utc", "—")),
            ("TensorFlow version", metadata.get("tensorflow_version", metrics.get("tensorflow_version", "—"))),
        ]
        details_frame = pd.DataFrame(detail_rows, columns=["Setting", "Value"])
        st.dataframe(details_frame, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Main routing
# ---------------------------------------------------------------------------
def main() -> None:
    page = _render_sidebar()
    if page == NAV_HOME:
        render_home()
    elif page == NAV_RECOGNITION:
        render_character_recognition()
    elif page == NAV_DRAWING:
        render_drawing_pad()
    elif page == NAV_PERFORMANCE:
        render_model_performance()
    else:  # pragma: no cover - defensive fallback
        st.error("Unknown page selected.")

    st.markdown(
        """
        <div class="hcr-footer">
            <span>Handwritten Character Recognition · CNN trained from scratch</span>
            <span>62 classes: 0–9 · A–Z · a–z</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
