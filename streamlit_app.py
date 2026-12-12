"""Streamlit UI for the multi-agent RAG chatbot (deployable on Streamlit Community Cloud).

It mirrors the React frontend (frontend/src): the same login screen, the sidebar with Documents / Pipeline / Settings
tabs, the live agent-pipeline tracker, live document-ingestion cards and the composer's Web search switch.

Runs the backend pipeline in-process — no FastAPI server needed:
    Memory -> Planner -> RAG / Web -> Verifier -> Synthesizer

Configuration comes from backend/.env locally, or from Streamlit secrets on Streamlit Cloud
(see .streamlit/secrets.toml.example). Run locally with:  streamlit run streamlit_app.py
"""
import asyncio
import html
import os
import queue
import re
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

# ---------------------------------------------------------------- setup
# Streamlit Cloud secrets -> environment variables, before the backend reads its settings.
try:
    for key, value in st.secrets.items():
        if isinstance(value, (str, int, float, bool)):
            os.environ.setdefault(key.upper(), str(value))
except Exception:  # no secrets file locally: backend/.env is used instead
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent / "backend"))

from app import memory  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.pipeline import run_pipeline  # noqa: E402
from app.rag.loaders import SUPPORTED_EXTENSIONS, extract_text  # noqa: E402
from app.rag.models import reranker  # noqa: E402
from app.rag.store import get_store  # noqa: E402
from app.users import AuthError, create_account, login  # noqa: E402

settings = get_settings()
TITLE = "Research Assistant"

st.set_page_config(page_title=TITLE, page_icon="✦", layout="wide", initial_sidebar_state="expanded")

# ---------------------------------------------------------------- icons (same set as frontend/src/components/Icons.jsx)
ICON_PATHS = {
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M16 13H8M16 17H8M10 9H8"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m17 8-5-5-5 5M12 3v12"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
    "globe": '<circle cx="12" cy="12" r="10"/><path d="M2 12h20M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "x": '<path d="M18 6 6 18M6 6l12 12"/>',
    "alert": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0zM12 9v4M12 17h.01"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.7-4 3-9 3s-9-1.3-9-3M3 5v14c0 1.7 4 3 9 3s9-1.3 9-3V5"/>',
    "compass": '<circle cx="12" cy="12" r="10"/><path d="m16.2 7.8-2.1 6.3-6.3 2.1 2.1-6.3z"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "pen": '<path d="M12 20h9M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/>',
    "branch": '<circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="6" r="3"/><path d="M6 9v6M18 9a9 9 0 0 1-9 9"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5M2 12l10 5 10-5"/>',
    "sliders": '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/>',
    "chevron": '<path d="m6 9 6 6 6-6"/>',
    "sparkles": '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9zM19 15l.9 2.1L22 18l-2.1.9L19 21l-.9-2.1L16 18l2.1-.9zM5 3l.6 1.4L7 5l-1.4.6L5 7l-.6-1.4L3 5l1.4-.6z"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "minus": '<path d="M5 12h14"/>',
    "bookmark": '<path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z"/>',
}


def icon(name: str, size: int = 16, stroke: float = 2, cls: str = "") -> str:
    return (
        f'<svg class="icon {cls}" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICON_PATHS[name]}</svg>'
    )


def esc(text) -> str:
    """HTML-escape text for the custom markup (and stop "$" from being read as LaTeX)."""
    return html.escape(str(text or "")).replace("$", "&#36;")


def show_html(markup: str, target=None) -> None:
    (target or st).markdown(markup, unsafe_allow_html=True)


# ---------------------------------------------------------------- styles (ported from frontend/src/styles.css)
st.markdown(
    """
<style>
:root {
  --bg: #ffffff; --sidebar: #f8f9fb; --surface: #ffffff; --surface-2: #f8f9fb; --surface-3: #f1f3f6;
  --border: #e6e8ec; --border-strong: #d3d7de;
  --text: #0f172a; --text-2: #334155; --text-3: #64748b; --text-4: #94a3b8;
  --ink: #0f172a; --primary: #2563eb; --primary-soft: #eff4ff; --primary-border: #c7d7fe;
  --good: #15803d; --good-soft: #effaf3; --good-border: #b7e4c7;
  --warn: #b45309; --warn-soft: #fff8eb; --warn-border: #fcd9a1;
  --bad: #b91c1c; --bad-soft: #fef2f2; --bad-border: #fbcaca;
  --radius: 10px; --shadow-sm: 0 1px 2px rgba(15,23,42,.05);
  --shadow: 0 1px 3px rgba(15,23,42,.07), 0 1px 2px rgba(15,23,42,.04);
  --shadow-lg: 0 10px 30px -12px rgba(15,23,42,.18), 0 2px 6px rgba(15,23,42,.04);
}
/* ---------- Streamlit chrome ---------- */
[data-testid="stAppDeployButton"], [data-testid="stDecoration"] { display: none; }
[data-testid="stAppViewContainer"] { background: var(--bg); }
[data-testid="stSidebar"] { background: var(--sidebar); border-right: 1px solid var(--border); min-width: 340px; max-width: 340px; }
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 0.5rem 14px 1.5rem; }
/* Streamlit pulls markdown up by 1rem to hide a trailing <p> margin; our HTML blocks have none. */
[data-testid="stMarkdownContainer"]:has(> div:only-child, > details:only-child) { margin-bottom: 0 !important; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.6rem; }
[data-testid="stMainBlockContainer"] { max-width: 840px; padding-top: 3.2rem; padding-bottom: 2rem; }
[data-testid="stBottomBlockContainer"] { max-width: 840px; padding-bottom: 0.6rem; }
[data-testid="stChatInput"] { border-radius: 16px; box-shadow: var(--shadow-lg); }
.icon { flex-shrink: 0; }
.truncate { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; }
.muted { color: var(--text-3); }
.small { font-size: 12px; }
.spinner { width: 14px; height: 14px; border-radius: 50%; border: 2px solid var(--primary-border); border-top-color: var(--primary); animation: ra-spin .7s linear infinite; flex-shrink: 0; display: inline-block; }
.spinner.sm { width: 10px; height: 10px; border-width: 1.5px; }
@keyframes ra-spin { to { transform: rotate(360deg); } }
@keyframes ra-pulse { 50% { opacity: .35; } }
@keyframes ra-bounce { 0%, 60%, 100% { transform: translateY(0); opacity: .5; } 30% { transform: translateY(-4px); opacity: 1; } }
.alert-error { display: flex; gap: 8px; align-items: center; padding: 9px 12px; border-radius: 8px; font-size: 13px; margin-top: 10px; background: var(--bad-soft); color: var(--bad); border: 1px solid var(--bad-border); }

/* ---------- Sidebar ---------- */
.brand { display: flex; align-items: center; gap: 10px; padding: 4px 2px 6px; }
.brand-mark { width: 30px; height: 30px; border-radius: 8px; display: grid; place-items: center; color: #fff; background: var(--ink); }
.brand-name { font-weight: 600; font-size: 14.5px; letter-spacing: -0.01em; color: var(--text); line-height: 1.3; }
.brand-sub { font-size: 12px; color: var(--text-3); }
.st-key-sidebar_tabs .stElementContainer, .st-key-auth_tabs .stElementContainer,
.st-key-sidebar_tabs [data-testid="stButtonGroup"], .st-key-auth_tabs [data-testid="stButtonGroup"] { width: 100% !important; }
.st-key-sidebar_tabs [role="radiogroup"], .st-key-auth_tabs [role="radiogroup"] { width: 100% !important; max-width: none !important; box-sizing: border-box; margin: 0 !important; display: flex; background: var(--surface-3); border: 1px solid var(--border); border-radius: 9px; padding: 3px; gap: 2px; }
.st-key-sidebar_tabs button, .st-key-auth_tabs button { flex: 1; border: none !important; background: transparent !important; color: var(--text-3) !important; border-radius: 7px !important; min-height: 32px; font-size: 12.5px; }
.st-key-sidebar_tabs button, .st-key-auth_tabs button { padding: 4px 6px !important; min-width: 0; }
.st-key-sidebar_tabs button p, .st-key-auth_tabs button p { font-size: 12.5px; white-space: nowrap; }
.st-key-sidebar_tabs button[aria-checked="true"], .st-key-sidebar_tabs button[kind="segmented_controlActive"],
.st-key-auth_tabs button[aria-checked="true"], .st-key-auth_tabs button[kind="segmented_controlActive"] { background: var(--surface) !important; color: var(--text) !important; box-shadow: var(--shadow); }
.panel { display: flex; flex-direction: column; }
.section-head { display: flex; align-items: center; gap: 8px; margin: 14px 0 4px; font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; color: var(--text-3); }
.section-head .muted { text-transform: none; letter-spacing: 0; font-weight: 400; margin-left: auto; font-size: 12px; }
.empty-note { display: flex; flex-direction: column; align-items: center; text-align: center; gap: 6px; padding: 28px 16px; color: var(--text-3); font-size: 13px; border: 1px dashed var(--border); border-radius: var(--radius); }
.empty-note strong { color: var(--text); font-weight: 600; }

/* Documents: upload dropzone */
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] { border: 1.5px dashed var(--border-strong); border-radius: var(--radius); background: var(--surface-2); flex-direction: column; gap: 8px; padding: 18px 12px; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover { border-color: var(--primary); background: var(--primary-soft); }

/* Documents: live ingestion cards */
.ingest { border: 1px solid var(--border); border-radius: var(--radius); background: var(--surface); box-shadow: var(--shadow-sm); overflow: hidden; }
.ingest.running { border-color: var(--primary-border); }
.ingest.done { border-color: var(--good-border); }
.ingest.error { border-color: var(--bad-border); }
.ingest summary { list-style: none; cursor: pointer; }
.ingest summary::-webkit-details-marker { display: none; }
.ingest-head { display: flex; align-items: center; gap: 10px; padding: 9px 10px 9px 12px; }
.ingest-icon { width: 24px; height: 24px; border-radius: 50%; display: grid; place-items: center; flex-shrink: 0; background: var(--primary-soft); color: var(--primary); }
.ingest.done .ingest-icon { background: var(--good); color: #fff; }
.ingest.error .ingest-icon { background: var(--bad); color: #fff; }
.ingest-title { display: flex; flex-direction: column; min-width: 0; flex: 1; font-size: 13px; font-weight: 500; color: var(--text); }
.ingest-title small { font-size: 11px; font-weight: 400; color: var(--text-3); }
.ingest .chev { color: var(--text-3); transition: transform .15s; }
.ingest[open] .chev { transform: rotate(180deg); }
.ingest-error { margin: 0 12px 10px; padding: 7px 10px; border-radius: 7px; background: var(--bad-soft); color: var(--bad); font-size: 12px; }
.ingest-steps { list-style: none; margin: 0; padding: 4px 12px 12px 14px; border-top: 1px solid var(--surface-3); }
.istep { display: flex; gap: 10px; position: relative; padding-top: 8px; margin: 0; }
.istep:not(:last-child)::after { content: ""; position: absolute; left: 8px; top: 28px; bottom: -8px; width: 2px; background: var(--surface-3); }
.istep.done:not(:last-child)::after { background: var(--good-border); }
.istep-node { width: 18px; height: 18px; border-radius: 50%; display: grid; place-items: center; flex-shrink: 0; border: 1.5px solid var(--border-strong); background: var(--surface); color: var(--text-4); }
.istep.running .istep-node { border-color: var(--primary); background: var(--primary-soft); }
.istep.done .istep-node { border-color: var(--good); background: var(--good); color: #fff; }
.istep.error .istep-node { border-color: var(--bad); background: var(--bad); color: #fff; }
.istep.skipped .istep-node { border-style: dashed; }
.istep-body { flex: 1; min-width: 0; }
.istep-title { display: flex; justify-content: space-between; gap: 8px; font-size: 12px; font-weight: 500; color: var(--text); line-height: 18px; }
.istep.pending .istep-title, .istep.skipped .istep-title { color: var(--text-4); font-weight: 400; }
.istep-time { color: var(--text-3); font-weight: 400; }
.istep-detail { font-size: 11px; color: var(--text-3); overflow-wrap: anywhere; }
.istep.running .istep-detail { color: var(--primary); }
.ibar { height: 4px; margin-top: 4px; border-radius: 99px; background: var(--surface-3); overflow: hidden; }
.ibar-fill { height: 100%; border-radius: 99px; background: var(--primary); }

/* Documents: library */
.doc { display: flex; align-items: center; gap: 10px; padding: 4px 2px; }
.doc-meta { display: flex; flex-direction: column; min-width: 0; flex: 1; }
.doc-name { font-weight: 500; font-size: 13px; color: var(--text); }
.doc-sub { font-size: 12px; color: var(--text-3); }
.file-badge { width: 34px; height: 38px; border-radius: 6px; display: grid; place-items: end center; padding-bottom: 5px; font-size: 9px; font-weight: 700; letter-spacing: .02em; flex-shrink: 0; background: var(--surface-3); color: var(--text-2); border: 1px solid var(--border); box-sizing: border-box; }
.file-badge.pdf { background: #fef3f2; color: #b42318; border-color: #fecdca; }
.file-badge.md { background: #eef2ff; color: #4338ca; border-color: #c7d2fe; }
.file-badge.csv { background: #ecfdf3; color: #067647; border-color: #abefc6; }
.file-badge.json { background: #fffaeb; color: #b54708; border-color: #fedf89; }
.file-badge.html { background: #fdf2fa; color: #c11574; border-color: #fcceee; }
[data-testid="stSidebar"] [class*="st-key-doc-"] { align-items: center; }
[class*="st-key-yes-"] button { background: var(--bad); border-color: var(--bad); color: #fff; }
[class*="st-key-yes-"] button:hover { background: #991b1b; border-color: #991b1b; color: #fff; }

/* Pipeline */
.run-head { padding: 14px; border: 1px solid var(--border); border-radius: var(--radius); background: var(--surface-2); }
.run-status { display: flex; align-items: center; justify-content: space-between; }
.run-time { display: inline-flex; align-items: center; gap: 4px; font-size: 12px; color: var(--text-3); }
.run-question { margin: 10px 0 8px !important; font-weight: 500; font-size: 13px; color: var(--text); display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
.run-tags { display: flex; gap: 6px; flex-wrap: wrap; }
.tag { display: inline-flex; align-items: center; gap: 4px; font-size: 11px; color: var(--text-2); background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 1px 7px; }
.tag-blocked { background: var(--bad-soft); border-color: var(--bad-border); color: var(--bad); }
.tag-fast { background: var(--primary-soft); border-color: var(--primary-border); color: var(--primary); }
.badge { display: inline-flex; align-items: center; gap: 4px; border-radius: 999px; padding: 2px 9px; font-size: 12px; font-weight: 500; border: 1px solid transparent; white-space: nowrap; }
.badge-good { background: var(--good-soft); color: var(--good); border-color: var(--good-border); }
.badge-bad { background: var(--bad-soft); color: var(--bad); border-color: var(--bad-border); }
.badge-neutral { background: var(--surface-3); color: var(--text-2); border-color: var(--border); }
.badge-live { background: var(--primary-soft); color: var(--primary); border-color: var(--primary-border); }
.live-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--primary); animation: ra-pulse 1.2s ease-in-out infinite; display: inline-block; }
.stepper { list-style: none; padding: 0 !important; margin: 18px 0 0 !important; }
.step { display: flex; gap: 12px; margin: 0 !important; padding: 0 !important; }
.step-rail { display: flex; flex-direction: column; align-items: center; }
.step-node { width: 28px; height: 28px; border-radius: 50%; display: grid; place-items: center; flex-shrink: 0; box-sizing: border-box; background: var(--surface); border: 1.5px solid var(--border-strong); color: var(--text-4); }
.step-line { flex: 1; width: 2px; min-height: 16px; background: var(--border); margin: 4px 0; border-radius: 2px; }
.step.running .step-node { border-color: var(--primary); background: var(--primary-soft); box-shadow: 0 0 0 4px var(--primary-soft); }
.step.done .step-node { border-color: var(--good); background: var(--good); color: #fff; }
.step.done .step-line { background: var(--good-border); }
.step.warning .step-node { border-color: var(--warn); background: var(--warn-soft); color: var(--warn); }
.step.error .step-node, .step.blocked .step-node { border-color: var(--bad); background: var(--bad); color: #fff; }
.step.skipped .step-node, .step.stopped .step-node { border-style: dashed; }
.step.skipped .step-title, .step.skipped .step-desc { color: var(--text-4); }
.step-body { flex: 1; min-width: 0; padding-bottom: 18px; }
.step-title { display: flex; align-items: center; justify-content: space-between; font-weight: 600; font-size: 13px; padding-top: 4px; color: var(--text); }
.step.pending .step-title, .step.skipped .step-title { color: var(--text-3); font-weight: 500; }
.step-time { font-size: 12px; font-weight: 500; color: var(--text-3); }
.step-desc { font-size: 12px; color: var(--text-3); margin-top: 1px; }
.status-text.running { color: var(--primary); font-weight: 500; }
.status-text.done { color: var(--good); }
.status-text.warning { color: var(--warn); }
.status-text.error, .status-text.blocked { color: var(--bad); }
.step-card { margin-top: 8px; padding: 10px; border-radius: 8px; background: var(--surface-2); border: 1px solid var(--border); font-size: 12px; display: flex; flex-direction: column; gap: 6px; color: var(--text-2); }
.card-label { font-size: 11px; font-weight: 600; color: var(--text-3); text-transform: uppercase; letter-spacing: .05em; }
.issues-text { margin: 0 !important; color: var(--text-2); font-size: 12px; }
.verdict-row { display: flex; align-items: center; gap: 8px; }
.verdict { text-transform: capitalize; font-weight: 600; padding: 1px 8px; border-radius: 6px; font-size: 12px; }
.verdict.good { background: var(--good-soft); color: var(--good); }
.verdict.warn { background: var(--warn-soft); color: var(--warn); }
.verdict.bad { background: var(--bad-soft); color: var(--bad); }
.meter { display: flex; align-items: center; gap: 8px; color: var(--text-2); }
.meter-track { flex: 1; height: 6px; background: var(--surface-3); border-radius: 99px; overflow: hidden; }
.meter-fill { height: 100%; border-radius: 99px; }
.meter-fill.good { background: var(--good); }
.meter-fill.warn { background: #f79009; }
.meter-fill.bad { background: var(--bad); }
.checks { display: flex; gap: 6px; flex-wrap: wrap; }
.check { display: inline-flex; align-items: center; gap: 3px; font-size: 11px; font-weight: 500; padding: 1px 7px; border-radius: 6px; }
.check.ok { background: var(--good-soft); color: var(--good); }
.check.fail { background: var(--bad-soft); color: var(--bad); }
.event-log { list-style: none; padding: 8px 0 !important; margin: 0 !important; border: 1px solid var(--border); border-radius: 8px; background: var(--surface-2); max-height: 220px; overflow-y: auto; font-size: 12px; }
.event-log li { display: grid; grid-template-columns: 44px 72px 1fr; gap: 6px; padding: 3px 10px; margin: 0 !important; }
.ev-time { color: var(--text-4); }
.ev-stage { color: var(--text-3); text-transform: capitalize; }
.ev-text { color: var(--text-2); overflow-wrap: anywhere; }
.event-log li.error .ev-text, .event-log li.blocked .ev-text { color: var(--bad); }
.event-log li.done .ev-text { color: var(--text); }

/* Settings */
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px; box-shadow: var(--shadow-sm); }
.card-title { display: flex; align-items: center; gap: 8px; margin: 0 0 6px !important; padding: 0 !important; font-size: 12px !important; line-height: 1.4 !important; font-weight: 600; color: var(--text); letter-spacing: .01em; }
.card-meta { margin-left: auto; font-weight: 400; color: var(--text-3); }
.card-desc { margin: 0 0 4px !important; font-size: 12px !important; color: var(--text-3); line-height: 1.5; }
[data-testid="stSidebar"] .stToggle p { font-size: 13px; font-weight: 500; }
.status-row, .model-row { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 6px 0; font-size: 13px; color: var(--text-2); }
.status-row + .status-row, .model-row + .model-row { border-top: 1px solid var(--surface-3); }
.status-chip { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 500; color: var(--text-3); }
.status-chip .dot, .status .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--text-4); display: inline-block; }
.status-chip.good { color: var(--good); } .status-chip.good .dot { background: #22c55e; }
.status-chip.bad { color: var(--bad); } .status-chip.bad .dot { background: #ef4444; }
.model-value { display: inline-flex; align-items: center; gap: 6px; min-width: 0; }
.model-value code { font-size: 11.5px; color: var(--text); background: var(--surface-3); padding: 2px 7px; border-radius: 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 170px; }
.provider { font-size: 10.5px; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; padding: 1px 6px; border-radius: 5px; background: var(--primary-soft); color: var(--primary); }
.provider.ollama { background: #f3effe; color: #6d28d9; }
.memory-list { margin: 0 0 6px !important; padding-left: 16px !important; font-size: 12px; color: var(--text-2); }
.memory-list li { margin: 0 0 3px !important; }
.settings-foot { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; margin: 2px 2px 0; font-size: 11.5px; color: var(--text-4); }
.settings-foot code { background: var(--surface-3); padding: 1px 5px; border-radius: 4px; }
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] { border-radius: 12px; background: var(--surface); }

/* Account footer */
.account { display: flex; align-items: center; gap: 10px; padding: 12px 2px 0; border-top: 1px solid var(--border); margin-top: 8px; }
.account-avatar { width: 30px; height: 30px; border-radius: 50%; display: grid; place-items: center; flex-shrink: 0; background: var(--ink); color: #fff; font-size: 13px; font-weight: 600; }
.account-text { display: flex; flex-direction: column; min-width: 0; flex: 1; line-height: 1.3; }
.account-email { font-size: 13px; font-weight: 500; color: var(--text); }
.account-sub { font-size: 11.5px; color: var(--text-3); }
.st-key-logout button:hover { background: var(--bad-soft); border-color: var(--bad-border); color: var(--bad); }

/* ---------- Main: top bar ---------- */
.topbar-title { display: flex; align-items: center; gap: 12px; min-height: 40px; }
.topbar-title h1 { font-size: 16px !important; font-weight: 600; margin: 0 !important; padding: 0 !important; letter-spacing: -0.01em; color: var(--text); }
.status { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--text-3); border: 1px solid var(--border); border-radius: 999px; padding: 2px 9px; background: var(--surface); }
.status.good .dot { background: #22c55e; }
.status.warn { color: var(--warn); border-color: var(--warn-border); background: var(--warn-soft); }
.status.warn .dot { background: #f79009; }
.st-key-topbar { border-bottom: 1px solid var(--border); padding-bottom: 10px; }

/* ---------- Main: welcome + suggestions ---------- */
.welcome { max-width: 680px; margin: 0 auto; padding: 10vh 0 16px; text-align: center; }
.welcome-mark { width: 44px; height: 44px; margin: 0 auto 18px; border-radius: 12px; display: grid; place-items: center; color: #fff; background: var(--ink); box-shadow: var(--shadow-lg); }
.welcome h2 { margin: 0 0 8px; padding: 0 !important; font-size: 26px; font-weight: 600; letter-spacing: -0.025em; color: var(--text); }
.welcome p { margin: 0 auto !important; color: var(--text-3); max-width: 480px; font-size: 14.5px; }
.st-key-suggestions { max-width: 680px; margin: 0 auto; }
.st-key-suggestions button { justify-content: flex-start; text-align: left; align-items: flex-start; padding: 13px 14px; border-radius: 12px; border: 1px solid var(--border); background: var(--surface); min-height: 76px; height: 100%; }
.st-key-suggestions button > div { justify-content: flex-start; width: 100%; }
.st-key-suggestions button:hover { border-color: var(--border-strong); background: var(--surface-2); box-shadow: var(--shadow); color: var(--text); }
.st-key-suggestions button p { font-size: 12.5px; color: var(--text-3); line-height: 1.45; text-align: left; }
.st-key-suggestions button p strong { font-size: 13px; color: var(--text); }

/* ---------- Main: messages ---------- */
.msg-user { display: flex; justify-content: flex-end; margin: 10px 0 4px; }
.msg-user .bubble { max-width: 75%; padding: 10px 16px; border-radius: 18px 18px 4px 18px; white-space: pre-wrap; background: var(--surface-3); color: var(--text); font-size: 15px; line-height: 1.6; }
[data-testid="stChatMessage"] { background: transparent; padding: 0.5rem 0; gap: 14px; }
[data-testid="stChatMessage"] [data-testid^="stChatMessageAvatar"] { background: var(--ink); color: #fff; border-radius: 8px; width: 28px; height: 28px; }
[data-testid="stChatMessageContent"] p, [data-testid="stChatMessageContent"] li { font-size: 15px; line-height: 1.7; color: var(--text); }
.answer-blocked { background: var(--bad-soft); border: 1px solid var(--bad-border); color: var(--bad); padding: 10px 14px; border-radius: var(--radius); font-size: 15px; }
.typing { display: inline-flex; align-items: center; gap: 10px; padding: 6px 0; color: var(--text-3); font-size: 13px; }
.dots { display: inline-flex; gap: 4px; }
.dots i { width: 7px; height: 7px; border-radius: 50%; background: var(--text-4); animation: ra-bounce 1.2s infinite ease-in-out; display: inline-block; }
.dots i:nth-child(2) { animation-delay: .15s; }
.dots i:nth-child(3) { animation-delay: .3s; }
[class*="st-key-pipe-"] button { color: var(--text-3); padding: 0 4px; min-height: 26px; font-size: 12px; }
[class*="st-key-pipe-"] button:hover { color: var(--primary); }

/* ---------- Composer extras (under the chat box) ---------- */
.composer-hint { display: flex; align-items: center; justify-content: flex-end; gap: 12px; font-size: 11.5px; color: var(--text-4); min-height: 36px; flex-wrap: wrap; }
.composer-hint .mode { display: inline-flex; align-items: center; gap: 5px; color: var(--text-3); font-weight: 500; }
.composer-hint .mode.web { color: var(--primary); }

/* ---------- Login ---------- */
.auth-brand { display: flex; align-items: center; gap: 10px; margin-bottom: 20px; font-size: 14px; font-weight: 600; color: var(--text); }
.auth-head h1 { margin: 0 0 6px !important; padding: 0 !important; font-size: 22px !important; font-weight: 600; letter-spacing: -0.02em; color: var(--text); }
.auth-sub { margin: 0 0 6px !important; font-size: 13.5px; color: var(--text-3); }
.st-key-auth_card { max-width: 400px; margin: 9vh auto 0; background: var(--surface); border: 1px solid var(--border); border-radius: 16px; padding: 32px 32px 28px; box-shadow: var(--shadow-lg); }
.st-key-auth_card [data-testid="stForm"] { border: none; padding: 0; }
.st-key-auth_card [data-testid="stFormSubmitButton"] button { background: var(--ink); border-color: var(--ink); color: #fff; height: 42px; font-weight: 600; }
.st-key-auth_card [data-testid="stFormSubmitButton"] button:hover { background: #1e293b; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- pipeline model (port of frontend/src/pipeline.js)
STAGES = [
    {"key": "memory", "label": "Memory", "icon": "bookmark"},
    {"key": "planner", "label": "Planner Agent", "icon": "compass"},
    {"key": "rag", "label": "RAG Search", "icon": "database"},
    {"key": "web", "label": "Web Search", "icon": "globe"},
    {"key": "verifier", "label": "Verifier Agent", "icon": "shield"},
    {"key": "synthesizer", "label": "Synthesizer Agent", "icon": "pen"},
]
STATUS_LABEL = {
    "pending": "Waiting", "running": "Running", "done": "Complete", "warning": "Partial", "blocked": "Blocked",
    "error": "Failed", "skipped": "Skipped", "stopped": "Stopped", "answered": "Complete",
}


def blank_stage() -> dict:
    return {"status": "pending", "detail": "", "value": None, "start": None, "end": None}


def new_run(question: str, web_search: bool) -> dict:
    return {
        "question": question, "web_search": web_search, "started_at": time.time(), "ended_at": None,
        "stages": {s["key"]: blank_stage() for s in STAGES}, "log": [],
        "route": None, "reasoning": None, "query": None, "verifications": [], "source_count": 0, "outcome": None,
    }


def apply_event(run: dict, evt: dict) -> None:
    now = time.time()
    kind = evt["type"]
    if kind == "stage":
        s = run["stages"].setdefault(evt["stage"], blank_stage())
        s.update(
            status=evt["status"], detail=evt.get("detail") or s["detail"], start=s["start"] or now,
            end=None if evt["status"] == "running" else now,
        )
        for field in ("route", "reasoning", "query"):
            if evt.get(field):
                run[field] = evt[field]
        run["log"].append({"t": now, "stage": evt["stage"], "status": evt["status"], "text": evt.get("detail") or evt["status"]})
    elif kind == "sources":
        run["source_count"] = len(evt["sources"])
    elif kind == "verification":
        run["verifications"].append({"round": evt.get("round"), **evt["result"]})
    elif kind == "done":
        run["outcome"] = "blocked" if evt.get("blocked") else "answered"
        run["ended_at"] = now
    elif kind == "error":
        run["outcome"], run["ended_at"] = "error", now
        run["log"].append({"t": now, "stage": "system", "status": "error", "text": evt["message"]})
        for s in run["stages"].values():
            if s["status"] == "running":
                s.update(status="error", end=now)


def finish_run(run: dict, outcome: str) -> None:
    if run["ended_at"]:
        return
    now = time.time()
    run["outcome"], run["ended_at"] = outcome, now
    for s in run["stages"].values():
        if s["status"] == "running":
            s.update(status=outcome, end=now)


def format_ms(seconds: float | None) -> str:
    if seconds is None:
        return ""
    ms = round(seconds * 1000)
    return f"{ms} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


# ---------------------------------------------------------------- ingestion model (port of frontend/src/ingest.js)
INGEST_STAGES = [
    {"key": "upload", "label": "Upload", "icon": "upload"},
    {"key": "extract", "label": "Extract text", "icon": "file"},
    {"key": "split", "label": "Split into sentences", "icon": "layers"},
    {"key": "embed_sentences", "label": "Embed sentences", "icon": "sparkles"},
    {"key": "chunk", "label": "Semantic chunking", "icon": "branch"},
    {"key": "embed_chunks", "label": "Embed chunks", "icon": "sparkles"},
    {"key": "store", "label": "Save to ChromaDB", "icon": "database"},
    {"key": "index", "label": "BM25 keyword index", "icon": "search"},
]


def format_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n / 1024 / 1024:.1f} MB"


def new_ingest_job(name: str, size: int) -> dict:
    now = time.time()
    stages = {s["key"]: blank_stage() for s in INGEST_STAGES}
    stages["upload"] = {"status": "done", "detail": f"Received {format_bytes(size)}", "value": None, "start": now, "end": now}
    return {"id": uuid.uuid4().hex, "name": name, "size": size, "status": "running", "started_at": now,
            "ended_at": None, "stages": stages, "chunks": None, "message": ""}


def apply_ingest_stage(job: dict, stage: str, status: str, detail: str = "", value: float | None = None) -> None:
    now = time.time()
    s = job["stages"].setdefault(stage, blank_stage())
    running = status == "running"
    s.update(
        status=status, detail=detail or s["detail"], value=value if value is not None else (s["value"] if running else None),
        start=s["start"] or now, end=None if running else now,
    )


def fail_ingest_job(job: dict, message: str) -> None:
    now = time.time()
    job.update(status="error", ended_at=now, message=message)
    for s in job["stages"].values():
        if s["status"] == "running":
            s.update(status="error", end=now)


# ---------------------------------------------------------------- HTML renderers
def empty_note(icon_name: str, title: str, text: str) -> str:
    return f'<div class="empty-note">{icon(icon_name, 20)}<strong>{esc(title)}</strong><span>{esc(text)}</span></div>'


def step_glyph(status: str, icon_name: str, small: bool = False) -> str:
    if status == "running":
        return f'<span class="spinner{" sm" if small else ""}"></span>'
    size = 11 if small else 13
    if status == "done":
        return icon("check", size, 3 if small else 2.5)
    if status in ("error", "blocked"):
        return icon("x", size, 3 if small else 2.5)
    if status == "warning":
        return icon("alert", 12)
    if status in ("skipped", "stopped"):
        return icon("minus", size)
    return icon(icon_name, size)


def outcome_badge(outcome: str | None) -> str:
    cls, label = {
        "answered": ("badge-good", "Completed"), "blocked": ("badge-bad", "Blocked"),
        "error": ("badge-bad", "Failed"), "stopped": ("badge-neutral", "Stopped"),
    }.get(outcome, ("badge-neutral", "Finished"))
    return f'<span class="badge {cls}">{label}</span>'


def verifier_summary(v: dict) -> str:
    conf = round(v["confidence"] * 100) if isinstance(v.get("confidence"), (int, float)) else None
    if v.get("verdict") == "approve":
        tone = "good"
    elif v.get("verdict") == "block" or v.get("contains_explicit_content"):
        tone = "bad"
    else:
        tone = "warn"
    relevant = v.get("relevant_sources")
    parts = [f'<div class="verdict-row"><span class="verdict {tone}">{esc(v.get("verdict"))}</span>']
    if relevant is not None:
        parts.append(f'<span class="muted small">{len(relevant)} relevant sources</span>')
    if v.get("unsafe_sources"):
        parts.append(f'<span class="muted small">· {len(v["unsafe_sources"])} unsafe dropped</span>')
    parts.append("</div>")
    if conf is not None:
        parts.append(
            f'<div class="meter"><div class="meter-track"><div class="meter-fill {tone}" style="width:{conf}%"></div></div>'
            f"<span>{conf}%</span></div>"
        )

    def check(ok, label):
        if ok is None:
            return ""
        return f'<span class="check {"ok" if ok else "fail"}">{icon("check" if ok else "x", 12)} {label}</span>'

    parts.append(
        '<div class="checks">'
        + check(len(relevant) > 0 if relevant is not None else None, "Relevant")
        + check(v.get("is_sufficient"), "Sufficient")
        + check(not v.get("contains_explicit_content"), "Safe")
        + "</div>"
    )
    if v.get("explicit_categories"):
        parts.append(f'<p class="issues-text">Flagged: {esc(", ".join(v["explicit_categories"]))}</p>')
    if v.get("missing"):
        parts.append(f'<p class="issues-text">Missing: {esc(v["missing"])}</p>')
    return f'<div class="step-card">{"".join(parts)}</div>'


def render_run(run: dict) -> str:
    """The Pipeline tab: run header, one step per agent/tool, then the event log (PipelinePanel.jsx)."""
    now = time.time()
    live = run["ended_at"] is None
    total = (run["ended_at"] or now) - run["started_at"]
    badge = '<span class="badge badge-live"><span class="live-dot"></span> Live</span>' if live else outcome_badge(run["outcome"])
    route = run["route"]
    if route == "unsafe":
        tag = f'<span class="tag tag-blocked">{icon("shield", 12)} Blocked by safety check</span>'
    elif route == "greeting":
        tag = f'<span class="tag tag-fast">{icon("sparkles", 12)} Greeting · fast path</span>'
    elif route == "memory":
        tag = f'<span class="tag tag-fast">{icon("bookmark", 12)} Answered from memory</span>'
    elif run["web_search"]:
        tag = f'<span class="tag">{icon("globe", 12)} Web search</span>'
    else:
        tag = f'<span class="tag">{icon("database", 12)} Knowledge base</span>'

    head = (
        f'<div class="run-head"><div class="run-status">{badge}<span class="run-time">{icon("clock", 13)} {format_ms(total)}</span></div>'
        f'<p class="run-question" title="{esc(run["question"])}">{esc(run["question"])}</p><div class="run-tags">{tag}</div></div>'
    )

    steps = []
    last_verification = run["verifications"][-1] if run["verifications"] else None
    for i, stage in enumerate(STAGES):
        s = run["stages"][stage["key"]]
        status = s["status"]
        duration = ((s["end"] or now) - s["start"]) if s["start"] else None
        time_html = f'<span class="step-time">{format_ms(duration)}</span>' if duration is not None and status != "skipped" else ""
        detail = f" · {esc(s['detail'])}" if s["detail"] else ""
        extra = ""
        if stage["key"] == "planner" and run["reasoning"]:
            decision = "blocked" if route == "unsafe" else route
            extra += f'<div class="step-card"><span class="card-label">Decision · {esc(decision)}</span><span>{esc(run["reasoning"])}</span></div>'
        if stage["key"] == "planner" and run["query"] and route == "search":
            extra += f'<div class="step-card"><span class="card-label">Search query</span><span>{esc(run["query"])}</span></div>'
        if stage["key"] == "verifier" and last_verification:
            extra += verifier_summary(last_verification)
        line = '<span class="step-line"></span>' if i < len(STAGES) - 1 else ""
        steps.append(
            f'<li class="step {status}"><div class="step-rail"><span class="step-node">{step_glyph(status, stage["icon"])}</span>{line}</div>'
            f'<div class="step-body"><div class="step-title"><span>{stage["label"]}</span>{time_html}</div>'
            f'<div class="step-desc"><span class="status-text {status}">{STATUS_LABEL.get(status, status)}</span>{detail}</div>{extra}</div></li>'
        )

    log = "".join(
        f'<li class="{e["status"]}"><span class="ev-time">+{e["t"] - run["started_at"]:.1f}s</span>'
        f'<span class="ev-stage">{esc(e["stage"])}</span><span class="ev-text">{esc(e["text"])}</span></li>'
        for e in run["log"]
    )
    return (
        f'<div class="panel">{head}<ol class="stepper">{"".join(steps)}</ol>'
        f'<div class="section-head"><span>Event log</span><span class="muted">{len(run["log"])} events</span></div>'
        f'<ul class="event-log">{log}</ul></div>'
    )


def render_ingest(job: dict) -> str:
    """One document moving through the ingestion pipeline (IngestCard.jsx)."""
    now = time.time()
    live = job["status"] == "running"
    total = (job["ended_at"] or now) - job["started_at"]
    head_icon = '<span class="spinner"></span>' if live else icon("check" if job["status"] == "done" else "alert", 14)
    sub = f"{format_bytes(job['size'])} · {format_ms(total)}"
    if job["status"] == "done":
        sub += f" · {job['chunks']} chunks indexed"
    elif job["status"] == "error":
        sub += " · failed"
    steps = []
    for stage in INGEST_STAGES:
        s = job["stages"][stage["key"]]
        status = s["status"]
        duration = ((s["end"] or now) - s["start"]) if s["start"] and status != "skipped" else None
        time_html = f'<span class="istep-time">{format_ms(duration)}</span>' if duration is not None and duration >= 0.05 else ""
        detail = f'<div class="istep-detail">{esc(s["detail"])}</div>' if s["detail"] else ""
        bar = ""
        if status == "running" and s["value"] is not None:
            bar = f'<div class="ibar"><div class="ibar-fill" style="width:{round(s["value"] * 100)}%"></div></div>'
        steps.append(
            f'<li class="istep {status}"><span class="istep-node">{step_glyph(status, stage["icon"], small=True)}</span>'
            f'<div class="istep-body"><div class="istep-title"><span>{stage["label"]}</span>{time_html}</div>{detail}{bar}</div></li>'
        )
    error = f'<div class="ingest-error">{esc(job["message"])}</div>' if job["status"] == "error" else ""
    return (
        f'<details class="ingest {job["status"]}" open><summary><div class="ingest-head"><span class="ingest-icon">{head_icon}</span>'
        f'<div class="ingest-title"><span class="truncate" title="{esc(job["name"])}">{esc(job["name"])}</span><small>{sub}</small></div>'
        f'<span class="chev">{icon("chevron", 14)}</span></div></summary>{error}<ol class="ingest-steps">{"".join(steps)}</ol></details>'
    )


def file_badge(name: str) -> str:
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    kind = {"pdf": "pdf", "md": "md", "markdown": "md", "csv": "csv", "json": "json", "html": "html"}.get(ext, "txt")
    return f'<span class="file-badge {kind}">{kind.upper()}</span>'


def time_ago(iso: str) -> str:
    try:
        then = datetime.fromisoformat(iso)
    except ValueError:
        return ""
    s = (datetime.now(timezone.utc) - then).total_seconds()
    if s < 60:
        return "just now"
    if s < 3600:
        return f"{int(s // 60)}m ago"
    if s < 86400:
        return f"{int(s // 3600)}h ago"
    return then.astimezone().strftime("%d/%m/%Y")


def typing(label: str) -> str:
    return f'<div class="typing"><span class="dots"><i></i><i></i><i></i></span><span class="typing-label">{esc(label)}</span></div>'


def strip_citations(text: str) -> str:
    """Removes source citations like [1], [2][3], 【4】 or 【4†L1-L4】 so answers read as plain chat."""
    text = re.sub(r"\s?【\d{1,3}(?:†[^】]*)?】", "", text)
    text = re.sub(r"\s?\[\d{1,3}\](?!\()", "", text)
    return re.sub(r" +([.,;:!?])", r"\1", text)


# ---------------------------------------------------------------- async bridge
@st.cache_resource
def event_loop() -> asyncio.AbstractEventLoop:
    """One long-lived event loop in a background thread: the async LLM / Supermemory clients and the
    background memory saves live on it across Streamlit reruns."""
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True, name="pipeline-loop").start()
    return loop


def run_async(coro):
    """Run one coroutine on the shared loop and wait for its result."""
    return asyncio.run_coroutine_threadsafe(coro, event_loop()).result()


def iterate(agen):
    """Consume an async generator from Streamlit's (sync) script thread. If the script stops early (the user
    clicked something mid-answer), the pipeline task is cancelled — like the React UI's Stop button."""
    q: queue.Queue = queue.Queue()

    async def pump():
        try:
            async for event in agen:
                q.put(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            q.put({"type": "error", "message": str(exc)})
        finally:
            q.put(None)

    future = asyncio.run_coroutine_threadsafe(pump(), event_loop())
    try:
        while (event := q.get()) is not None:
            yield event
    finally:
        if not future.done():
            future.cancel()


@st.cache_resource(show_spinner="Loading the search models (first start only)…")
def warm_up() -> bool:
    if settings.enable_rag:
        get_store()
        if settings.enable_reranker:
            reranker()
    return True


# ---------------------------------------------------------------- session state
ss = st.session_state
ss.setdefault("user", None)              # {"email", "user_id"} once logged in
ss.setdefault("messages", [])            # user: {"role", "content"}; assistant: + run, done, blocked, error, stopped
ss.setdefault("conversation_id", uuid.uuid4().hex)
ss.setdefault("tab_widget", "documents")  # sidebar tab
ss.setdefault("last_tab", "documents")
ss.setdefault("selected_run", None)      # index of the assistant message shown in the Pipeline tab
ss.setdefault("memory_on", True)
ss.setdefault("web_on", False)
ss.setdefault("ingest_jobs", [])         # live ingestion cards
ss.setdefault("uploader_key", 0)
ss.setdefault("confirming", None)        # doc_id waiting for delete confirmation
ss.setdefault("memories", None)          # None = not loaded yet
ss.setdefault("memory_status", "")
ss.setdefault("auth_mode", "login")


# ---------------------------------------------------------------- login / create account (LoginScreen.jsx)
def auth_screen() -> None:
    """Shown until someone logs in. Each account has a permanent user id, so its memory persists across visits."""
    with st.container(key="auth_card"):
        signup = ss.auth_mode == "signup"
        show_html(
            f'<div class="auth-brand"><div class="brand-mark">{icon("sparkles", 16)}</div><span>{TITLE}</span></div>'
            f'<div class="auth-head"><h1>{"Create your account" if signup else "Welcome back"}</h1></div>'
            f'<p class="auth-sub">{"Your chats and memory stay private to your account." if signup else "Log in to continue to your workspace."}</p>'
        )

        def switch_mode():
            if ss.auth_mode_widget:
                ss.auth_mode = ss.auth_mode_widget
            else:
                ss.auth_mode_widget = ss.auth_mode
            ss.pop("auth_error", None)

        ss.setdefault("auth_mode_widget", ss.auth_mode)
        with st.container(key="auth_tabs"):
            st.segmented_control(
                "Mode", ["login", "signup"], key="auth_mode_widget", on_change=switch_mode, label_visibility="collapsed",
                format_func=lambda m: "Log in" if m == "login" else "Create account",
            )

        with st.form(f"auth_{ss.auth_mode}", border=False):
            email = st.text_input("Email", placeholder="you@company.com", autocomplete="email")
            password = st.text_input(
                "Password", type="password", placeholder="At least 8 characters" if signup else "Your password",
                autocomplete="new-password" if signup else "current-password",
            )
            confirm = st.text_input("Confirm password", type="password", placeholder="Repeat your password") if signup else ""
            submitted = st.form_submit_button("Create account" if signup else "Log in", use_container_width=True)

        if submitted:
            try:
                if signup and password != confirm:
                    raise AuthError("The passwords don't match.")
                ss.user = create_account(email, password) if signup else login(email, password)
                ss.pop("auth_error", None)
                st.rerun()
            except AuthError as exc:
                ss.auth_error = str(exc)
        if ss.get("auth_error"):
            show_html(f'<div class="alert-error">{icon("alert", 14)} {esc(ss.auth_error)}</div>')


if not ss.user:
    auth_screen()
    st.stop()

warm_up()

# A run that never finished (the script was interrupted mid-answer) was stopped.
for _m in ss.messages:
    if _m["role"] == "assistant" and not _m.get("done"):
        _m.update(done=True, stopped=True)
        finish_run(_m["run"], "stopped")


# ---------------------------------------------------------------- read the composer first
def send_suggestion(text: str) -> None:
    ss.pending = text


prompt = st.chat_input("Ask anything…")
web_for_prompt = ss.web_on and settings.web_search_available
if not prompt and ss.get("pending"):
    prompt, web_for_prompt = ss.pop("pending"), False  # suggestions always search the documents, as in React

if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages if m.get("content") and not m.get("error")]
    ss.messages.append({"role": "user", "content": prompt})
    ss.messages.append({
        "role": "assistant", "content": "", "sources": [], "verification": None,
        "run": new_run(prompt, web_for_prompt), "done": False, "blocked": False, "error": None, "stopped": False,
    })
    ss.selected_run = len(ss.messages) - 1
    ss.tab_widget = ss.last_tab = "pipeline"  # follow the run live, like the React UI


# ---------------------------------------------------------------- sidebar (Sidebar.jsx)
def documents_panel() -> None:
    if not settings.enable_rag:
        show_html(empty_note("database", "RAG is disabled", "Set ENABLE_RAG=true in backend/.env to manage documents."))
        return

    files = st.file_uploader(
        "Upload documents", type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)], accept_multiple_files=True,
        key=f"uploader_{ss.uploader_key}", label_visibility="collapsed",
        help="PDF, TXT, MD, CSV, JSON, HTML",
    )

    # New uploads: one live card per file, processed one by one (like useDocuments().upload in App.jsx).
    new_files = list(files or [])
    new_jobs = [new_ingest_job(f.name, f.size) for f in new_files]
    ss.ingest_jobs = new_jobs + ss.ingest_jobs

    slots = {}
    for job in ss.ingest_jobs:
        slots[job["id"]] = st.empty()
        show_html(render_ingest(job), slots[job["id"]])
        if job["status"] != "running" and not new_jobs:
            if st.button("Dismiss", key=f"dismiss-{job['id']}", icon=":material/close:", type="tertiary"):
                ss.ingest_jobs = [j for j in ss.ingest_jobs if j["id"] != job["id"]]
                st.rerun()

    for f, job in zip(new_files, new_jobs):
        slot = slots[job["id"]]

        def progress(stage, status, detail="", value=None, _job=job, _slot=slot):
            apply_ingest_stage(_job, stage, status, detail, value)
            show_html(render_ingest(_job), _slot)

        try:
            text = extract_text(f.name, f.getvalue(), progress)
            doc = get_store().add_document(text, f.name, progress)
            job.update(status="done", ended_at=time.time(), chunks=doc["chunks"])
        except ValueError as exc:
            fail_ingest_job(job, str(exc))
        except Exception as exc:
            fail_ingest_job(job, f"Ingestion failed: {exc}")
        show_html(render_ingest(job), slot)
    if new_jobs:
        ss.uploader_key += 1  # clear the uploader so the same files aren't indexed twice
        st.rerun()

    # Library
    documents = get_store().list_documents()
    total_chunks = sum(d["chunks"] for d in documents)
    head, refresh = st.columns([6, 1], vertical_alignment="bottom")
    show_html(
        f'<div class="section-head"><span>Library</span><span class="muted">{len(documents)} files · {total_chunks} chunks</span></div>',
        head,
    )
    refresh.button("", key="refresh_docs", icon=":material/refresh:", type="tertiary", help="Refresh")

    if not documents:
        show_html(empty_note("file", "No documents yet", "Upload files to build your knowledge base."))
        return
    query = ""
    if len(documents) > 3:
        query = st.text_input("Filter documents", placeholder="Filter documents", key="doc_filter",
                              label_visibility="collapsed", icon=":material/search:")
    shown = [d for d in documents if query.lower() in d["filename"].lower()]
    for d in shown:
        with st.container(key=f"doc-{d['doc_id']}", horizontal=True, vertical_alignment="center", gap="small"):
            show_html(
                f'<div class="doc">{file_badge(d["filename"])}<div class="doc-meta">'
                f'<span class="doc-name truncate" title="{esc(d["filename"])}">{esc(d["filename"])}</span>'
                f'<span class="doc-sub">{d["chunks"]} chunks · {time_ago(d["uploaded_at"])}</span></div></div>'
            )
            if ss.confirming != d["doc_id"]:
                if st.button("", key=f"del-{d['doc_id']}", icon=":material/delete:", type="tertiary", help="Delete"):
                    ss.confirming = d["doc_id"]
                    st.rerun()
        if ss.confirming == d["doc_id"]:
            c1, c2 = st.columns(2)
            if c1.button("Delete", key=f"yes-{d['doc_id']}", type="primary", use_container_width=True):
                get_store().delete_document(d["doc_id"])
                ss.confirming = None
                st.rerun()
            if c2.button("Cancel", key=f"no-{d['doc_id']}", use_container_width=True):
                ss.confirming = None
                st.rerun()
    if not shown and query:
        st.caption(f"No matches for “{query}”")


def pipeline_panel():
    """Returns a placeholder the streaming loop updates live."""
    slot = st.empty()
    run = ss.messages[ss.selected_run]["run"] if ss.selected_run is not None and ss.selected_run < len(ss.messages) else None
    if run:
        show_html(render_run(run), slot)
    else:
        show_html(empty_note("layers", "No run yet", "Ask a question and each agent's progress will appear here in real time."), slot)
    return slot


@st.dialog("Forget everything?")
def confirm_forget() -> None:
    st.write("Forget everything the assistant remembers about you? This can't be undone.")
    c1, c2 = st.columns(2)
    if c1.button("Forget me", type="primary", use_container_width=True):
        try:
            n = run_async(memory.forget(ss.user["user_id"]))
            ss.memories = []
            ss.memory_status = f"Forgot {n} {'memory' if n == 1 else 'memories'}."
        except Exception as exc:
            ss.memory_status = f"Supermemory error: {exc}"
        st.rerun()
    if c2.button("Cancel", use_container_width=True):
        st.rerun()


def settings_panel() -> None:
    groq_ok = bool(settings.groq_api_key) or not settings.uses_groq

    with st.container(border=True):
        show_html('<h3 class="card-title">Chat preferences</h3>')
        st.toggle(
            "Long-term memory", value=ss.memory_on and settings.memory_available, key="memory_toggle",
            disabled=not settings.memory_available,
            on_change=lambda: ss.update(memory_on=ss.memory_toggle),
        )
        show_html(
            '<p class="card-desc">'
            + ("Recall what the assistant knows about you and remember new chats." if settings.memory_available
               else "Unavailable: set ENABLE_MEMORY and SUPERMEMORY_API_KEY in backend/.env.")
            + "</p>"
        )

    def status_row(label, ok, text, neutral_off=False):
        tone = "good" if ok else ("off" if neutral_off else "bad")
        return f'<div class="status-row"><span>{label}</span><span class="status-chip {tone}"><span class="dot"></span> {text}</span></div>'

    features = [
        ("Document search (RAG)", settings.enable_rag), ("Reranker", settings.enable_reranker),
        ("Web search", settings.web_search_available), ("Verifier agent", settings.enable_verifier),
        ("Long-term memory", settings.memory_available),
    ]
    show_html(
        '<div class="card"><h3 class="card-title">Status</h3>'
        + status_row("LLM provider", groq_ok, "Ready" if groq_ok else "GROQ_API_KEY missing")
        + "".join(status_row(label, on, "On" if on else "Off", neutral_off=True) for label, on in features)
        + "</div>"
    )

    rows = []
    for agent in ("planner", "verifier", "synthesizer"):
        provider, model = settings.agent_llm(agent)
        rows.append(
            f'<div class="model-row"><span class="model-role">{agent.title()}</span><span class="model-value">'
            f'<span class="provider {esc(provider)}">{esc(provider)}</span><code title="{esc(model)}">{esc(model)}</code></span></div>'
        )
    show_html(f'<div class="card"><h3 class="card-title">Models</h3>{"".join(rows)}</div>')

    if settings.memory_available:
        with st.container(border=True):
            meta = f'<span class="card-meta">{len(ss.memories)} remembered</span>' if ss.memories is not None else ""
            body = (
                f'<h3 class="card-title">Memory{meta}</h3>'
                '<p class="card-desc">Facts the assistant learned about you in earlier chats. New facts can take a few seconds to appear.</p>'
            )
            if ss.memories:
                body += '<ul class="memory-list">' + "".join(f"<li>{esc(m['text'])}</li>" for m in ss.memories) + "</ul>"
            elif ss.memories == []:
                body += '<p class="card-desc">Nothing remembered yet.</p>'
            if ss.memory_status:
                body += f'<p class="card-desc">{esc(ss.memory_status)}</p>'
            show_html(body)
            c1, c2 = st.columns(2)
            if c1.button("Refresh" if ss.memories is not None else "Show memories", icon=":material/refresh:",
                         use_container_width=True, key="load_memories"):
                try:
                    ss.memories, ss.memory_status = run_async(memory.profile(ss.user["user_id"])), ""
                except Exception as exc:
                    ss.memory_status = f"Supermemory error: {exc}"
                st.rerun()
            if c2.button("Forget me", icon=":material/delete:", use_container_width=True, key="forget_me"):
                confirm_forget()

    show_html(
        f'<p class="settings-foot">{icon("sliders", 12)} Status and models come from <code>backend/.env</code>. '
        "Restart the app after changing it.</p>"
    )


def fix_tab() -> None:
    """Clicking the selected tab again would clear the segmented control: keep a tab selected."""
    if ss.tab_widget:
        ss.last_tab = ss.tab_widget
    else:
        ss.tab_widget = ss.last_tab


def log_out() -> None:
    for key in list(ss.keys()):
        del ss[key]


pipeline_slot = None
busy = bool(prompt)
with st.sidebar:
    show_html(
        f'<div class="brand"><div class="brand-mark">{icon("sparkles", 16)}</div>'
        '<div><div class="brand-name">Agentic RAG</div><div class="brand-sub">Multi-agent research</div></div></div>'
    )
    doc_count = len(get_store().list_documents()) if settings.enable_rag else 0

    def tab_label(key: str) -> str:
        if key == "documents":
            return "Documents" + (f" {doc_count}" if doc_count else "")
        if key == "pipeline":
            return "Pipeline" + (" ●" if busy else "")
        return "Settings"

    with st.container(key="sidebar_tabs"):
        st.segmented_control(
            "Sidebar view", ["documents", "pipeline", "settings"], key="tab_widget", format_func=tab_label,
            on_change=fix_tab, label_visibility="collapsed",
        )

    tab = ss.tab_widget or ss.last_tab
    if tab == "documents":
        documents_panel()
    elif tab == "pipeline":
        pipeline_slot = pipeline_panel()
    else:
        settings_panel()

    email = ss.user["email"]
    show_html(
        f'<div class="account"><span class="account-avatar">{esc(email[0].upper())}</span>'
        f'<div class="account-text"><span class="account-email truncate" title="{esc(email)}">{esc(email)}</span>'
        '<span class="account-sub">Signed in</span></div></div>'
    )
    st.button("Log out", key="logout", icon=":material/logout:", on_click=log_out, use_container_width=True)


# ---------------------------------------------------------------- main: top bar (App.jsx)
def new_chat() -> None:
    ss.messages, ss.selected_run, ss.conversation_id = [], None, uuid.uuid4().hex


groq_ok = bool(settings.groq_api_key) or not settings.uses_groq
status_html = (
    '<span class="status good"><span class="dot"></span> Connected</span>' if groq_ok
    else '<span class="status warn"><span class="dot"></span> GROQ_API_KEY missing</span>'
)
with st.container(key="topbar"):
    left, right = st.columns([4, 1], vertical_alignment="center")
    show_html(f'<div class="topbar-title"><h1>{TITLE}</h1>{status_html}</div>', left)
    right.button("New chat", icon=":material/add:", on_click=new_chat, disabled=not ss.messages, use_container_width=True)


# ---------------------------------------------------------------- main: thread
def show_pipeline(index: int) -> None:
    ss.selected_run = index
    ss.tab_widget = ss.last_tab = "pipeline"


def render_answer(m: dict) -> None:
    text = strip_citations(m["content"])
    if text:
        if m.get("blocked"):
            show_html(f'<div class="answer-blocked">{esc(text)}</div>')
        else:
            st.markdown(text)
    if m.get("error"):
        show_html(f'<div class="alert-error">{icon("alert", 14)} {esc(m["error"])}</div>')
    if m.get("stopped") and not text:
        st.caption("Generation stopped.")


AVATAR = ":material/auto_awesome:"
SUGGESTIONS = (
    ("Summarize my documents", "Summarize the key points of my uploaded documents", ":material/description:"),
    ("Find a policy", "What does the refund policy say?", ":material/search:"),
    ("Spot deadlines", "List any deadlines or dates mentioned in the files", ":material/schedule:"),
    ("Explain a process", "Explain the main process described in my documents step by step", ":material/layers:"),
)

if not ss.messages:
    show_html(
        f'<div class="welcome"><div class="welcome-mark">{icon("sparkles", 20)}</div>'
        "<h2>How can I help you today?</h2>"
        "<p>Ask about your documents, or turn on Web search for up-to-date answers from the internet.</p></div>"
    )
    with st.container(key="suggestions"):
        cols = st.columns(2)
        for i, (title, text, icon_name) in enumerate(SUGGESTIONS):
            cols[i % 2].button(f"**{title}**  \n{text}", key=f"suggest-{i}", icon=icon_name,
                               on_click=send_suggestion, args=(text,), use_container_width=True)

live_index = len(ss.messages) - 1 if prompt else None
for i, m in enumerate(ss.messages):
    if i == live_index:
        continue
    if m["role"] == "user":
        show_html(f'<div class="msg-user"><div class="bubble">{esc(m["content"])}</div></div>')
        continue
    with st.chat_message("assistant", avatar=AVATAR):
        render_answer(m)
        if m.get("done") and m.get("run") and (m["content"] or m.get("error")):
            st.button("View pipeline", key=f"pipe-{i}", icon=":material/layers:", type="tertiary",
                      on_click=show_pipeline, args=(i,))

# The new question: stream the answer, and the pipeline into the sidebar, live.
if prompt:
    m = ss.messages[live_index]
    run = m["run"]
    with st.chat_message("assistant", avatar=AVATAR):
        box = st.empty()
        show_html(typing("Thinking…"), box)
        last_paint = 0.0
        agen = run_pipeline(prompt, history, web_for_prompt, ss.user["user_id"], ss.conversation_id,
                            ss.memory_on and settings.memory_available)
        for evt in iterate(agen):
            apply_event(run, evt)
            kind = evt["type"]
            if kind == "sources":
                m["sources"] = evt["sources"]
            elif kind == "verification":
                m["verification"] = evt["result"]
            elif kind == "token":
                m["content"] += evt["content"]
            elif kind == "done":
                m.update(done=True, blocked=bool(evt.get("blocked")))
            elif kind == "error":
                m.update(done=True, error=evt["message"])

            if kind == "token":
                if time.time() - last_paint > 0.05:  # repaint at most ~20x a second
                    box.markdown(strip_citations(m["content"]) + " ▌")
                    last_paint = time.time()
            else:
                if not m["content"]:
                    running = next((s["label"] for s in STAGES if run["stages"][s["key"]]["status"] == "running"), None)
                    show_html(typing(f"{running}…" if running else "Thinking…"), box)
                if pipeline_slot is not None:
                    show_html(render_run(run), pipeline_slot)

        finish_run(run, "answered")
        m["done"] = True
        with box.container():
            render_answer(m)
        if pipeline_slot is not None:
            show_html(render_run(run), pipeline_slot)
        st.button("View pipeline", key=f"pipe-{live_index}", icon=":material/layers:", type="tertiary",
                  on_click=show_pipeline, args=(live_index,))


# ---------------------------------------------------------------- composer extras: Web search switch + hint (Composer.jsx)
def set_web() -> None:
    ss.web_on = ss.web_toggle


bottom = getattr(st, "bottom", None) or st.container()  # the pinned area under the chat box
with bottom:
    web_on = ss.web_on and settings.web_search_available
    left, right = st.columns([1, 2], vertical_alignment="center")
    left.toggle(
        ":material/language: Web search", value=web_on, key="web_toggle", on_change=set_web,
        disabled=not settings.web_search_available,
        help="Search the web instead of your documents" if settings.web_search_available
        else "Web search is disabled (ENABLE_WEB_SEARCH / TAVILY_API_KEY)",
    )
    mode = (f'<span class="mode web">{icon("globe", 12)} Searching the web</span>' if web_on
            else f'<span class="mode">{icon("database", 12)} Searching your documents</span>')
    show_html(f'<div class="composer-hint">{mode}<span>Enter to send · Shift + Enter for a new line</span></div>', right)
