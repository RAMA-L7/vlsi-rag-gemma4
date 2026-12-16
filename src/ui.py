"""Streamlit chat UI for the VLSI RAG application."""

import html
import json
import re
from datetime import datetime
from types import SimpleNamespace

import streamlit as st
import requests

_FASTAPI_URL = "http://127.0.0.1:8000"

PAGE_TITLE = "VLSI RAG Chatbot"
PAGE_ICON = "🔬"

_GREETING = (
    "Hello! I'm your VLSI RAG assistant. Ask me about setup/hold "
    "timing, SDC constraints, DRC rules, clock domain crossing, "
    "floorplanning, physical design, or any other VLSI/EDA topic "
    "covered in the ingested documents."
)

_CITATION_RE = re.compile(r"\[C(\d+)\]")

# ---------------------------------------------------------------------------
# CSS – light and dark themes with high-contrast readable text
# ---------------------------------------------------------------------------
_CSS_TEMPLATE = """
<style>
/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Theme variables injected via st.session_state["theme"] */
:root {
    --bg-color: #ffffff;
    --surface-color: #f8fafc;
    --surface-alt: #ffffff;
    --text-primary: #0f172a;
    --text-secondary: #475569;
    --text-muted: #64748b;
    --border-color: #e2e8f0;
    --accent-color: #0f172a;
    --accent-hover: #1e293b;
    --cite-bg: #dbeafe;
    --cite-text: #1e40af;
    --source-bg: #ffffff;
    --source-text: #334155;
    --welcome-bg: #f1f5f9;
    --sidebar-bg: #f8fafc;
    --chat-user-bg: #eff6ff;
    --chat-assistant-bg: #f8fafc;
}

/* Dark theme overrides - comprehensive Streamlit styling */
[data-theme="dark"],
body.dark-theme,
.stApp.dark-theme {
    --bg-color: #0f172a;
    --surface-color: #1e293b;
    --surface-alt: #334155;
    --text-primary: #f8fafc;
    --text-secondary: #cbd5e1;
    --text-muted: #94a3b8;
    --border-color: #334155;
    --accent-color: #f8fafc;
    --accent-hover: #e2e8f0;
    --cite-bg: #1e3a5f;
    --cite-text: #93c5fd;
    --source-bg: #1e293b;
    --source-text: #cbd5e1;
    --welcome-bg: #1e293b;
    --sidebar-bg: #1e293b;
    --chat-user-bg: #1e3a5f;
    --chat-assistant-bg: #1e293b;
}

/* Streamlit component dark mode overrides */
[data-theme="dark"] .stApp,
[data-theme="dark"] .main,
[data-theme="dark"] .block-container,
body.dark-theme .stApp,
body.dark-theme .main,
body.dark-theme .block-container,
.stApp.dark-theme,
.stApp.dark-theme .main,
.stApp.dark-theme .block-container {
    background-color: var(--bg-color) !important;
    color: var(--text-primary) !important;
}

/* Sidebar dark mode */
[data-theme="dark"] section[data-testid="stSidebar"],
body.dark-theme section[data-testid="stSidebar"],
.stApp.dark-theme section[data-testid="stSidebar"] {
    background-color: var(--sidebar-bg) !important;
    border-right: 1px solid var(--border-color) !important;
}

/* Text inputs and select boxes dark mode */
[data-theme="dark"] .stTextInput input,
[data-theme="dark"] .stSelectbox select,
[data-theme="dark"] .stRadio div,
[data-theme="dark"] .stCheckbox label,
body.dark-theme .stTextInput input,
body.dark-theme .stSelectbox select,
body.dark-theme .stRadio div,
body.dark-theme .stCheckbox label,
.stApp.dark-theme .stTextInput input,
.stApp.dark-theme .stSelectbox select,
.stApp.dark-theme .stRadio div,
.stApp.dark-theme .stCheckbox label {
    background-color: var(--surface-alt) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-color) !important;
}

/* Chat input dark mode */
[data-theme="dark"] .stChatInput input,
body.dark-theme .stChatInput input,
.stApp.dark-theme .stChatInput input {
    background-color: var(--surface-alt) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-color) !important;
}

/* Expander dark mode */
[data-theme="dark"] .streamlit-expander,
body.dark-theme .streamlit-expander,
.stApp.dark-theme .streamlit-expander {
    background-color: var(--surface-color) !important;
    border: 1px solid var(--border-color) !important;
    color: var(--text-primary) !important;
}

/* Metric cards and all text dark mode */
[data-theme="dark"] .stMarkdown,
[data-theme="dark"] .stCaption,
[data-theme="dark"] label,
[data-theme="dark"] .stButton button,
body.dark-theme .stMarkdown,
body.dark-theme .stCaption,
body.dark-theme label,
body.dark-theme .stButton button,
.stApp.dark-theme .stMarkdown,
.stApp.dark-theme .stCaption,
.stApp.dark-theme label,
.stApp.dark-theme .stButton button {
    color: var(--text-primary) !important;
}

/* Button dark mode */
[data-theme="dark"] .stButton button,
body.dark-theme .stButton button,
.stApp.dark-theme .stButton button {
    background-color: var(--surface-alt) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-color) !important;
}
[data-theme="dark"] .stButton button:hover,
body.dark-theme .stButton button:hover,
.stApp.dark-theme .stButton button:hover {
    background-color: var(--accent-hover) !important;
    color: #ffffff !important;
}

/* Global app background */
.stApp {
    background-color: var(--bg-color);
    color: var(--text-primary);
}

/* Main container */
.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1000px;
}

/* App header */
.app-header {
    background: linear-gradient(135deg, var(--accent-color) 0%, var(--accent-hover) 100%);
    color: #ffffff;
    padding: 1.75rem 2rem;
    border-radius: 14px;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.15);
    border: 1px solid var(--border-color);
}
.app-header h1 {
    margin: 0;
    font-size: 1.8rem;
    font-weight: 800;
    letter-spacing: -0.025em;
}
.app-header p {
    margin: 0.35rem 0 0;
    font-size: 0.95rem;
    color: #cbd5e1;
}

/* Theme toggle button (sun/moon) - top right corner */
.theme-toggle {
    position: fixed;
    top: 1.2rem;
    right: 1.2rem;
    z-index: 1000;
    background: var(--surface-alt);
    border: 2px solid var(--border-color);
    border-radius: 50%;
    width: 48px;
    height: 48px;
    display: flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    font-size: 1.5rem;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.15);
    transition: all 0.3s ease;
}
.theme-toggle:hover {
    background: var(--accent-hover);
    transform: rotate(15deg);
}
.theme-toggle:active {
    transform: scale(0.95);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: var(--sidebar-bg);
    border-right: 1px solid var(--border-color);
}
section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stRadio label {
    color: var(--text-primary) !important;
}

/* Metric cards */
.metric-card {
    background: var(--surface-color);
    border: 1px solid var(--border-color);
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
    margin-bottom: 0.75rem;
}
.metric-card .value {
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--text-primary);
}
.metric-card .label {
    font-size: 0.75rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Divider */
.divider {
    height: 1px;
    background: var(--border-color);
    margin: 1rem 0;
}

/* Welcome box */
.welcome-box {
    background: var(--welcome-bg);
    border: 1px solid var(--border-color);
    border-radius: 10px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
}
.welcome-box h3 {
    margin: 0 0 0.5rem 0;
    color: var(--text-primary);
    font-size: 1.1rem;
}
.welcome-box ul {
    margin: 0;
    padding-left: 1.25rem;
    color: var(--text-secondary);
}
.welcome-box li {
    margin-bottom: 0.25rem;
}

/* Source card */
.source-card {
    background: var(--source-bg);
    border: 1px solid var(--border-color);
    border-radius: 10px;
    padding: 0.875rem 1.125rem;
    margin-bottom: 0.625rem;
    font-size: 0.875rem;
}
.source-card h5 {
    margin: 0 0 0.5rem 0;
    font-size: 0.85rem;
    color: var(--cite-text);
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.source-card p {
    margin: 0;
    color: var(--source-text);
    line-height: 1.5;
}
.source-card .meta {
    margin-top: 0.5rem;
    font-size: 0.75rem;
    color: var(--text-muted);
    display: flex;
    gap: 1rem;
}

/* Citation highlight */
.cite {
    background: var(--cite-bg);
    color: var(--cite-text);
    padding: 0.125rem 0.375rem;
    border-radius: 4px;
    font-weight: 700;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.85em;
    border: 1px solid var(--cite-text);
    opacity: 0.9;
    cursor: help;
}

/* Chat messages */
.stChatMessage {
    padding: 1rem;
    border-radius: 10px;
    margin-bottom: 1rem;
    border: 1px solid var(--border-color);
}
.stChatMessage[data-testid="stChatMessage"] div[data-testid="stChatMessageContent"] {
    background: transparent;
}

/* Latency badge */
.latency-badge {
    display: inline-block;
    background: var(--surface-color);
    color: var(--text-muted);
    border: 1px solid var(--border-color);
    border-radius: 4px;
    padding: 0.125rem 0.5rem;
    font-size: 0.75rem;
    font-family: ui-monospace, monospace;
    margin-left: 0.5rem;
}

/* Refusal styling */
.refusal-msg {
    color: var(--text-muted);
    font-style: italic;
    border-left: 3px solid var(--text-muted);
    padding-left: 1rem;
    margin: 0.5rem 0;
}

/* Document store stats panel */
.stats-panel {
    background: var(--surface-color);
    border: 1px solid var(--border-color);
    border-radius: 10px;
    padding: 1rem;
    margin-bottom: 1rem;
    overflow-y: auto;
    max-height: 300px;
}
.stats-panel.hidden {
    display: none;
}
.stats-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.75rem;
}
.stats-header h4 {
    margin: 0;
    color: var(--text-primary);
    font-size: 1rem;
}
.stats-toggle-btn {
    background: var(--surface-alt);
    color: var(--text-primary);
    border: 1px solid var(--border-color);
    border-radius: 6px;
    padding: 0.25rem 0.6rem;
    font-size: 0.75rem;
    cursor: pointer;
}
.stats-toggle-btn:hover {
    background: var(--accent-hover);
    color: #ffffff;
}
.stat-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.375rem 0;
    border-bottom: 1px solid var(--border-color);
    font-size: 0.875rem;
}
.stat-row:last-child {
    border-bottom: none;
}
.stat-file {
    color: var(--text-primary);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    max-width: 120px;
}
.stat-count {
    color: var(--text-muted);
    font-family: ui-monospace, monospace;
    font-weight: 700;
}
.stat-summary {
    background: var(--surface-alt);
    border: 1px solid var(--border-color);
    border-radius: 6px;
    padding: 0.625rem;
    margin-bottom: 0.75rem;
    font-size: 0.875rem;
}
.stat-summary .big-number {
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--accent-color);
    display: block;
}

/* Scroll animation for stats panel */
@keyframes slideDown {
    from {
        opacity: 0;
        transform: translateY(-10px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}
.stats-panel.show {
    animation: slideDown 0.4s ease-out forwards;
}
</style>
"""

# ---------------------------------------------------------------------------
# OpenCode-inspired design layer (dark by default)
# ---------------------------------------------------------------------------
_OPENCODE_CSS = """
<style>
/* ============================================================
   OpenCode-style theme - dark by default
   ============================================================ */
:root {
    --bg-color: #0a0a0a;
    --surface-color: #111111;
    --surface-alt: #161616;
    --text-primary: #ededed;
    --text-secondary: #a3a3a3;
    --text-muted: #737373;
    --border-color: #262626;
    --border-strong: #3a3a3a;
    --accent-color: #ededed;
    --accent-hover: #ffffff;
    --cite-bg: #1a1a1a;
    --cite-text: #d4d4d4;
    --source-bg: #111111;
    --source-text: #c4c4c4;
    --welcome-bg: #111111;
    --sidebar-bg: #0d0d0d;
    --chat-user-bg: transparent;
    --chat-assistant-bg: transparent;
    --green: #4ade80;
    --mono: "JetBrains Mono", "Cascadia Code", "SFMono-Regular", Consolas, ui-monospace, monospace;
    --sans: "Inter", -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}

html, body { background: var(--bg-color) !important; }
.stApp, [data-testid="stAppViewContainer"] {
    background: var(--bg-color) !important;
    color: var(--text-primary) !important;
    font-family: var(--sans);
}
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stMain"] { background: transparent !important; }
[data-testid="stMainBlockContainer"], .main .block-container {
    max-width: 880px;
    padding-top: 1.25rem;
    padding-bottom: 5rem;
}
[data-testid="stBottom"], [data-testid="stBottomBlockContainer"] {
    background: var(--bg-color) !important;
}

/* ---- Sidebar ---- */
[data-testid="stSidebar"] {
    background: var(--sidebar-bg) !important;
    border-right: 1px solid var(--border-color) !important;
}
[data-testid="stSidebar"] h3 {
    font-family: var(--mono) !important;
    font-size: 0.68rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: var(--text-muted) !important;
    margin: 0.1rem 0 0.55rem 0;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] li { color: var(--text-secondary) !important; font-size: 0.82rem; line-height: 1.5; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    font-family: var(--mono) !important;
    font-size: 0.7rem !important;
    color: var(--text-secondary) !important;
}

/* ---- Header ---- */
.app-header {
    background: transparent !important;
    border: none !important;
    border-bottom: 1px solid var(--border-color) !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    padding: 0 0 0.85rem 0 !important;
    margin-bottom: 0.75rem !important;
}
.app-header h1 {
    font-size: 1.35rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em;
    color: var(--text-primary);
}
.app-header p {
    margin: 0.25rem 0 0;
    font-family: var(--mono) !important;
    font-size: 0.7rem !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-muted) !important;
}

/* The header is hidden, but the sidebar re-open control lives inside it:
   keep that one button visible so a collapsed sidebar can be reopened. */
[data-testid="stExpandSidebarButton"] {
    visibility: visible !important;
    color: var(--text-primary) !important;
}
[data-testid="stExpandSidebarButton"] svg { fill: var(--text-primary) !important; }
[data-testid="stExpandSidebarButton"]:hover {
    background: var(--surface-alt) !important;
    border-radius: 6px;
}

/* ---- Buttons ---- */
.stButton > button, .stDownloadButton > button {
    background: var(--surface-alt) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 8px !important;
    font-family: var(--mono) !important;
    font-size: 0.78rem !important;
    transition: background 0.15s ease, border-color 0.15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: #1f1f1f !important;
    border-color: var(--border-strong) !important;
    color: var(--accent-hover) !important;
}
.stButton > button:focus { box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.08) !important; }

/* ---- Chat messages ---- */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    padding: 0.3rem 0 !important;
    margin: 0 !important;
}
[data-testid^="stChatMessageAvatar"] { display: none !important; }
[data-testid="stChatMessageContent"] { background: transparent !important; padding-left: 0 !important; }
[data-testid="stChatMessageContent"] p,
[data-testid="stChatMessageContent"] li {
    color: var(--text-primary) !important;
    font-size: 0.94rem;
    line-height: 1.65;
}
[data-testid="stChatMessageContent"] code {
    font-family: var(--mono);
    background: var(--surface-alt);
    border: 1px solid var(--border-color);
    border-radius: 5px;
    padding: 0.05rem 0.35rem;
    font-size: 0.85em;
}
[data-testid="stChatMessageContent"] pre {
    background: var(--surface) !important;
    border: 1px solid var(--border-color);
    border-radius: 10px;
}
[data-testid="stChatMessageContent"] h1,
[data-testid="stChatMessageContent"] h2,
[data-testid="stChatMessageContent"] h3,
[data-testid="stChatMessageContent"] h4 { color: var(--text-primary) !important; }
[data-testid="stChatMessageContent"] a { color: #93c5fd; }

/* ---- Chat input ---- */
[data-testid="stChatInput"] {
    background: var(--surface-alt) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 12px !important;
}
[data-testid="stChatInput"]:focus-within { border-color: var(--border-strong) !important; }
[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: var(--text-primary) !important;
    font-family: var(--sans) !important;
    font-size: 0.92rem !important;
}
[data-testid="stChatInput"] textarea::placeholder { color: var(--text-muted) !important; }
[data-testid="stChatInput"] button { color: var(--text-secondary) !important; }
[data-testid="stChatInput"] button:hover { color: var(--text-primary) !important; }
/* Streamlit's inner chat-input wrapper keeps the default light background,
   which made the typed text (near-white) invisible in dark mode. */
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] div,
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="base-input"] {
    background-color: transparent !important;
}

/* ---- Expander ---- */
[data-testid="stExpander"] {
    background: transparent !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 10px !important;
}
[data-testid="stExpander"] summary {
    color: var(--text-secondary) !important;
    font-family: var(--mono) !important;
    font-size: 0.76rem !important;
}
[data-testid="stExpander"] summary:hover { color: var(--text-primary) !important; }
[data-testid="stExpander"] p { color: var(--source-text) !important; }

/* ---- Citation chips ---- */
.cite {
    background: var(--cite-bg) !important;
    color: var(--cite-text) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 6px;
    padding: 0.05rem 0.4rem;
    font-family: var(--mono) !important;
    font-size: 0.78em;
    font-weight: 500;
    cursor: help;
}
.cite:hover { border-color: #525252 !important; color: #ffffff !important; }

/* ---- Latency ---- */
.latency-badge {
    background: transparent !important;
    color: var(--text-muted) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 999px;
    padding: 0.05rem 0.55rem;
    font-family: var(--mono) !important;
    font-size: 0.68rem !important;
}

/* ---- Refusal ---- */
.refusal-msg {
    color: var(--text-secondary) !important;
    border-left: 2px solid var(--border-strong) !important;
    font-style: normal;
}

/* ---- Source cards ---- */
.source-card {
    background: var(--source-bg) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 10px;
    font-size: 0.82rem;
}
.source-card h5 {
    font-family: var(--mono) !important;
    color: var(--text-secondary) !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.08em;
}
.source-card p { color: var(--source-text) !important; font-size: 0.8rem !important; line-height: 1.55; }
.source-card .meta {
    font-family: var(--mono);
    font-size: 0.68rem !important;
    color: var(--text-muted) !important;
}

/* ---- Document store panel ---- */
.stats-panel {
    background: var(--surface) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 10px;
}
.stat-summary {
    background: transparent !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 8px;
    font-family: var(--mono);
    font-size: 0.75rem !important;
}
.stat-row { border-bottom: 1px solid #1c1c1c !important; font-size: 0.78rem !important; }
.stat-file { color: var(--text-secondary) !important; font-family: var(--mono); }
.stat-count { color: var(--text-primary) !important; font-family: var(--mono); }
.metric-card {
    background: transparent !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 8px;
    padding: 0.6rem !important;
}
.metric-card .value { font-size: 1rem !important; color: var(--green) !important; }
.metric-card .label {
    font-family: var(--mono);
    font-size: 0.62rem !important;
    letter-spacing: 0.1em;
    color: var(--text-muted) !important;
}
.divider { background: var(--border-color) !important; margin: 0.9rem 0 !important; }

/* ---- Message roles: separate the prompt from the response ---- */
.msg-label {
    font-family: var(--mono);
    font-size: 0.66rem;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: var(--text-muted);
    margin-bottom: 0.35rem;
}
.msg-label.user { color: var(--text-primary); }

/* User prompt: distinct card with an accent edge. */
[data-testid="stChatMessage"]:has(.msg-label.user) {
    background: var(--surface-alt) !important;
    border: 1px solid var(--border-color) !important;
    border-left: 2px solid var(--text-primary) !important;
    border-radius: 10px !important;
    padding: 0.7rem 1rem !important;
    margin: 0.4rem 0 0.9rem 0 !important;
}
/* Assistant response: plain, delimited by a divider. */
[data-testid="stChatMessage"]:has(.msg-label.assistant) {
    padding: 0.5rem 0 0.9rem 0 !important;
    border-bottom: 1px solid var(--border-color);
}
[data-testid="stChatMessage"]:has(.msg-label.assistant):last-of-type {
    border-bottom: none;
}

/* ---- Working indicator (shown while the model handles the prompt) ---- */
@keyframes oc-pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.25; transform: scale(0.8); }
}
.working-indicator {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    font-family: var(--mono);
    font-size: 0.78rem;
    color: var(--text-secondary);
    padding: 0.3rem 0 0.6rem;
}
.working-indicator .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--green);
    animation: oc-pulse 1.1s ease-in-out infinite;
}

/* ---- Scrollbars ---- */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb {
    background: #2a2a2a;
    border-radius: 999px;
    border: 2px solid var(--bg-color);
}
::-webkit-scrollbar-track { background: transparent; }
</style>
"""

_LIGHT_THEME_CSS = """
<style>
:root {
    --bg-color: #ffffff;
    --surface-color: #fafafa;
    --surface-alt: #f5f5f5;
    --text-primary: #171717;
    --text-secondary: #525252;
    --text-muted: #737373;
    --border-color: #e5e5e5;
    --border-strong: #d4d4d4;
    --accent-color: #171717;
    --accent-hover: #000000;
    --cite-bg: #f5f5f5;
    --cite-text: #404040;
    --source-bg: #fafafa;
    --source-text: #404040;
    --welcome-bg: #fafafa;
    --sidebar-bg: #fafafa;
    --green: #16a34a;
}
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stBottom"], [data-testid="stBottomBlockContainer"] {
    background: var(--bg-color) !important;
    color: var(--text-primary) !important;
}
[data-testid="stSidebar"] {
    background: var(--sidebar-bg) !important;
    border-right: 1px solid var(--border-color) !important;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: var(--text-secondary) !important; }
.app-header h1,
[data-testid="stChatMessageContent"] p,
[data-testid="stChatMessageContent"] li { color: var(--text-primary) !important; }
.stButton > button, .stDownloadButton > button {
    background: #ffffff !important;
    color: var(--text-primary) !important;
}
.stButton > button:hover, .stDownloadButton > button:hover { background: #f5f5f5 !important; }
[data-testid="stChatInput"] { background: #ffffff !important; }
[data-testid="stChatInput"] textarea { color: var(--text-primary) !important; }
.metric-card .label { color: var(--text-muted) !important; }
.source-card p, [data-testid="stExpander"] p { color: var(--source-text) !important; }
.cite { background: var(--cite-bg) !important; color: var(--cite-text) !important; border-color: #d4d4d4 !important; }
.latency-badge { color: var(--text-muted) !important; border-color: var(--border-color) !important; }
::-webkit-scrollbar-thumb { background: #d4d4d4; border: 2px solid #ffffff; }
</style>
"""


def _apply_theme(theme: str) -> None:
    """Apply theme overrides (the OpenCode-style dark theme is the base)."""
    if theme == "light":
        st.markdown(_LIGHT_THEME_CSS, unsafe_allow_html=True)


class _RemotePipeline:
    """Pipeline client that delegates RAG work to the FastAPI service.

    The FastAPI process is the single owner of the embedded Qdrant store: a
    second process cannot open it (concurrent access is refused), which used
    to leave the UI silently without any retrieval. Conversation memory is
    kept here, per browser session, and sent along with every request.
    """

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.chat_history: list[dict] = []
        self.last_chunks: list = []
        self.last_greeting = False
        self.last_refused = False

    def query(self, question: str, history: list[dict] | None = None) -> dict:
        # Use the caller's conversation history so memory persists across
        # Streamlit reruns (a new _RemotePipeline is created each run).
        if history is not None:
            self.chat_history = [dict(turn) for turn in history]
        resp = requests.post(
            f"{self.base_url}/query",
            json={"question": question, "history": self.chat_history},
            timeout=300,
        )
        resp.raise_for_status()
        data = resp.json()
        self.last_chunks = [SimpleNamespace(**s) for s in data.get("sources", [])]
        self.last_greeting = False
        self.last_refused = bool(data.get("refused"))
        return {
            "answer": data["answer"],
            "citations": data.get("citations", []),
            "refused": self.last_refused,
            "latency_s": data.get("latency_s"),
            "highlighted_answer": data.get("highlighted_answer"),
        }

    def add_turn(self, role: str, content: str) -> None:
        self.chat_history.append({"role": role, "content": content})

    def clear_history(self) -> None:
        self.chat_history = []


def get_pipeline():
    """Return a pipeline bound to the FastAPI service when it is available.

    Falls back to an in-process pipeline otherwise (e.g. running the UI alone).
    """
    try:
        resp = requests.get(f"{_FASTAPI_URL}/health", timeout=2)
        if resp.status_code == 200 and resp.json().get("retrieval"):
            return _RemotePipeline(_FASTAPI_URL)
    except Exception:
        pass
    from src.api import get_pipeline as _local_get_pipeline

    return _local_get_pipeline()


def _fetch_store_stats() -> dict:
    """Fetch document store statistics from the FastAPI /stats endpoint."""
    try:
        resp = requests.get("http://127.0.0.1:8000/stats", timeout=3)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return {"collections": [], "total_chunks": 0, "total_files": 0, "files": {}}


def _render_header() -> None:
    """Render the app header with an embedded sun/moon theme-toggle button."""
    theme = st.session_state.get("theme", "light")
    icon = "🌙" if theme == "light" else "☀️"
    title = "Switch to dark mode" if theme == "light" else "Switch to light mode"

    # Title column + theme button column
    col_title, col_btn = st.columns([6, 1])
    with col_title:
        st.markdown(
            """
            <div class="app-header">
                <h1>🔬 VLSI RAG Chatbot</h1>
                <p>Retrieval-Augmented Generation for VLSI/EDA domain knowledge</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_btn:
        if st.button(
            icon,
            key="theme_toggle_btn",
            help=title,
            use_container_width=True,
        ):
            st.session_state.theme = "dark" if theme == "light" else "light"
            st.rerun()


def _render_sidebar(pipeline) -> None:
    with st.sidebar:
        st.markdown("### System Status")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                '<div class="metric-card">'
                '<div class="value">✅</div>'
                '<div class="label">llama-server</div>'
                "</div>",
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                '<div class="metric-card">'
                '<div class="value">✅</div>'
                '<div class="label">FastAPI</div>'
                "</div>",
                unsafe_allow_html=True,
            )

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        st.markdown("### Model")
        st.caption("Base: gemma-4-E4B-it-Q4_K_M")
        st.caption("Adapter: vlsi-gemma4-e4b-raft-v4-lora-f16")
        st.caption("Temperature: 0.3 | Top-k: 8")
        st.caption("Chain-of-thought: enabled")
        st.caption("Chat memory: enabled")

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        st.markdown("### About")
        st.markdown(
            "Ask questions about VLSI/EDA topics covered in the ingested "
            "documents — setup/hold timing, SDC constraints, DRC rules, "
            "CDC, floorplanning, physical design, and more."
        )

        # Document Store Stats Panel
        stats = _fetch_store_stats()
        show_stats = st.session_state.get("show_stats", False)
        stats_btn_label = (
            "📊 Hide Document Store" if show_stats else "📊 Show Document Store"
        )
        if st.button(stats_btn_label, use_container_width=True, key="stats_toggle"):
            st.session_state.show_stats = not show_stats
            show_stats = not show_stats

        if show_stats and stats.get("total_chunks", 0) > 0:
            st.markdown(
                f"""
                <div class="stats-panel show">
                    <div class="stat-summary">
                        <span>📁 Documents: <b>{stats.get('total_files', 0)}</b></span>
                        <span>🧩 Chunks: <b>{stats.get('total_chunks', 0)}</b></span>
                    </div>
                    <div style="margin-top: 0.5rem;">
                """,
                unsafe_allow_html=True,
            )
            files = stats.get("files", {})
            if files:
                for src, count in sorted(files.items(), key=lambda x: -x[1]):
                    display_name = src.split("/")[-1] if "/" in src else src
                    display_name = (
                        display_name.split("\\")[-1] if "\\" in display_name else display_name
                    )
                    st.markdown(
                        f"""
                        <div class="stat-row">
                            <span class="stat-file" title="{src}">{display_name}</span>
                            <span class="stat-count">{count}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            st.markdown("</div>", unsafe_allow_html=True)
        elif show_stats:
            st.info("No documents indexed yet. Ingest some PDFs or Markdown files first.")

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        # Conversation export lives at the end of main(), after the chat input,
        # so it always reflects the most recent completed exchange.
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = [
                {"role": "assistant", "content": _GREETING}
            ]
            pipeline.clear_history()
            st.rerun()


def _render_sources(sources: list[dict]) -> None:
    """Render a collapsible Sources section with citation details."""
    if not sources:
        return
    with st.expander("📚 Sources", expanded=False):
        for src in sources:
            snippet = html.escape((src.get("text") or "").strip())
            st.markdown(
                f"""
                <div class="source-card">
                    <h5>[C{src['index']}]</h5>
                    <p>{snippet}</p>
                    <div class="meta">
                        <span>📄 {html.escape(str(src.get('source', 'unknown')))}</span>
                        <span>📖 p. {html.escape(str(src.get('page', '?')))}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=PAGE_ICON,
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    # Initialize theme (light by default; dark is one click away)
    if "theme" not in st.session_state:
        st.session_state.theme = "light"
    # Sync theme from query params (set by the theme-toggle JS on click) so the
    # choice persists across Streamlit reruns.
    try:
        _query_theme = st.query_params.get("theme")
    except Exception:
        _query_theme = None
    if _query_theme:
        st.session_state.theme = _query_theme
    if "show_stats" not in st.session_state:
        st.session_state.show_stats = False

    st.markdown(_CSS_TEMPLATE, unsafe_allow_html=True)
    st.markdown(_OPENCODE_CSS, unsafe_allow_html=True)
    _render_header()

    pipeline = get_pipeline()
    _render_sidebar(pipeline)  # updates st.session_state.theme from the toggle

    # Dark overrides must come after the base CSS to take effect.
    _apply_theme(st.session_state.theme)

    # Welcome message on first load (and after Clear Chat resets to greeting)
    if "messages" not in st.session_state or not st.session_state.messages:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": _GREETING,
            }
        ]

    # Render chat history with per-message citations, latency, and sources.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            # Role label: keeps the prompt and the response clearly separated.
            st.markdown(
                f'<div class="msg-label {message["role"]}">'
                f'{"You" if message["role"] == "user" else "Assistant"}</div>',
                unsafe_allow_html=True,
            )
            content = message.get("content", "")
            # Add hover-inspectable citation tooltips for assistant messages.
            if message["role"] == "assistant" and message.get("citations"):
                source_map = {s["index"]: s for s in message.get("sources", [])}

                def _cite_tooltip(match: re.Match) -> str:
                    k = int(match.group(1))
                    src = source_map.get(k, {})
                    title = f"[{k}] {src.get('source', 'unknown')}"
                    if src.get("page") is not None:
                        title += f", p. {src['page']}"
                    # Keep the title on ONE line: multi-line attribute values
                    # break Streamlit's inline-HTML parsing and the markup
                    # would be shown to the user as escaped text.
                    snippet = " ".join((src.get("text") or "").split())[:120]
                    if snippet:
                        title += f" — {snippet}"
                    safe_title = html.escape(" ".join(title.split()), quote=True)
                    return (
                        f'<span class="cite" title="{safe_title}">'
                        f"{html.escape(match.group(0))}</span>"
                    )

                content = _CITATION_RE.sub(_cite_tooltip, content)
            st.markdown(content, unsafe_allow_html=True)

            # Latency badge (persisted per message)
            if message.get("latency_s"):
                st.markdown(
                    f"<span class='latency-badge'>⏱ {message['latency_s']:.2f}s</span>",
                    unsafe_allow_html=True,
                )

            # Collapsible Sources section under each cited assistant answer.
            if (
                message["role"] == "assistant"
                and message.get("citations")
                and message.get("sources")
            ):
                _render_sources(message["sources"])

    # Chat input
    if prompt := st.chat_input("Ask a VLSI question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(
                '<div class="msg-label user">You</div>',
                unsafe_allow_html=True,
            )
            st.markdown(prompt)

        with st.chat_message("assistant"):
            st.markdown(
                '<div class="msg-label assistant">Assistant</div>',
                unsafe_allow_html=True,
            )
            # ---- FIX 1: CHAT MEMORY ----
            # Pass the full prior conversation history so the model can recall
            # previous turns. Exclude the current user turn (already appended
            # above) to avoid echoing it back as "previous conversation".
            # We set chat_history directly on the pipeline object so this works
            # for both the remote FastAPI pipeline and the local fallback.
            prior_turns = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
            ]
            pipeline.chat_history = [dict(turn) for turn in prior_turns]
            # Small "working" indication while the model handles the prompt.
            _status = st.empty()
            _status.markdown(
                '<div class="working-indicator"><span class="dot"></span>'
                "Working on your prompt…</div>",
                unsafe_allow_html=True,
            )
            result = pipeline.query(prompt)
            _status.empty()
            answer = result["answer"]

            # Use highlighted answer if available and not refused
            if result.get("highlighted_answer") and not result["refused"]:
                display_answer = result["highlighted_answer"]
            else:
                display_answer = answer

            if result["refused"]:
                st.markdown(
                    f"<div class='refusal-msg'>{answer}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(display_answer, unsafe_allow_html=True)

            # Latency badge (persisted per message)
            if result.get("latency_s"):
                st.markdown(
                    f"<span class='latency-badge'>⏱ {result['latency_s']:.2f}s</span>",
                    unsafe_allow_html=True,
                )

            # Collapsible Sources section under each cited answer
            if (
                result["citations"]
                and not pipeline.last_greeting
                and not result["refused"]
            ):
                _render_sources(
                    [
                        {
                            "index": index,
                            "source": chunk.source,
                            "page": chunk.page,
                            "text": chunk.text,
                        }
                        for index, chunk in enumerate(
                            pipeline.last_chunks, start=1
                        )
                    ]
                )

        # Persist turn into pipeline memory for multi-turn context.
        pipeline.add_turn("user", prompt)
        pipeline.add_turn("assistant", answer)

        # Build per-citation source info from the chunks retrieved for this turn.
        sources = []
        for index, chunk in enumerate(pipeline.last_chunks, start=1):
            sources.append(
                {
                    "index": index,
                    "source": chunk.source,
                    "page": chunk.page,
                    "text": chunk.text,
                }
            )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "citations": result["citations"],
                "sources": sources,
                "latency_s": result.get("latency_s"),
            }
        )

    # ---- FIX 2: EXPORT CONVERSATION ----
    # Built outside the `if prompt` block so it always reflects the current
    # session history, including the most recent completed exchange.
    if st.session_state.get("messages"):
        export_data = {
            "exported_at": datetime.now().isoformat(),
            "messages": [
                {
                    "role": m["role"],
                    "content": m.get("content", ""),
                }
                for m in st.session_state.messages
            ],
        }
        st.sidebar.download_button(
            label="📥 Export Conversation",
            data=json.dumps(export_data, indent=2),
            file_name=f"vlsi_rag_chat_{datetime.now():%Y%m%d_%H%M%S}.json",
            mime="application/json",
            use_container_width=True,
            key="export_conversation",
        )
        st.sidebar.markdown('<div class="divider"></div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()