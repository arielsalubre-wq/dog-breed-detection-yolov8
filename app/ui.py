"""
Design system for the Dog Breed Detector app.

One place for: colors, CSS, SVG icons and reusable components (hero, cards,
badges, console, empty states). Every page imports from here so the whole
application looks the same.
"""

import html
import re

import streamlit as st

# ------------------------------------------------------------------ CSS
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --navy:#0e1e30; --navy2:#16283d; --blue:#2563eb; --blue2:#3b82f6; --sky:#93c5fd;
    --slate:#64748b; --line:#e2e8f0; --bg:#f8fafc; --card:#ffffff;
    --ok:#059669; --warn:#d97706; --err:#dc2626;
    --radius:16px;
    --shadow:0 1px 2px rgba(15,35,55,.05), 0 10px 30px -14px rgba(15,35,55,.22);
}

html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
.block-container { padding-top: 1.1rem; padding-bottom: 3rem; max-width: 1280px; }
h1, h2, h3, h4 { color: var(--navy); letter-spacing: -.4px; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { visibility: hidden; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0e1e30 0%, #16283d 55%, #1e3a5f 100%);
    border-right: 1px solid rgba(255,255,255,.06);
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.10); }
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] .stRadio label {
    padding: 9px 14px; border-radius: 10px; width: 100%;
    border: 1px solid transparent; transition: all .15s ease; cursor: pointer;
}
[data-testid="stSidebar"] .stRadio label:hover { background: rgba(255,255,255,.08); }
[data-testid="stSidebar"] .stRadio label:has(input:checked) {
    background: rgba(59,130,246,.20); border-color: rgba(59,130,246,.45);
}
[data-testid="stSidebar"] .stRadio [data-testid="stMarkdownContainer"] p {
    font-size: .92rem; font-weight: 600;
}
[data-testid="stSidebar"] .stRadio input { accent-color: #60a5fa; }

.side-brand { display:flex; gap:12px; align-items:center; margin-bottom:4px; }
.side-brand .logo {
    width:42px; height:42px; border-radius:12px; flex:0 0 42px;
    background: rgba(59,130,246,.18); border:1px solid rgba(120,170,255,.35);
    display:flex; align-items:center; justify-content:center;
}
.side-brand .logo svg { width:24px; height:24px; stroke:#93c5fd; }
.side-brand h3 { color:#fff; margin:0; font-size:1.02rem; font-weight:800; }
.side-brand p { color:#8fa8c2; margin:0; font-size:.72rem; }

.side-info {
    background: rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.10);
    border-radius: 12px; padding: 12px 14px; font-size: .76rem; line-height: 1.5;
}
.side-info b { color:#cfe0f2; }

/* ---------- hero / page header ---------- */
.hero {
    display:flex; gap:18px; align-items:center;
    background:
        radial-gradient(900px 300px at 8% -20%, rgba(59,130,246,.38), transparent 60%),
        linear-gradient(135deg, #0e1e30, #1e3a5f);
    color:#fff; padding: 24px 28px; border-radius: 20px; margin-bottom: 20px;
    border: 1px solid rgba(255,255,255,.06); box-shadow: var(--shadow);
}
.hero .hero-icon {
    width:54px; height:54px; border-radius:14px; flex:0 0 54px;
    background: rgba(59,130,246,.18); border:1px solid rgba(120,170,255,.35);
    display:flex; align-items:center; justify-content:center;
}
.hero .hero-icon svg { width:28px; height:28px; stroke:#93c5fd; }
.hero h2 { color:#fff; margin:0; font-size:1.5rem; font-weight:800; }
.hero p { color:#b9cbe0; margin:5px 0 0; font-size:.93rem; }

.crumb { color: var(--slate); font-size: .78rem; margin: 2px 0 8px; letter-spacing:.2px; }
.crumb span { margin: 0 6px; color:#adbac9; }

/* ---------- section headers ---------- */
.section { margin: 22px 0 10px; }
.section h3 { margin: 0; font-size: 1.06rem; font-weight: 800; }
.section p { margin: 2px 0 0; color: var(--slate); font-size: .85rem; }

/* ---------- cards ---------- */
.card {
    background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
    padding: 18px 20px; box-shadow: var(--shadow); height: 100%;
}
.card h4 { margin: 0 0 6px; font-size: .95rem; font-weight: 800; }
.card p { margin: 0; color: var(--slate); font-size: .84rem; line-height: 1.55; }

.stat-card {
    background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
    padding: 16px 18px; box-shadow: var(--shadow); height: 100%;
}
.stat-top { display:flex; justify-content:space-between; align-items:center; }
.stat-label { color: var(--slate); font-size: .78rem; font-weight: 700;
              text-transform: uppercase; letter-spacing: .06em; }
.stat-icon svg { width:18px; height:18px; stroke:#94a3b8; }
.stat-value { color: var(--navy); font-size: 1.6rem; font-weight: 800; margin-top: 4px; }
.stat-sub { color: var(--slate); font-size: .78rem; margin-top: 2px; }

/* ---------- badges & chips ---------- */
.badge {
    display:inline-flex; align-items:center; gap:6px; padding: 3px 11px;
    border-radius: 999px; font-size: .74rem; font-weight: 700;
}
.badge.ok   { background:#ecfdf5; color:#047857; border:1px solid #a7f3d0; }
.badge.warn { background:#fffbeb; color:#b45309; border:1px solid #fde68a; }
.badge.err  { background:#fef2f2; color:#b91c1c; border:1px solid #fecaca; }
.badge.info { background:#eff6ff; color:#1d4ed8; border:1px solid #bfdbfe; }

.chips { margin: 4px 0 0; }
.chip {
    display:inline-block; padding: 4px 12px; border-radius: 999px; margin: 2px 5px 2px 0;
    background:#eef2f7; color:#33475b; font-size: .8rem; font-weight: 600;
    border: 1px solid #e2e8f0;
}

/* ---------- console ---------- */
.console {
    background: #0b1622; color: #c7d5e5; border-radius: 12px;
    font-family: Consolas, 'Cascadia Mono', monospace; font-size: 12px; line-height: 1.6;
    padding: 14px 16px; max-height: 340px; overflow-y: auto; white-space: pre-wrap;
    border: 1px solid rgba(255,255,255,.06);
}
.console .err  { color: #f87171; }
.console .warn { color: #fbbf24; }
.console .ok   { color: #34d399; }

/* ---------- empty state ---------- */
.empty {
    text-align:center; padding: 34px 20px; border: 1.5px dashed var(--line);
    border-radius: var(--radius); background: #fbfcfe;
}
.empty svg { width:30px; height:30px; stroke:#94a3b8; }
.empty h4 { margin: 8px 0 4px; }
.empty p { color: var(--slate); margin: 0; font-size: .85rem; }

/* ---------- widgets ---------- */
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
    border-radius: 10px; font-weight: 600; border: 1px solid var(--line);
    transition: transform .08s ease, box-shadow .15s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover { transform: translateY(-1px); }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] {
    background: linear-gradient(135deg, var(--blue), var(--blue2)); border: none;
    box-shadow: 0 6px 18px -6px rgba(37,99,235,.55);
}
div[data-testid="stMetric"] {
    background: var(--card); border: 1px solid var(--line); border-radius: 14px;
    padding: 12px 16px; box-shadow: var(--shadow);
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
    color: var(--slate) !important; font-weight: 600;
}
[data-testid="stMetricValue"] { color: var(--navy) !important; font-weight: 800; }
[data-testid="stTabs"] button { font-weight: 700; }
[data-testid="stExpander"] details { border-radius: 12px; border-color: var(--line); }
div[data-testid="stFileUploader"] section {
    border: 1.5px dashed #c7d2e0; border-radius: 14px; background: #fbfcfe;
}
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
div[data-testid="stAlert"] { border-radius: 12px; }

/* ---------- responsive ---------- */
@media (max-width: 900px) {
    .hero { padding: 18px 20px; }
    .hero h2 { font-size: 1.2rem; }
    .block-container { padding-left: 1rem; padding-right: 1rem; }
}
</style>
"""

# ------------------------------------------------------------------ icons
_SVG = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round">{}</svg>'
)

_PATHS = {
    "home": '<path d="M3 11.5 12 4l9 7.5"/><path d="M5 10v10h14V10"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>',
    "database": ('<ellipse cx="12" cy="5" rx="8" ry="3"/>'
                 '<path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/>'
                 '<path d="M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>'),
    "bolt": '<path d="M13 2 4 14h6l-1 8 9-12h-6l1-8z"/>',
    "chart": '<path d="M4 20V10"/><path d="M10 20V4"/><path d="M16 20v-8"/><path d="M22 20H2"/>',
    "paw": ('<circle cx="7" cy="8" r="2"/><circle cx="12" cy="6" r="2"/>'
            '<circle cx="17" cy="8" r="2"/>'
            '<path d="M12 12c-3 0-5 2-5 4.5S9 21 12 21s5-2 5-4.5S15 12 12 12z"/>'),
    "chip": ('<rect x="7" y="7" width="10" height="10" rx="2"/>'
             '<path d="M4 10h3M4 14h3M17 10h3M17 14h3M10 4v3M14 4v3M10 17v3M14 17v3"/>'),
    "upload": '<path d="M12 16V4"/><path d="m6 10 6-6 6 6"/><path d="M4 20h16"/>',
    "image": ('<rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="8.5" cy="10" r="1.5"/>'
              '<path d="m21 15-5-5-9 9"/>'),
    "check": '<path d="m4 12 5 5L20 6"/>',
    "warn": '<path d="M12 3 2 21h20L12 3z"/><path d="M12 10v5"/><circle cx="12" cy="18" r=".5"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 3"/>',
    "video": '<rect x="2" y="6" width="13" height="12" rx="2"/><path d="m15 10 6-3v10l-6-3"/>',
    "camera": ('<path d="M4 8h3l2-3h6l2 3h3a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4'
               'a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/><circle cx="12" cy="13" r="4"/>'),
    "history": '<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/><path d="M12 7v5l3 3"/>',
}


def svg(name: str, size: int = 24) -> str:
    """Inline SVG icon (no external font or CDN needed)."""
    return _SVG.format(_PATHS.get(name, ""))


# ------------------------------------------------------------------ components
def hero(icon_name: str, title: str, subtitle: str):
    st.markdown(
        f'<div class="hero"><div class="hero-icon">{svg(icon_name)}</div>'
        f'<div><h2>{title}</h2><p>{subtitle}</p></div></div>',
        unsafe_allow_html=True)


def crumb(page: str):
    st.markdown(f'<div class="crumb">Dog Breed Detector<span>/</span>{page}</div>',
                unsafe_allow_html=True)


def section(title: str, sub: str = ""):
    extra = f"<p>{sub}</p>" if sub else ""
    st.markdown(f'<div class="section"><h3>{title}</h3>{extra}</div>',
                unsafe_allow_html=True)


def card(title: str, body: str):
    st.markdown(f'<div class="card"><h4>{title}</h4><p>{body}</p></div>',
                unsafe_allow_html=True)


def stat_card(label: str, value, sub: str = "", icon_name: str = ""):
    st.markdown(
        f'<div class="stat-card"><div class="stat-top">'
        f'<span class="stat-label">{label}</span>'
        f'<span class="stat-icon">{svg(icon_name) if icon_name else ""}</span></div>'
        f'<div class="stat-value">{value}</div>'
        f'<div class="stat-sub">{sub}</div></div>',
        unsafe_allow_html=True)


def badge(text: str, kind: str = "info") -> str:
    return f'<span class="badge {kind}">{text}</span>'


def chips(*labels: str):
    st.markdown('<div class="chips">' +
                "".join(f'<span class="chip">{l}</span>' for l in labels) +
                '</div>', unsafe_allow_html=True)


def empty_state(icon_name: str, title: str, text: str):
    st.markdown(
        f'<div class="empty">{svg(icon_name)}<h4>{title}</h4><p>{text}</p></div>',
        unsafe_allow_html=True)


# ------------------------------------------------------------------ console
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def clean_lines(lines):
    """Strip ANSI codes and carriage returns, drop empty lines."""
    out = []
    for line in lines:
        line = _ANSI.sub("", line).replace("\r", "").rstrip()
        if line.strip():
            out.append(line)
    return out


def console_html(lines, max_lines: int = 80) -> str:
    """Dark, scrollable console with colored error/warning/success lines."""
    rows = []
    for line in clean_lines(lines[-max_lines:]):
        low = line.lower()
        cls = ""
        if "error" in low or "traceback" in low or "exception" in low:
            cls = "err"
        elif "warning" in low or "warn" in low:
            cls = "warn"
        elif any(k in low for k in ("done", "finished", "complete", "results saved")):
            cls = "ok"
        rows.append(f'<span class="{cls}">{html.escape(line)}</span>')
    return '<div class="console">' + "<br>".join(rows) + "</div>"
