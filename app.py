"""
FreshMart Insight — Retail Customer Intelligence Dashboard
K-Means Clustering (RFM) + Association Rules (Apriori)
"""
import ast
import json
from html import escape
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="FreshMart Insight | Retail Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# 2. DESIGN TOKENS, IMAGES & CSS
# ============================================================
GREEN = "#B3202A"
GREEN_DARK = "#6E1419"
GREEN_SOFT = "#FCEBEA"
ORANGE = "#F2B53A"
ORANGE_SOFT = "#FFF6E0"
INK = "#1B2430"
MUTED = "#6B7380"

# Foto supermarket dari Unsplash (gratis dipakai). Jika gagal dimuat,
# tampilan otomatis memakai gradien warna di bawahnya.
IMG_HERO = "https://images.unsplash.com/photo-1542838132-92c53300491e?auto=format&fit=crop&w=1600&q=70"
IMG_AISLE = "https://images.unsplash.com/photo-1578916171728-46686eac8d58?auto=format&fit=crop&w=900&q=70"
IMG_PRODUCE = "https://images.unsplash.com/photo-1488459716781-31db52582fe9?auto=format&fit=crop&w=900&q=70"
IMG_BASKET = "https://images.unsplash.com/photo-1534723452862-4c874018d66d?auto=format&fit=crop&w=900&q=70"

SEGMENT_STYLE = {
    0: {"color": "#E0A526", "soft": "#FFF6E0", "icon": "💤", "tag": "Perlu Reaktivasi"},
    1: {"color": "#E0605A", "soft": "#FDEEEC", "icon": "🛒", "tag": "Potensi Tumbuh"},
    2: {"color": "#8E1B22", "soft": "#F8E4E5", "icon": "👑", "tag": "Pelanggan Utama"},
}
FALLBACK_COLORS = ["#8E44AD", "#16A085", "#C0392B", "#2C3E50"]


def segment_style(cluster_id: int) -> dict:
    if int(cluster_id) in SEGMENT_STYLE:
        return SEGMENT_STYLE[int(cluster_id)]
    color = FALLBACK_COLORS[int(cluster_id) % len(FALLBACK_COLORS)]
    return {"color": color, "soft": "#F3F4F6", "icon": "🧺", "tag": "Segmen"}


def html(block: str):
    """Render HTML tanpa indentasi (supaya tidak dianggap code block markdown)."""
    cleaned = "\n".join(line.strip() for line in block.strip().splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


CART_SVG = """
<svg viewBox="0 0 420 320" xmlns="http://www.w3.org/2000/svg" class="hero-svg">
<defs>
<linearGradient id="bagG" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#F7D9B5"/><stop offset="1" stop-color="#E9B97F"/></linearGradient>
<linearGradient id="cartG" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#FFFFFF"/><stop offset="1" stop-color="#FBE3E4"/></linearGradient>
</defs>
<ellipse cx="215" cy="292" rx="165" ry="14" fill="rgba(0,0,0,.18)"/>
<circle cx="170" cy="118" r="30" fill="#F2B53A"/><path d="M170 88 q6 -14 18 -14" stroke="#2E7D32" stroke-width="5" fill="none" stroke-linecap="round"/>
<circle cx="228" cy="108" r="27" fill="#E5484D"/><path d="M228 82 q-2 -12 8 -18" stroke="#5D4037" stroke-width="4" fill="none" stroke-linecap="round"/><ellipse cx="240" cy="72" rx="10" ry="5" fill="#43A047" transform="rotate(-25 240 72)"/>
<rect x="258" y="58" width="26" height="78" rx="9" fill="#4FC3F7"/><rect x="264" y="44" width="14" height="18" rx="3" fill="#0288D1"/><rect x="258" y="84" width="26" height="20" fill="#FFFFFF" opacity=".85"/>
<path d="M120 112 q20 -34 58 -20 l-8 40 z" fill="#FFD54F"/>
<rect x="292" y="40" width="22" height="96" rx="11" fill="#D9A45B" transform="rotate(18 303 88)"/><path d="M300 58 l12 -4 M298 76 l12 -4 M296 94 l12 -4" stroke="#B07B36" stroke-width="3" stroke-linecap="round" transform="rotate(18 303 88)"/>
<ellipse cx="200" cy="140" rx="38" ry="16" fill="#C8A165"/><path d="M174 134 l6 10 M194 130 l6 12 M214 130 l6 12" stroke="#A47C45" stroke-width="3"/>
<path d="M70 70 h38 l40 150 h180 l34 -112" fill="none" stroke="#FFFFFF" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M112 120 h250 l-30 100 h-185 z" fill="url(#cartG)" stroke="#FFFFFF" stroke-width="6" stroke-linejoin="round"/>
<path d="M140 145 h210 M150 172 h190 M160 198 h170" stroke="#F3B9BC" stroke-width="4"/>
<path d="M175 120 l10 100 M215 120 l5 100 M255 120 l0 100 M295 120 l-6 100 M335 120 l-14 100" stroke="#F3B9BC" stroke-width="4"/>
<circle cx="170" cy="262" r="18" fill="#1B2430"/><circle cx="170" cy="262" r="7" fill="#FFFFFF"/>
<circle cx="310" cy="262" r="18" fill="#1B2430"/><circle cx="310" cy="262" r="7" fill="#FFFFFF"/>
<path d="M148 220 l10 26 h150" fill="none" stroke="#FFFFFF" stroke-width="8" stroke-linecap="round"/>
<path d="M360 40 l5 12 l12 5 l-12 5 l-5 12 l-5 -12 l-12 -5 l12 -5 z" fill="#FFE08A"/>
<path d="M60 170 l3 8 l8 3 l-8 3 l-3 8 l-3 -8 l-8 -3 l8 -3 z" fill="#FFE08A"/>
<g transform="rotate(12 360 190)"><path d="M340 168 h44 l14 22 l-14 22 h-44 z" fill="#F2B53A"/><circle cx="352" cy="190" r="4" fill="#FFFFFF"/><text x="362" y="196" font-family="Poppins, sans-serif" font-size="15" font-weight="800" fill="#FFFFFF">%</text></g>
</svg>
"""

LOGO_SVG = """
<svg viewBox="0 0 40 40" width="38" height="38" xmlns="http://www.w3.org/2000/svg">
<rect width="40" height="40" rx="12" fill="#B3202A"/>
<path d="M9 12 h4 l4 14 h12 l3 -10 h-17" fill="none" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
<circle cx="18" cy="30" r="2.2" fill="#F2B53A"/><circle cx="28" cy="30" r="2.2" fill="#F2B53A"/>
</svg>
"""

html(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

:root {
--green: #B3202A; --green-dark: #6E1419; --green-soft: #FCEBEA;
--orange: #F2B53A; --orange-soft: #FFF6E0;
--ink: #1B2430; --muted: #6B7380; --line: #EFE6E3; --canvas: #FBF7F4;
}

html, body, [class*="css"], [data-testid="stAppViewContainer"], .stMarkdown, button, input, textarea {
font-family: 'Poppins', sans-serif !important;
}
.stApp { background: var(--canvas); color: var(--ink); }

/* --- sembunyikan sidebar & header bawaan, navigasi pindah ke atas --- */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none !important; }
[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stToolbar"] { right: 1rem; }
.block-container { padding-top: 1.1rem !important; padding-bottom: 3rem; max-width: 1280px; }
footer { visibility: hidden; }

h1, h2, h3, h4 { font-family: 'Poppins', sans-serif !important; color: var(--ink); letter-spacing: -0.4px; }

/* --- NAVBAR --- */
.navbar { display:flex; align-items:center; justify-content:space-between; background:#FFFFFF; border:1px solid var(--line);
border-radius:18px; padding:12px 20px; box-shadow:0 6px 24px rgba(60,20,20,.06); margin-bottom:10px; }
.brand { display:flex; align-items:center; gap:12px; }
.brand-name { font-weight:800; font-size:1.15rem; color:var(--ink); line-height:1.1; }
.brand-name span { color: var(--green); }
.brand-sub { font-size:.74rem; color:var(--muted); font-weight:500; }
.nav-badges { display:flex; gap:8px; flex-wrap:wrap; }
.badge { font-size:.72rem; font-weight:700; padding:6px 11px; border-radius:999px; background:var(--green-soft); color:var(--green); }
.badge.orange { background:var(--orange-soft); color:#A86F00; }

/* tombol navigasi (segmented control, key="nav") */
.st-key-nav, .st-key-nav [data-testid="stButtonGroup"] { width:100% !important; }
.st-key-nav [role="radiogroup"] { width:100%; display:flex; flex-wrap:nowrap; gap:6px; background:#FFFFFF; border:1px solid var(--line);
border-radius:16px; padding:6px; box-shadow:0 4px 16px rgba(60,20,20,.04); }
.st-key-nav button { flex:1 1 0; max-width:none !important; border:0 !important; border-radius:12px !important; background:transparent !important;
color:var(--muted) !important; min-height:2.8rem; transition:all .15s ease; }
.st-key-nav button p { font-weight:700 !important; font-size:.92rem; }
.st-key-nav button:hover { background:var(--green-soft) !important; color:var(--green) !important; }
.st-key-nav button[aria-checked="true"] { background:linear-gradient(135deg, #B3202A, #D2353D) !important; box-shadow:0 6px 16px rgba(179,32,42,.25); }
.st-key-nav button[aria-checked="true"] p { color:#FFFFFF !important; }
/* pills pemilih segmen */
.st-key-seg_pick button[aria-checked="true"] { background:var(--green) !important; border-color:var(--green) !important; }
.st-key-seg_pick button[aria-checked="true"] p { color:#FFFFFF !important; }
.st-key-seg_pick button p { font-weight:700 !important; }
/* --- HERO --- */
.hero { position:relative; overflow:hidden; border-radius:26px; padding:44px 46px; margin:18px 0 26px 0; color:#FFFFFF;
display:grid; grid-template-columns: 1.25fr .9fr; gap:20px; align-items:center;
box-shadow:0 18px 40px rgba(110,20,25,.22); }
.hero.home { background-image: linear-gradient(110deg, rgba(90,15,20,.96) 0%, rgba(179,32,42,.90) 48%, rgba(179,32,42,.55) 100%), var(--hero-img), linear-gradient(120deg,#6E1419,#D2353D); background-size:cover; background-position:center; }
.hero .eyebrow { display:inline-block; background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25); padding:6px 12px;
border-radius:999px; font-size:.72rem; font-weight:800; letter-spacing:1.4px; text-transform:uppercase; margin-bottom:16px; }
.hero h1 { color:#FFFFFF !important; font-size:2.6rem; line-height:1.12; margin:0 0 14px 0; font-weight:800; }
.hero h1 em { font-style:normal; color:#FFD45C; }
.hero p { color:rgba(255,255,255,.88); font-size:1.02rem; line-height:1.65; margin:0 0 22px 0; max-width:560px; }
.hero-chips { display:flex; gap:10px; flex-wrap:wrap; }
.hero-chip { background:#FFFFFF; color:var(--green-dark); font-weight:700; font-size:.82rem; padding:9px 14px; border-radius:12px; }
.hero-chip.ghost { background:rgba(255,255,255,.12); color:#FFFFFF; border:1px solid rgba(255,255,255,.3); }
.hero-svg { width:100%; max-width:420px; display:block; margin-left:auto; filter: drop-shadow(0 10px 20px rgba(0,0,0,.18)); }

.page-hero { border-radius:22px; padding:30px 34px; margin:18px 0 22px 0; color:#FFFFFF; position:relative; overflow:hidden;
background-size:cover; background-position:center; box-shadow:0 12px 30px rgba(110,20,25,.16); }
.page-hero h1 { color:#FFFFFF !important; font-size:2rem; margin:6px 0 8px 0; font-weight:800; }
.page-hero p { color:rgba(255,255,255,.9); margin:0; max-width:720px; line-height:1.6; }
.page-hero .eyebrow { font-size:.72rem; font-weight:800; letter-spacing:1.6px; text-transform:uppercase; color:#FFD45C; }
.page-hero .deco { position:absolute; right:28px; top:50%; transform:translateY(-50%); font-size:4.6rem; opacity:.9; }

/* --- KPI cards --- */
.kpi-grid { display:grid; grid-template-columns:repeat(4, 1fr); gap:16px; margin-bottom:8px; }
.kpi { background:#FFFFFF; border:1px solid var(--line); border-radius:20px; padding:20px; display:flex; gap:14px; align-items:center;
box-shadow:0 6px 20px rgba(60,20,20,.04); transition: transform .15s ease, box-shadow .15s ease; }
.kpi:hover { transform: translateY(-3px); box-shadow:0 12px 28px rgba(60,20,20,.08); }
.kpi-icon { width:52px; height:52px; border-radius:16px; display:flex; align-items:center; justify-content:center; font-size:1.55rem; flex-shrink:0; }
.kpi-label { color:var(--muted); font-size:.8rem; font-weight:600; }
.kpi-value { color:var(--ink); font-size:1.55rem; font-weight:800; line-height:1.2; }
.kpi-sub { color:var(--muted); font-size:.72rem; }

/* --- section titles --- */
.kicker { color:var(--green); text-transform:uppercase; font-size:.72rem; font-weight:800; letter-spacing:1.5px; margin:26px 0 2px 0; }
.section-title { font-size:1.45rem; font-weight:800; color:#6E1419; margin:0 0 4px 0; }
.section-desc { color:var(--muted); font-size:.92rem; margin:0 0 14px 0; }

/* --- generic cards --- */
.card { background:#FFFFFF; border:1px solid var(--line); border-radius:20px; padding:20px 22px; box-shadow:0 6px 20px rgba(60,20,20,.04); height:100%; }
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) { border-radius:20px !important; }
div[data-testid="stVerticalBlockBorderWrapper"] { background:#FFFFFF; border-color: var(--line) !important; border-radius:20px !important; box-shadow:0 6px 20px rgba(60,20,20,.04); }
[data-testid="stLayoutWrapper"] > div[data-testid="stVerticalBlock"] { border-radius:20px; }

/* steps */
.steps { display:grid; grid-template-columns:repeat(3,1fr); gap:16px; }
.step { background:#FFFFFF; border:1px solid var(--line); border-radius:20px; padding:22px; position:relative; }
.step-num { position:absolute; top:16px; right:18px; font-size:2.4rem; font-weight:800; color:#F3ECEA; }
.step-icon { width:48px; height:48px; border-radius:14px; background:var(--green-soft); display:flex; align-items:center; justify-content:center; font-size:1.4rem; margin-bottom:12px; }
.step h4 { margin:0 0 6px 0; font-size:1.02rem; }
.step p { margin:0; color:var(--muted); font-size:.86rem; line-height:1.55; }

/* segment cards */
.seg-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:16px; }
.seg-card { background:#FFFFFF; border:1px solid var(--line); border-radius:22px; overflow:hidden; box-shadow:0 6px 20px rgba(60,20,20,.04); }
.seg-top { padding:18px 20px 14px 20px; display:flex; align-items:center; gap:12px; }
.seg-emoji { width:50px; height:50px; border-radius:15px; display:flex; align-items:center; justify-content:center; font-size:1.5rem; }
.seg-name { font-weight:800; font-size:1rem; line-height:1.25; color:var(--ink); }
.seg-tag { font-size:.7rem; font-weight:800; text-transform:uppercase; letter-spacing:1px; }
.seg-stats { display:grid; grid-template-columns:repeat(3,1fr); border-top:1px solid var(--line); }
.seg-stats div { padding:12px 6px; text-align:center; border-right:1px solid var(--line); }
.seg-stats div:last-child { border-right:0; }
.seg-stats b { display:block; font-size:1rem; color:var(--ink); }
.seg-stats span { font-size:.7rem; color:var(--muted); font-weight:600; }
.seg-foot { padding:12px 20px 16px 20px; font-size:.82rem; color:var(--muted); line-height:1.5; }
.seg-bar { height:6px; border-radius:6px; background:#F3ECEA; margin:0 20px 4px 20px; overflow:hidden; }
.seg-bar > i { display:block; height:100%; border-radius:6px; }

/* photo tiles */
.photo-grid { display:grid; grid-template-columns:1.3fr 1fr 1fr; gap:16px; }
.photo { border-radius:22px; min-height:210px; background-size:cover; background-position:center; position:relative; overflow:hidden;
display:flex; align-items:flex-end; padding:18px; color:#FFFFFF; box-shadow:0 10px 26px rgba(60,20,20,.12); }
.photo b { font-size:1.05rem; display:block; }
.photo span { font-size:.8rem; opacity:.9; }

/* recommendation */
.basket { display:flex; align-items:center; gap:14px; flex-wrap:wrap; background:#FFFFFF; border:1px dashed #EBC2C4; border-radius:18px; padding:16px 18px; }
.chip { display:inline-flex; align-items:center; gap:8px; background:var(--green-soft); color:var(--green-dark); font-weight:700; font-size:.85rem; padding:9px 14px; border-radius:12px; }
.arrow { font-size:1.4rem; color:var(--orange); font-weight:800; }
.rec-grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(290px, 1fr)); gap:16px; margin-top:14px; }
.rec { background:#FFFFFF; border:1px solid var(--line); border-radius:20px; padding:18px; position:relative; box-shadow:0 6px 20px rgba(60,20,20,.05); transition: transform .15s ease; }
.rec:hover { transform: translateY(-3px); box-shadow:0 14px 30px rgba(60,20,20,.09); }
.rec-rank { position:absolute; top:14px; right:14px; background:var(--orange-soft); color:#A86F00; font-weight:800; font-size:.72rem; padding:4px 9px; border-radius:999px; }
.rec-thumb { min-width:56px; width:auto; padding:0 10px; gap:2px; height:56px; border-radius:16px; display:inline-flex; align-items:center; justify-content:center; font-size:1.7rem; background:linear-gradient(135deg,#FFF6E0,#FFE9B8); margin-bottom:12px; }
.rec-name { font-weight:800; font-size:.95rem; color:var(--ink); line-height:1.35; margin-bottom:12px; min-height:2.6em; }
.meter { margin-bottom:8px; }
.rec-cond { background:#FFF6E0; border:1px dashed #F2B53A; color:#7A5200; border-radius:12px; padding:8px 10px; font-size:.78rem; margin:-4px 0 12px 0; line-height:1.45; }
.rec-cond b { color:#6E1419; }
.meter-top { display:flex; justify-content:space-between; font-size:.74rem; color:var(--muted); font-weight:600; margin-bottom:4px; }
.meter-top b { color:var(--ink); }
.meter-bar { height:7px; background:#F3ECEA; border-radius:7px; overflow:hidden; }
.meter-bar i { display:block; height:100%; border-radius:7px; background:linear-gradient(90deg,#D2353D,#B3202A); }
.meter-bar i.lift { background:linear-gradient(90deg,#F7CF6B,#F2B53A); }
.source-pill { display:inline-block; font-size:.78rem; font-weight:700; padding:7px 12px; border-radius:999px; }
.profile { display:flex; gap:18px; align-items:center; border-radius:20px; padding:20px 22px; border:1px solid var(--line); }
.profile .big { font-size:2.3rem; width:66px; height:66px; border-radius:20px; display:flex; align-items:center; justify-content:center; background:#FFFFFF; }
.profile-stats { display:flex; gap:28px; margin-left:auto; flex-wrap:wrap; }
.profile-stats b { display:block; font-size:1.2rem; color:var(--ink); }
.profile-stats span { font-size:.72rem; color:var(--muted); font-weight:700; text-transform:uppercase; letter-spacing:.6px; }

.metric-help { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; }
.metric-help .card b { font-size:.98rem; }
.metric-help .card p { color:var(--muted); font-size:.85rem; margin:6px 0 0 0; line-height:1.55; }

/* widgets */
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
border-radius:12px; font-weight:700; min-height:2.8rem; transition:all .15s ease; }
.stButton > button[kind="primary"] { background:linear-gradient(135deg,#D2353D,#8E1B22); border:0; color:#FFFFFF; box-shadow:0 8px 18px rgba(179,32,42,.3); }
.stButton > button[kind="primary"]:hover { transform:translateY(-1px); box-shadow:0 12px 24px rgba(179,32,42,.38); color:#FFFFFF; }
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input { border-radius:10px; }
[data-testid="stDataFrame"] { border-radius:14px; overflow:hidden; }
div[data-testid="stAlert"] { border-radius:14px; }

.footer { margin-top:40px; border-radius:22px; background:#6E1419; color:rgba(255,255,255,.8); padding:26px 30px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; font-size:.82rem; }
.footer b { color:#FFFFFF; font-size:1rem; }

@media (max-width: 900px) {
.hero { grid-template-columns:1fr; padding:30px 26px; }
.hero h1 { font-size:1.9rem; }
.kpi-grid { grid-template-columns:repeat(2,1fr); }
.steps, .seg-grid, .photo-grid, .metric-help { grid-template-columns:1fr; }
.nav-badges { display:none; }
.page-hero .deco { display:none; }
}
</style>
"""
)


# ============================================================
# 3. PATHS & ASSET LOADING
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def locate_file(filename: str) -> Path | None:
    """Cari file di folder utama, data/, atau dashboard_assets/."""
    for candidate in [BASE_DIR / filename, DATA_DIR / filename, BASE_DIR / "dashboard_assets" / filename]:
        if candidate.exists():
            return candidate
    return None


@st.cache_data(show_spinner=False)
def read_csv_file(path_string: str) -> pd.DataFrame:
    return pd.read_csv(path_string)


@st.cache_resource(show_spinner=False)
def read_joblib_file(path_string: str):
    return joblib.load(path_string)


def load_optional_csv(filename: str) -> pd.DataFrame:
    path = locate_file(filename)
    if path is None:
        return pd.DataFrame()
    try:
        return read_csv_file(str(path))
    except Exception as exc:
        st.error(f"Gagal membaca {filename}: {exc}")
        return pd.DataFrame()


def load_optional_model(filename: str):
    path = locate_file(filename)
    if path is None:
        return None
    try:
        return read_joblib_file(str(path))
    except Exception as exc:
        st.error(f"Gagal membaca {filename}: {exc}")
        return None


rfm = load_optional_csv("rfm.csv")
rules_global_raw = load_optional_csv("rules_global.csv")
rules_cluster_raw = load_optional_csv("rules_cluster.csv")
legacy_rules_raw = load_optional_csv("rules.csv")

# rules.csv lama tetap didukung: ada kolom Cluster -> aturan per cluster, selain itu global
if not legacy_rules_raw.empty:
    legacy_is_cluster = "cluster" in {str(c).strip().lower() for c in legacy_rules_raw.columns}
    if rules_cluster_raw.empty and legacy_is_cluster:
        rules_cluster_raw = legacy_rules_raw.copy()
    elif rules_global_raw.empty and not legacy_is_cluster:
        rules_global_raw = legacy_rules_raw.copy()

kmeans_model = load_optional_model("model.pkl")
scaler = load_optional_model("scaler.pkl")


# ============================================================
# 4. DATA NORMALIZATION & RULE PARSING
# ============================================================
def parse_itemset(value: Any) -> set[str]:
    """Mendukung list/set, JSON string, string set Python, dan frozenset(...)."""
    if value is None:
        return set()
    if isinstance(value, (set, frozenset, list, tuple)):
        return {str(i).strip() for i in value if str(i).strip()}
    if isinstance(value, float) and np.isnan(value):
        return set()

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return set()

    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, (list, tuple, set)):
                return {str(i).strip() for i in parsed if str(i).strip()}
        except Exception:
            pass

    if text.startswith("frozenset(") and text.endswith(")"):
        text = text[len("frozenset("):-1].strip()

    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (set, frozenset, list, tuple)):
            return {str(i).strip() for i in parsed if str(i).strip()}
        if isinstance(parsed, str):
            return {parsed.strip()} if parsed.strip() else set()
    except Exception:
        pass

    if " + " in text:
        return {p.strip().strip("'\"") for p in text.split(" + ") if p.strip()}
    return {text.strip("'\"")}


def normalize_rules(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()

    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    rename_map = {}
    if "antecedents" not in df.columns and "antecedent" in df.columns:
        rename_map["antecedent"] = "antecedents"
    if "consequents" not in df.columns and "consequent" in df.columns:
        rename_map["consequent"] = "consequents"
    df = df.rename(columns=rename_map)

    required = {"antecedents", "consequents", "support", "confidence", "lift"}
    missing = required - set(df.columns)
    if missing:
        st.warning("Kolom pada file aturan asosiasi belum lengkap: " + ", ".join(sorted(missing)))
        return pd.DataFrame()

    df["antecedents"] = df["antecedents"].apply(parse_itemset)
    df["consequents"] = df["consequents"].apply(parse_itemset)
    for col in ["support", "confidence", "lift"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["support", "confidence", "lift"]).copy()
    a_len = df["antecedents"].apply(len)
    c_len = df["consequents"].apply(len)
    df = df[a_len.isin([1, 2]) & c_len.isin([1, 2]) & (a_len + c_len == 3)].copy()
    df["rule_type"] = df["antecedents"].apply(lambda s: "1 → 2" if len(s) == 1 else "2 → 1")

    if "Cluster" in df.columns:
        df["Cluster"] = pd.to_numeric(df["Cluster"], errors="coerce")
    if "Segment" not in df.columns:
        df["Segment"] = np.nan
    return df.reset_index(drop=True)


def normalize_rfm(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return raw

    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    aliases = {
        "customerid": "CustomerID", "customer_id": "CustomerID", "recency": "Recency",
        "frequency": "Frequency", "monetary": "Monetary", "cluster": "Cluster", "segment": "Segment",
    }
    rename = {}
    for col in df.columns:
        key = col.lower().replace(" ", "").replace("-", "_")
        if key in aliases:
            rename[col] = aliases[key]
    df = df.rename(columns=rename)

    required = {"CustomerID", "Recency", "Frequency", "Monetary", "Cluster"}
    if required - set(df.columns):
        st.error("Kolom rfm.csv belum lengkap. Kolom yang dibutuhkan: " + ", ".join(sorted(required)))
        return pd.DataFrame()

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=list(required)).copy()
    df["CustomerID"] = df["CustomerID"].astype("int64")
    df["Cluster"] = df["Cluster"].astype("int64")

    default_names = df["Cluster"].apply(lambda v: f"Cluster {v}")
    df["Segment"] = default_names if "Segment" not in df.columns else df["Segment"].fillna(default_names)
    return df.reset_index(drop=True)


rules_global = normalize_rules(rules_global_raw)
rules_cluster = normalize_rules(rules_cluster_raw)
rfm = normalize_rfm(rfm)

# Lengkapi nama segmen di rules_cluster dari rfm.csv bila kosong
if not rules_cluster.empty and "Cluster" in rules_cluster.columns and not rfm.empty:
    cluster_segment_map = (
        rfm.groupby("Cluster")["Segment"]
        .agg(lambda v: v.mode().iloc[0] if not v.mode().empty else str(v.iloc[0]))
        .to_dict()
    )
    rules_cluster["Segment"] = rules_cluster.apply(
        lambda row: row["Segment"] if pd.notna(row["Segment"])
        else cluster_segment_map.get(row["Cluster"], f"Cluster {int(row['Cluster'])}"),
        axis=1,
    )


# ============================================================
# 5. HELPERS
# ============================================================
def format_product_set(items: set[str]) -> str:
    return " + ".join(sorted(items))


def get_item_emoji(item_name: str) -> str:
    name = str(item_name).upper()
    mapping = [
        (["TEACUP", "MUG", "CUP", "SAUCER"], "☕"),
        (["CAKE", "BAKING", "CUPCASE", "CASES"], "🧁"),
        (["LUNCH", "BOX"], "🍱"),
        (["BOTTLE", "WATER"], "🧴"),
        (["BAG", "TOTE", "BACKPACK"], "👜"),
        (["LIGHT", "CANDLE", "LANTERN", "HOLDER"], "🕯️"),
        (["HEART", "LOVE"], "❤️"),
        (["CHRISTMAS", "SANTA", "XMAS"], "🎄"),
        (["BIRD", "ANIMAL", "DOG", "CAT", "RABBIT"], "🐦"),
        (["TOY", "GAME", "PLAY", "DOLLY"], "🧸"),
        (["CARD", "PAPER", "NOTE", "WRAP", "PENCIL", "PEN"], "📝"),
        (["TIN", "JAR"], "🥫"),
        (["FLOWER", "ROSE", "GARDEN"], "🌷"),
        (["PLATE", "BOWL", "DISH", "SPOON"], "🍽️"),
        (["SIGN", "FRAME", "CLOCK"], "🖼️"),
        (["BUNTING", "PARTY", "BALLOON"], "🎉"),
    ]
    for words, emoji in mapping:
        if any(w in name for w in words):
            return emoji
    return "🛍️"


def get_segment_name(cluster_id: int) -> str:
    if rfm.empty:
        return f"Cluster {cluster_id}"
    rows = rfm.loc[rfm["Cluster"] == int(cluster_id), "Segment"]
    if rows.empty:
        return f"Cluster {cluster_id}"
    modes = rows.mode()
    return str(modes.iloc[0] if not modes.empty else rows.iloc[0])


def segment_strategy(segment_name: str) -> str:
    name = segment_name.lower()
    if "rendah" in name or "reaktivasi" in name:
        return "Kirim voucher comeback & promo bundling hemat untuk menarik mereka kembali belanja."
    if "reguler" in name or "berkembang" in name:
        return "Dorong naik kelas lewat cross-selling dan paket bundling produk yang sering dibeli bersama."
    if "tinggi" in name or "aktif" in name:
        return "Pertahankan lewat program loyalitas, akses produk baru, dan rekomendasi personal."
    return "Gunakan rekomendasi produk berbasis pola pembelian untuk segmen ini."


def available_products() -> list[str]:
    products: set[str] = set()
    for table in [rules_global, rules_cluster]:
        if table.empty:
            continue
        for values in table["antecedents"]:
            products.update(values)
        for values in table["consequents"]:
            products.update(values)
    return sorted(products)


def rule_table_for_cluster(cluster_id: int) -> pd.DataFrame:
    if rules_cluster.empty or "Cluster" not in rules_cluster.columns:
        return pd.DataFrame()
    return rules_cluster[pd.to_numeric(rules_cluster["Cluster"], errors="coerce") == int(cluster_id)].copy()


def find_recommendations(cluster_id, selected_products, min_confidence=0.50, min_lift=1.00, top_n=10):
    """
    Urutan pencarian (berhenti di tahap pertama yang menemukan hasil):
    1. "exact"   : sisi kiri aturan PERSIS = produk pilihan (segmen, lalu global)
    2. "partial" : (khusus 1 produk) aturan 2 -> 1 yang sisi KIRI-nya memuat produk
                   pilihan; produk pasangannya ditampilkan sebagai syarat
                   "jika juga membeli ..." (segmen, lalu global)
    3. "cooccur" : aturan yang memuat produk pilihan di sisi mana pun, termasuk
                   sisi KANAN. Arah aturannya terbalik, jadi Confidence tidak
                   dipakai; yang ditampilkan adalah produk yang "sering dibeli
                   bersama" dengan ukuran Lift & Support (keduanya simetris).
    """
    selected = {str(i).strip() for i in selected_products if str(i).strip()}
    if len(selected) not in [1, 2]:
        return pd.DataFrame(), "Input harus berisi satu atau dua produk.", False

    def passes(df: pd.DataFrame, use_conf: bool = True) -> pd.DataFrame:
        mask = df["lift"] > min_lift
        if use_conf:
            mask &= df["confidence"] >= min_confidence
        return df[mask].copy()

    def exact(table):
        if table is None or table.empty:
            return pd.DataFrame()
        mask = [a == selected for a in table["antecedents"]]
        return passes(table[np.array(mask, dtype=bool)])

    def partial(table):
        if table is None or table.empty:
            return pd.DataFrame()
        mask = [
            len(a) == 2 and selected < a and not (c & selected)
            for a, c in zip(table["antecedents"], table["consequents"])
        ]
        return passes(table[np.array(mask, dtype=bool)])

    def cooccur(table):
        if table is None or table.empty:
            return pd.DataFrame()
        mask = [
            selected <= (a | c) and not selected <= a
            for a, c in zip(table["antecedents"], table["consequents"])
        ]
        return passes(table[np.array(mask, dtype=bool)], use_conf=False)

    segment_name = get_segment_name(cluster_id)
    cluster_table = rule_table_for_cluster(cluster_id)
    candidates = [
        ("exact", exact, cluster_table, f"Aturan asosiasi segmen: {segment_name}", False),
        ("exact", exact, rules_global, "Aturan asosiasi global (alternatif)", True),
    ]
    if len(selected) == 1:
        candidates += [
            ("partial", partial, cluster_table, f"Pola 2 → 1 segmen: {segment_name} (alternatif)", False),
            ("partial", partial, rules_global, "Pola 2 → 1 global (alternatif)", True),
        ]
    candidates += [
        ("cooccur", cooccur, cluster_table, f"Sering dibeli bersama · segmen: {segment_name}", False),
        ("cooccur", cooccur, rules_global, "Sering dibeli bersama · global", True),
    ]

    matched, mode, source, is_global = pd.DataFrame(), "exact", candidates[1][3], True
    for m, finder, table, src, glob in candidates:
        matched = finder(table)
        if not matched.empty:
            mode, source, is_global = m, src, glob
            break
    if matched.empty:
        return pd.DataFrame(), source, is_global

    if mode == "cooccur":
        matched["_rec"] = matched.apply(lambda r: (r["antecedents"] | r["consequents"]) - selected, axis=1)
        matched["confidence"] = np.nan  # arah aturan tidak sesuai, confidence tidak berlaku
        matched = matched.sort_values(["lift", "support"], ascending=False)
        pattern = "Bersama"
    else:
        matched["_rec"] = matched["consequents"]
        matched = matched.sort_values(["confidence", "lift", "support"], ascending=False)
        pattern = None

    matched["_key"] = matched["_rec"].apply(lambda s: tuple(sorted(s)))
    matched = matched.drop_duplicates("_key").head(top_n)

    result = pd.DataFrame({
        "Produk dipilih": format_product_set(selected),
        "Jika juga membeli": matched["antecedents"].apply(
            lambda a: format_product_set(a - selected) if mode == "partial" else ""
        ),
        "Produk rekomendasi": matched["_rec"].apply(format_product_set),
        "Pola": pattern or matched["rule_type"],
        "Aturan asal": matched.apply(
            lambda r: f"{format_product_set(r['antecedents'])} → {format_product_set(r['consequents'])}", axis=1
        ),
        "Support": matched["support"],
        "Confidence": matched["confidence"],
        "Lift": matched["lift"],
    })
    if mode != "partial":
        result = result.drop(columns="Jika juga membeli")
    return result.reset_index(drop=True), source, is_global


def predict_cluster(recency: float, frequency: float, monetary: float) -> int:
    if kmeans_model is None or scaler is None:
        raise RuntimeError("model.pkl atau scaler.pkl belum tersedia.")
    values = np.array([[recency, frequency, monetary]], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Nilai RFM harus berupa angka valid dan tidak boleh negatif.")
    # Sama dengan preprocessing di notebook: scaler.transform(np.log1p(rfm))
    transformed = scaler.transform(np.log1p(values))
    return int(kmeans_model.predict(transformed)[0])


def section(kicker: str, title: str, desc: str = ""):
    desc_html = f'<p class="section-desc">{desc}</p>' if desc else ""
    html(f'<div class="kicker">{kicker}</div><div class="section-title">{title}</div>{desc_html}')


def page_hero(eyebrow: str, title: str, desc: str, deco: str, image: str, tint: str = "rgba(110,20,25,.92)"):
    html(
        f"""
<div class="page-hero" style="background-image: linear-gradient(100deg, {tint} 0%, {tint} 55%, rgba(110,20,25,.45) 100%), url('{image}'), linear-gradient(120deg,#6E1419,#D2353D);">
<div class="eyebrow">{eyebrow}</div>
<h1>{title}</h1>
<p>{desc}</p>
<div class="deco">{deco}</div>
</div>
"""
    )


def style_fig(fig, height=360):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Poppins, sans-serif", color=INK, size=12),
        hoverlabel=dict(font_family="Poppins, sans-serif", bgcolor="white"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, x=0),
    )
    fig.update_xaxes(gridcolor="#F3ECEA", zeroline=False)
    fig.update_yaxes(gridcolor="#F3ECEA", zeroline=False)
    return fig


def meter(label: str, value_text: str, pct: float, cls: str = "") -> str:
    pct = max(0.0, min(100.0, pct))
    return (
        f'<div class="meter"><div class="meter-top"><span>{label}</span><b>{value_text}</b></div>'
        f'<div class="meter-bar"><i class="{cls}" style="width:{pct:.0f}%"></i></div></div>'
    )


def render_recommendation_cards(result: pd.DataFrame):
    max_lift = max(float(result["Lift"].max()), 1.0)
    cards = []
    for rank, (_, row) in enumerate(result.iterrows(), start=1):
        items = str(row["Produk rekomendasi"]).split(" + ")
        thumb = "".join(get_item_emoji(i) for i in items[:2])
        names = "<br>".join(f"{escape(i.title())}" for i in items)
        cards.append(
            f'<div class="rec"><div class="rec-rank">#{rank} · '
            + ("🤝 Sering dibeli bersama" if row["Pola"] == "Bersama" else f'Pola {row["Pola"]}')
            + '</div>'
            f'<div class="rec-thumb">{thumb}</div>'
            f'<div class="rec-name">{names}</div>'
            + (
                f'<div class="rec-cond">➕ jika juga membeli<br><b>{escape(str(row["Jika juga membeli"]).title())}</b></div>'
                if "Jika juga membeli" in result.columns and row["Jika juga membeli"] else ""
            )
            + (
                meter("Confidence", f'{row["Confidence"]:.1%}', row["Confidence"] * 100)
                if pd.notna(row["Confidence"])
                else '<div class="rec-cond">🔁 Dari aturan <i>'
                     f'{escape(str(row["Aturan asal"]).title())}</i>. Arahnya terbalik, jadi yang dipakai Lift, bukan Confidence.</div>'
            )
            + meter("Lift", f'{row["Lift"]:.2f}×', row["Lift"] / max_lift * 100, "lift")
            + meter("Support", f'{row["Support"]:.2%}', min(row["Support"] * 100 * 20, 100))
            + "</div>"
        )
    html(f'<div class="rec-grid">{"".join(cards)}</div>')


# ============================================================
# 6. TOP NAVBAR
# ============================================================
html(
    f"""
<div class="navbar">
<div class="brand">{LOGO_SVG}
<div><div class="brand-name">Fresh<span>Mart</span> Insight</div>
<div class="brand-sub">Retail Customer Intelligence Dashboard</div></div>
</div>
<div class="nav-badges"><span class="badge">K-Means · RFM</span><span class="badge orange">Association Rules</span></div>
</div>
"""
)

PAGES = ["🏠 Beranda", "👥 Segmentasi Pelanggan", "✨ Rekomendasi Produk", "🔗 Association Rules"]
if "page" not in st.session_state:
    st.session_state.page = PAGES[0]

if hasattr(st, "segmented_control"):
    nav_kwargs = dict(default=st.session_state.page, key="nav", label_visibility="collapsed")
    try:
        chosen = st.segmented_control("Navigasi", PAGES, width="stretch", **nav_kwargs)
    except TypeError:  # versi yang belum punya parameter width
        chosen = st.segmented_control("Navigasi", PAGES, **nav_kwargs)
else:  # Streamlit versi lama
    chosen = st.radio("Navigasi", PAGES, horizontal=True, key="nav", label_visibility="collapsed")
if chosen:
    st.session_state.page = chosen
page = st.session_state.page


# ============================================================
# 7. CHECK REQUIRED DATA
# ============================================================
if rfm.empty or (rules_global.empty and rules_cluster.empty):
    st.error("File data/model belum ditemukan atau belum terbaca.")
    st.markdown(
        "Siapkan file berikut di folder yang sama dengan `app.py` (atau di folder `data/`): "
        "`rfm.csv`, `rules_global.csv`, `rules_cluster.csv`, `model.pkl`, `scaler.pkl`."
    )
    st.stop()

# ringkasan segmen dipakai di beberapa halaman
seg_summary = (
    rfm.groupby(["Cluster", "Segment"])
    .agg(
        Pelanggan=("CustomerID", "nunique"),
        Recency=("Recency", "median"),
        Frequency=("Frequency", "median"),
        Monetary=("Monetary", "median"),
        TotalMonetary=("Monetary", "sum"),
    )
    .reset_index()
    .sort_values("Cluster")
)
SEG_COLOR_MAP = {row.Segment: segment_style(row.Cluster)["color"] for row in seg_summary.itertuples()}


# ============================================================
# 8. PAGE: BERANDA
# ============================================================
if page == PAGES[0]:
    html(
        f"""
<div class="hero home" style="--hero-img: url('{IMG_HERO}');">
<div>
<div class="eyebrow">🛒 Retail Customer Intelligence</div>
<h1>Kenali pelanggan,<br>temukan <em>pola belanja</em>,<br>beri rekomendasi tepat.</h1>
<p>Dashboard ini mengelompokkan pelanggan berdasarkan RFM (Recency, Frequency, Monetary) dengan
K-Means Clustering, lalu memakai Association Rules untuk menyarankan produk yang sering dibeli bersama
— bahan untuk promo bundling dan strategi pemasaran yang lebih efektif.</p>
<div class="hero-chips">
<span class="hero-chip">👥 Segmentasi RFM</span>
<span class="hero-chip">🧺 Market Basket</span>
<span class="hero-chip ghost">✨ Rekomendasi Personal</span>
</div>
</div>
<div>{CART_SVG}</div>
</div>
"""
    )

    total_customers = rfm["CustomerID"].nunique()
    total_transactions = int(rfm["Frequency"].sum())
    total_spending = float(rfm["Monetary"].sum())
    total_rules = len(rules_global) + len(rules_cluster)
    html(
        f"""
<div class="kpi-grid">
<div class="kpi"><div class="kpi-icon" style="background:#FCEBEA;">👥</div><div><div class="kpi-label">Total Pelanggan</div><div class="kpi-value">{total_customers:,}</div><div class="kpi-sub">pelanggan unik</div></div></div>
<div class="kpi"><div class="kpi-icon" style="background:#FFF6E0;">🧾</div><div><div class="kpi-label">Akumulasi Transaksi</div><div class="kpi-value">{total_transactions:,}</div><div class="kpi-sub">jumlah Frequency</div></div></div>
<div class="kpi"><div class="kpi-icon" style="background:#FFF6E0;">💷</div><div><div class="kpi-label">Total Monetary</div><div class="kpi-value">£{total_spending/1e6:,.2f} jt</div><div class="kpi-sub">£{total_spending:,.0f}</div></div></div>
<div class="kpi"><div class="kpi-icon" style="background:#F8E4E5;">🔗</div><div><div class="kpi-label">Association Rules</div><div class="kpi-value">{total_rules:,}</div><div class="kpi-sub">{len(rules_global)} global · {len(rules_cluster)} per segmen</div></div></div>
</div>
"""
    )

    section("Cara Kerja", "Dari data transaksi menjadi rekomendasi", "Tiga langkah sederhana di balik dashboard ini.")
    html(
        """
<div class="steps">
<div class="step"><div class="step-num">01</div><div class="step-icon">🧾</div><h4>Hitung RFM pelanggan</h4><p>Setiap pelanggan diringkas menjadi Recency (kapan terakhir belanja), Frequency (seberapa sering), dan Monetary (berapa banyak belanja).</p></div>
<div class="step"><div class="step-num">02</div><div class="step-icon">🎯</div><h4>Kelompokkan dengan K-Means</h4><p>Nilai RFM dinormalisasi lalu dikelompokkan menjadi segmen pelanggan dengan perilaku belanja yang mirip.</p></div>
<div class="step"><div class="step-num">03</div><div class="step-icon">🧺</div><h4>Rekomendasi dari Association Rules</h4><p>Pola "beli A → juga beli B &amp; C" dicari per segmen. Jika belum ada, sistem memakai pola global sebagai alternatif.</p></div>
</div>
"""
    )

    section("Segmen Pelanggan", "Siapa saja pelanggan kita?", "Median nilai RFM tiap segmen hasil K-Means.")
    seg_cards = []
    for row in seg_summary.itertuples():
        s = segment_style(row.Cluster)
        share = row.Pelanggan / total_customers * 100
        seg_cards.append(
            f"""<div class="seg-card">
<div class="seg-top"><div class="seg-emoji" style="background:{s['soft']};">{s['icon']}</div>
<div><div class="seg-tag" style="color:{s['color']};">Cluster {row.Cluster} · {s['tag']}</div><div class="seg-name">{escape(str(row.Segment))}</div></div></div>
<div class="seg-bar"><i style="width:{share:.0f}%;background:{s['color']};"></i></div>
<div style="padding:0 20px 12px 20px;font-size:.78rem;color:#6B7380;font-weight:600;">{row.Pelanggan:,} pelanggan · {share:.1f}% dari total</div>
<div class="seg-stats"><div><b>{row.Recency:,.0f} hr</b><span>Recency</span></div><div><b>{row.Frequency:,.0f}×</b><span>Frequency</span></div><div><b>£{row.Monetary:,.0f}</b><span>Monetary</span></div></div>
<div class="seg-foot">💡 {segment_strategy(str(row.Segment))}</div>
</div>"""
        )
    html(f'<div class="seg-grid">{"".join(seg_cards)}</div>')

    section("Visualisasi", "Komposisi pelanggan & nilai belanja")
    left, right = st.columns([1.15, 0.85], gap="medium")
    with left:
        with st.container(border=True):
            st.markdown("**Jumlah pelanggan per segmen**")
            fig = px.bar(
                seg_summary.sort_values("Pelanggan"), x="Pelanggan", y="Segment", orientation="h",
                text="Pelanggan", color="Segment", color_discrete_map=SEG_COLOR_MAP,
            )
            fig.update_traces(textposition="outside", marker_line_width=0, width=0.6, cliponaxis=False)
            style_fig(fig, 320).update_layout(showlegend=False, xaxis_title="", yaxis_title="",
                                              xaxis_range=[0, seg_summary["Pelanggan"].max() * 1.15])
            st.plotly_chart(fig, width="stretch")
    with right:
        with st.container(border=True):
            st.markdown("**Kontribusi Monetary per segmen**")
            fig = px.pie(
                seg_summary, names="Segment", values="TotalMonetary", hole=0.62,
                color="Segment", color_discrete_map=SEG_COLOR_MAP,
            )
            fig.update_traces(textinfo="percent", textfont_color="white")
            style_fig(fig, 320).update_layout(legend=dict(orientation="v", y=0.5, x=1.02, yanchor="middle"),
                                              margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, width="stretch")

    section("Manfaat untuk Bisnis", "Insight yang bisa langsung dipakai")
    html(
        f"""
<div class="photo-grid">
<div class="photo" style="background-image: linear-gradient(180deg, rgba(0,0,0,0) 30%, rgba(70,10,15,.85) 100%), url('{IMG_AISLE}'), linear-gradient(135deg,#D2353D,#6E1419);">
<div><b>🎯 Promosi tepat sasaran</b><span>Strategi berbeda untuk tiap segmen pelanggan.</span></div></div>
<div class="photo" style="background-image: linear-gradient(180deg, rgba(0,0,0,0) 30%, rgba(110,60,0,.85) 100%), url('{IMG_PRODUCE}'), linear-gradient(135deg,#F7CF6B,#E09A1F);">
<div><b>🧺 Bundling produk</b><span>Paket dari produk yang sering dibeli bersama.</span></div></div>
<div class="photo" style="background-image: linear-gradient(180deg, rgba(0,0,0,0) 30%, rgba(60,10,15,.85) 100%), url('{IMG_BASKET}'), linear-gradient(135deg,#8E1B22,#5A0F14);">
<div><b>📈 Naikkan nilai keranjang</b><span>Cross-selling lewat rekomendasi personal.</span></div></div>
</div>
"""
    )


# ============================================================
# 9. PAGE: SEGMENTASI PELANGGAN
# ============================================================
elif page == PAGES[1]:
    page_hero(
        "Customer Profiling", "Segmentasi Pelanggan",
        "Lihat karakteristik setiap kelompok pelanggan berdasarkan Recency, Frequency, dan Monetary (RFM) hasil K-Means Clustering.",
        "👥", IMG_AISLE,
    )

    seg_labels = {f"{segment_style(r.Cluster)['icon']} {r.Segment}": r.Segment for r in seg_summary.itertuples()}
    if hasattr(st, "pills"):
        picked = st.pills("Pilih segmen", list(seg_labels.keys()), default=list(seg_labels.keys())[-1], key="seg_pick")
        picked = picked or list(seg_labels.keys())[-1]
    else:
        picked = st.selectbox("Pilih segmen", list(seg_labels.keys()))
    selected_segment = seg_labels[picked]

    segment_df = rfm[rfm["Segment"] == selected_segment].copy()
    cluster_id = int(segment_df["Cluster"].mode().iloc[0])
    s = segment_style(cluster_id)
    count = segment_df["CustomerID"].nunique()
    share = count / max(rfm["CustomerID"].nunique(), 1) * 100

    html(
        f"""
<div class="profile" style="background:{s['soft']};margin:6px 0 16px 0;">
<div class="big">{s['icon']}</div>
<div><div class="seg-tag" style="color:{s['color']};">Cluster {cluster_id} · {s['tag']}</div>
<div style="font-size:1.35rem;font-weight:800;color:#1B2430;">{escape(selected_segment)}</div>
<div style="font-size:.86rem;color:#6B7380;margin-top:4px;">💡 {segment_strategy(selected_segment)}</div></div>
<div class="profile-stats">
<div><b>{count:,}</b><span>Pelanggan</span></div>
<div><b>{share:.1f}%</b><span>Porsi</span></div>
<div><b>{segment_df['Frequency'].mean():.1f}×</b><span>Rata² Freq</span></div>
<div><b>£{segment_df['Monetary'].mean():,.0f}</b><span>Rata² Monetary</span></div>
</div>
</div>
"""
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("**Peta seluruh pelanggan (Frequency vs Monetary, skala log)**")
            plot_df = rfm.copy()
            plot_df["Kelompok"] = np.where(plot_df["Segment"] == selected_segment, selected_segment, "Segmen lain")
            fig = px.scatter(
                plot_df.sort_values("Kelompok", key=lambda c: c == selected_segment),
                x="Frequency", y="Monetary", color="Kelompok", log_x=True, log_y=True, opacity=0.7,
                hover_data=["CustomerID", "Recency"],
                color_discrete_map={selected_segment: s["color"], "Segmen lain": "#E3D9D7"},
            )
            fig.update_traces(marker=dict(size=7, line=dict(width=0)))
            style_fig(fig, 380)
            st.plotly_chart(fig, width="stretch")
    with c2:
        with st.container(border=True):
            metric = st.radio("Bandingkan median", ["Recency", "Frequency", "Monetary"], horizontal=True, key="cmp_metric")
            cmp_df = seg_summary.assign(Label=seg_summary["Segment"].str.replace(" / ", "<br>", regex=False))
            fig = px.bar(
                cmp_df, x="Label", y=metric, hover_name="Segment", color="Segment", color_discrete_map=SEG_COLOR_MAP,
                text_auto=",.0f",
            )
            fig.update_traces(marker_line_width=0, width=0.55,
                              marker_opacity=[1 if seg == selected_segment else 0.35 for seg in seg_summary["Segment"]])
            fig.update_traces(cliponaxis=False)
            style_fig(fig, 335).update_layout(showlegend=False, xaxis_title="", yaxis_title=f"Median {metric}", xaxis_tickangle=0)
            st.plotly_chart(fig, width="stretch")

    c3, c4 = st.columns([0.9, 1.1], gap="medium")
    with c3:
        with st.container(border=True):
            st.markdown("**Statistik RFM segmen**")
            profile = segment_df[["Recency", "Frequency", "Monetary"]].agg(["mean", "median", "min", "max"]).T
            profile.columns = ["Rata-rata", "Median", "Min", "Maks"]
            st.dataframe(profile.style.format("{:,.2f}"), width="stretch")
            st.markdown("**Sebaran Recency (hari sejak belanja terakhir)**")
            fig = px.histogram(segment_df, x="Recency", nbins=30, color_discrete_sequence=[s["color"]])
            style_fig(fig, 200).update_layout(bargap=0.08, xaxis_title="", yaxis_title="")
            st.plotly_chart(fig, width="stretch")
    with c4:
        with st.container(border=True):
            st.markdown("**Top 100 pelanggan dengan Monetary tertinggi**")
            st.dataframe(
                segment_df[["CustomerID", "Recency", "Frequency", "Monetary"]]
                .sort_values("Monetary", ascending=False).head(100),
                width="stretch", hide_index=True, height=470,
                column_config={
                    "CustomerID": st.column_config.NumberColumn("CustomerID", format="%d"),
                    "Monetary": st.column_config.ProgressColumn(
                        "Monetary (£)", format="£%.0f", min_value=0,
                        max_value=float(segment_df["Monetary"].max()),
                    ),
                },
            )


# ============================================================
# 10. PAGE: REKOMENDASI PRODUK
# ============================================================
elif page == PAGES[2]:
    page_hero(
        "Personalized Product Suggestion", "Rekomendasi Produk",
        "Masukkan CustomerID pelanggan terdaftar atau nilai RFM pelanggan baru, pilih satu atau dua produk, "
        "lalu dapatkan saran produk lain yang paling sering dibeli bersama oleh segmen pelanggan tersebut.",
        "✨", IMG_PRODUCE, tint="rgba(150,25,30,.92)",
    )

    products = available_products()
    if not products:
        st.error("Daftar produk belum tersedia dari file Association Rules.")
        st.stop()

    form_col, set_col = st.columns([1.45, 0.75], gap="medium")

    with form_col:
        with st.container(border=True):
            html('<div class="kicker" style="margin-top:0;">Langkah 1</div><div class="section-title" style="font-size:1.15rem;">👤 Data pelanggan</div>')
            mode = st.radio("Jenis pelanggan", ["Pelanggan terdaftar", "Pelanggan baru (input RFM)"], horizontal=True)
            customer_info = None

            if mode == "Pelanggan terdaftar":
                sample_ids = rfm.sort_values("Monetary", ascending=False)["CustomerID"].head(3).tolist()
                customer_id_text = st.text_input(
                    "CustomerID", placeholder=f"Contoh: {sample_ids[0]}",
                    help="CustomerID harus tersedia pada file rfm.csv.",
                )
                if customer_id_text.strip():
                    try:
                        cid = int(float(customer_id_text.strip()))
                        found = rfm[rfm["CustomerID"] == cid]
                        if found.empty:
                            st.warning("CustomerID tidak ditemukan pada data RFM.")
                        else:
                            r = found.iloc[0]
                            customer_info = {
                                "label": f"Customer #{cid}", "Cluster": int(r["Cluster"]), "Segment": r["Segment"],
                                "Recency": r["Recency"], "Frequency": r["Frequency"], "Monetary": r["Monetary"],
                            }
                            st.success(f"Ditemukan · Segmen **{r['Segment']}** (Cluster {int(r['Cluster'])})")
                    except ValueError:
                        st.error("CustomerID harus berupa angka.")
            else:
                if kmeans_model is None or scaler is None:
                    st.error("Model K-Means atau scaler belum tersedia (model.pkl & scaler.pkl).")
                r1, r2, r3 = st.columns(3)
                recency = r1.number_input("Recency (hari)", min_value=0.0, value=float(rfm["Recency"].median()), step=1.0)
                frequency = r2.number_input("Frequency (transaksi)", min_value=0.0, value=float(rfm["Frequency"].median()), step=1.0)
                monetary = r3.number_input("Monetary (£)", min_value=0.0, value=float(rfm["Monetary"].median()), step=10.0)
                st.caption("Segmen pelanggan baru diprediksi otomatis memakai model K-Means.")

        with st.container(border=True):
            html('<div class="kicker" style="margin-top:0;">Langkah 2</div><div class="section-title" style="font-size:1.15rem;">🧺 Isi keranjang belanja</div>')
            selected_products = st.multiselect(
                "Pilih satu atau dua produk", options=products, max_selections=2,
                placeholder="Ketik untuk mencari nama produk...",
            )
            if len(selected_products) == 1:
                st.caption("Pola rekomendasi: **1 produk → 2 produk**")
            elif len(selected_products) == 2:
                st.caption("Pola rekomendasi: **2 produk → 1 produk**")
            else:
                st.caption("Pilih satu atau dua produk untuk memulai.")

    with set_col:
        with st.container(border=True):
            html('<div class="kicker" style="margin-top:0;">Pengaturan</div><div class="section-title" style="font-size:1.15rem;">⚙️ Filter aturan</div>')
            min_confidence = st.slider("Minimum Confidence", 0.10, 1.00, 0.50, 0.05, format="%.2f")
            min_lift = st.number_input("Minimum Lift (harus lebih besar dari)", min_value=0.0, value=1.0, step=0.5)
            top_n = st.select_slider("Jumlah rekomendasi maksimum", options=[3, 5, 10, 15], value=5)
            st.caption("Aturan tiga produk: 1 → 2 atau 2 → 1. Aturan segmen diprioritaskan, aturan global sebagai cadangan.")
        run = st.button("✨  Cari Rekomendasi", type="primary", width="stretch")

    if run:
        st.session_state.pop("rec_result", None)
        if len(selected_products) not in [1, 2]:
            st.warning("Pilih satu atau dua produk terlebih dahulu.")
        elif mode == "Pelanggan terdaftar" and customer_info is None:
            st.warning("Masukkan CustomerID yang valid dan terdaftar.")
        else:
            try:
                if mode != "Pelanggan terdaftar":
                    cl = predict_cluster(recency, frequency, monetary)
                    customer_info = {
                        "label": "Pelanggan baru", "Cluster": cl, "Segment": get_segment_name(cl),
                        "Recency": recency, "Frequency": frequency, "Monetary": monetary,
                    }
                recs, source, is_global = find_recommendations(
                    customer_info["Cluster"], selected_products, min_confidence, min_lift, top_n
                )
                st.session_state.rec_result = {
                    "info": customer_info, "products": list(selected_products),
                    "recs": recs, "source": source, "is_global": is_global,
                }
            except Exception as exc:
                st.error(f"Rekomendasi belum dapat diproses: {exc}")

    res = st.session_state.get("rec_result")
    if res:
        info = res["info"]
        s = segment_style(info["Cluster"])
        section("Hasil Analisis", "Rekomendasi untuk keranjang ini")
        html(
            f"""
<div class="profile" style="background:{s['soft']};margin-bottom:14px;">
<div class="big">{s['icon']}</div>
<div><div class="seg-tag" style="color:{s['color']};">{escape(info['label'])} · Cluster {info['Cluster']}</div>
<div style="font-size:1.25rem;font-weight:800;color:#1B2430;">{escape(str(info['Segment']))}</div></div>
<div class="profile-stats">
<div><b>{float(info['Recency']):,.0f} hr</b><span>Recency</span></div>
<div><b>{float(info['Frequency']):,.0f}×</b><span>Frequency</span></div>
<div><b>£{float(info['Monetary']):,.2f}</b><span>Monetary</span></div>
</div>
</div>
"""
        )
        chips = "".join(f'<span class="chip">{get_item_emoji(p)} {escape(p.title())}</span>' for p in res["products"])
        pill_bg, pill_fg = ("#FFF6E0", "#A86F00") if res["is_global"] else ("#FCEBEA", "#B3202A")
        html(
            f'<div class="basket"><span style="font-weight:800;color:#1B2430;">🛒 Keranjang:</span>{chips}'
            f'<span class="arrow">→</span><span style="color:#6B7380;font-size:.88rem;">rekomendasi produk</span>'
            f'<span class="source-pill" style="margin-left:auto;background:{pill_bg};color:{pill_fg};">📚 {escape(res["source"])}</span></div>'
        )

        recs = res["recs"]
        if not recs.empty and "Jika juga membeli" in recs.columns:
            st.info(
                f"Belum ada pola **1 produk → 2 produk** untuk *{res['products'][0].title()}*. "
                "Sebagai alternatif, ditampilkan pola **2 → 1**: pelanggan yang membeli produk ini "
                "bersama produk pasangannya biasanya juga membeli produk rekomendasi berikut — "
                "cocok dijadikan ide paket bundling 3 produk."
            )
        if recs.empty:
            st.warning(
                "Belum ditemukan aturan yang cocok dengan produk pilihan dan batas metrik. "
                "Coba produk lain atau turunkan batas Confidence/Lift."
            )
        else:
            render_recommendation_cards(recs)
            st.write("")
            with st.expander("📋 Lihat tabel detail & unduh"):
                st.dataframe(
                    recs.style.format({"Support": "{:.2%}", "Confidence": "{:.2%}", "Lift": "{:.2f}"}, na_rep="—"),
                    width="stretch", hide_index=True,
                )
                st.download_button(
                    "⬇️ Unduh hasil rekomendasi (CSV)", recs.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_rekomendasi_produk.csv", mime="text/csv",
                )

    section("Panduan", "Cara membaca hasil rekomendasi")
    html(
        """
<div class="metric-help">
<div class="card"><b>📊 Support</b><p>Seberapa sering kombinasi produk muncul dalam seluruh transaksi.</p></div>
<div class="card"><b>🎯 Confidence</b><p>Peluang produk rekomendasi ikut dibeli ketika produk pilihan dibeli.</p></div>
<div class="card"><b>🚀 Lift</b><p>Kekuatan hubungan pembelian. Lift &gt; 1 berarti produk lebih sering dibeli bersama daripada kebetulan.</p></div>
</div>
"""
    )


# ============================================================
# 11. PAGE: ASSOCIATION RULES
# ============================================================
elif page == PAGES[3]:
    page_hero(
        "Product Purchase Patterns", "Association Rules",
        "Jelajahi pola pembelian tiga produk — dari seluruh transaksi (global) maupun per segmen pelanggan.",
        "🔗", IMG_BASKET, tint="rgba(80,12,18,.93)",
    )

    with st.container(border=True):
        f0, f1, f2, f3, f4 = st.columns([1.1, 0.8, 1, 0.8, 1.2])
        scope = f0.radio("Sumber aturan", ["Global", "Per segmen"], horizontal=True)
        pattern = f1.selectbox("Pola", ["Semua", "1 → 2", "2 → 1"])
        conf_filter = f2.slider("Min. Confidence", 0.0, 1.0, 0.50, 0.05, key="ar_conf")
        lift_filter = f3.number_input("Min. Lift", min_value=0.0, value=1.0, step=0.5, key="ar_lift")
        view_rules = rules_global.copy() if scope == "Global" else rules_cluster.copy()
        segment_filter = "Semua"
        if scope == "Per segmen" and not view_rules.empty:
            segment_filter = f4.selectbox("Segmen", ["Semua"] + sorted(view_rules["Segment"].dropna().astype(str).unique()))
        else:
            f4.text_input("Segmen", value="Seluruh transaksi", disabled=True)

    if view_rules.empty:
        st.warning("Data aturan untuk pilihan ini belum tersedia.")
        st.stop()

    if pattern != "Semua":
        view_rules = view_rules[view_rules["rule_type"] == pattern]
    view_rules = view_rules[(view_rules["confidence"] >= conf_filter) & (view_rules["lift"] > lift_filter)].copy()
    if scope == "Per segmen" and segment_filter != "Semua":
        view_rules = view_rules[view_rules["Segment"].astype(str) == segment_filter]

    n = len(view_rules)
    avg_conf = f"{view_rules['confidence'].mean():.1%}" if n else "—"
    avg_lift = f"{view_rules['lift'].mean():.2f}" if n else "—"
    max_lift = f"{view_rules['lift'].max():.2f}" if n else "—"
    html(
        f"""
<div class="kpi-grid" style="margin-top:14px;">
<div class="kpi"><div class="kpi-icon" style="background:#FCEBEA;">📜</div><div><div class="kpi-label">Aturan ditampilkan</div><div class="kpi-value">{n:,}</div></div></div>
<div class="kpi"><div class="kpi-icon" style="background:#FFF6E0;">🎯</div><div><div class="kpi-label">Rata-rata Confidence</div><div class="kpi-value">{avg_conf}</div></div></div>
<div class="kpi"><div class="kpi-icon" style="background:#FFF6E0;">🚀</div><div><div class="kpi-label">Rata-rata Lift</div><div class="kpi-value">{avg_lift}</div></div></div>
<div class="kpi"><div class="kpi-icon" style="background:#F8E4E5;">🏆</div><div><div class="kpi-label">Lift tertinggi</div><div class="kpi-value">{max_lift}</div></div></div>
</div>
"""
    )

    if view_rules.empty:
        st.info("Tidak ada aturan yang sesuai dengan filter yang dipilih.")
    else:
        view_rules["Produk dibeli"] = view_rules["antecedents"].apply(format_product_set)
        view_rules["Produk terkait"] = view_rules["consequents"].apply(format_product_set)
        view_rules["Aturan"] = view_rules["Produk dibeli"] + "  →  " + view_rules["Produk terkait"]

        g1, g2 = st.columns([1.1, 0.9], gap="medium")
        with g1:
            with st.container(border=True):
                st.markdown("**Peta aturan: Support vs Confidence** (ukuran = Lift)")
                fig = px.scatter(
                    view_rules, x="support", y="confidence", size="lift", color="lift",
                    color_continuous_scale=["#F6C6C8", "#D2353D", "#6E1419"], size_max=26,
                    hover_name="Aturan", hover_data={"support": ":.2%", "confidence": ":.1%", "lift": ":.2f"},
                )
                fig.update_traces(marker=dict(line=dict(width=1, color="white"), opacity=0.85))
                style_fig(fig, 380).update_layout(xaxis_tickformat=".1%", yaxis_tickformat=".0%",
                                                  xaxis_title="Support", yaxis_title="Confidence",
                                                  coloraxis_colorbar=dict(title="Lift", thickness=12))
                st.plotly_chart(fig, width="stretch")
        with g2:
            with st.container(border=True):
                st.markdown("**Produk yang paling sering muncul dalam aturan**")
                counts: dict[str, int] = {}
                for a, c in zip(view_rules["antecedents"], view_rules["consequents"]):
                    for item in a | c:
                        counts[item] = counts.get(item, 0) + 1
                top = pd.DataFrame(sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:10], columns=["Produk", "Jumlah"])
                top["Produk"] = top["Produk"].str.title()
                fig = px.bar(top.iloc[::-1], x="Jumlah", y="Produk", orientation="h", text="Jumlah",
                             color_discrete_sequence=[ORANGE])
                fig.update_traces(marker_line_width=0, textposition="outside", cliponaxis=False)
                style_fig(fig, 380).update_layout(xaxis_title="", yaxis_title="", xaxis_range=[0, top["Jumlah"].max() * 1.15])
                st.plotly_chart(fig, width="stretch")

        cols = (["Segment"] if scope == "Per segmen" else []) + [
            "rule_type", "Produk dibeli", "Produk terkait", "support", "confidence", "lift"
        ]
        display_rules = view_rules[cols].rename(columns={
            "Segment": "Segmen", "rule_type": "Pola", "support": "Support", "confidence": "Confidence", "lift": "Lift",
        }).sort_values(["Lift", "Confidence"], ascending=False)

        with st.container(border=True):
            st.markdown("**Tabel aturan asosiasi**")
            st.dataframe(
                display_rules, width="stretch", hide_index=True, height=420,
                column_config={
                    "Produk dibeli": st.column_config.TextColumn(width="medium"),
                    "Produk terkait": st.column_config.TextColumn(width="medium"),
                    "Support": st.column_config.NumberColumn(format="%.4f"),
                    "Confidence": st.column_config.ProgressColumn(format="%.2f", min_value=0.0, max_value=1.0),
                    "Lift": st.column_config.NumberColumn(format="%.2f"),
                },
            )
            st.download_button(
                "⬇️ Unduh tabel aturan (CSV)", display_rules.to_csv(index=False).encode("utf-8"),
                file_name="association_rules_filtered.csv", mime="text/csv",
            )

    section("Panduan", "Membaca metrik aturan asosiasi")
    html(
        """
<div class="metric-help">
<div class="card"><b>📊 Support</b><p>Persentase transaksi yang memuat kombinasi produk pada aturan.</p></div>
<div class="card"><b>🎯 Confidence</b><p>Peluang produk di sisi kanan ikut dibeli ketika produk di sisi kiri dibeli.</p></div>
<div class="card"><b>🚀 Lift</b><p>Seberapa kuat hubungan pembelian dibanding kondisi tanpa hubungan (Lift &gt; 1 = saling terkait).</p></div>
</div>
"""
    )


# ============================================================
# 12. FOOTER
# ============================================================
html(
    """
<div class="footer">
<div><b>🛒 FreshMart Insight</b><br>Customer Segmentation &amp; Product Recommendation Dashboard</div>
<div>K-Means Clustering · RFM Analysis · Association Rules (Apriori)</div>
</div>
"""
)
