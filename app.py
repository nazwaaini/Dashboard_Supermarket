"""
FreshMart Insight — Retail Customer Intelligence Dashboard
K-Means Clustering (RFM) + Association Rules (Apriori)
"""
import ast
import json
from html import escape
from pathlib import Path
from typing import Any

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


/* --- bundle cards --- */
.bundle-grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(330px, 1fr)); gap:18px; margin-top:6px; }
.bundle { background:#FFFFFF; border:1px solid var(--line); border-radius:22px; padding:18px 18px 16px 18px; box-shadow:0 8px 24px rgba(60,20,20,.06); display:flex; flex-direction:column; gap:12px; transition:transform .15s ease, box-shadow .15s ease; }
.bundle:hover { transform:translateY(-3px); box-shadow:0 16px 34px rgba(60,20,20,.11); }
.bhead { display:flex; justify-content:space-between; align-items:center; gap:8px; }
.brank { white-space:nowrap; flex-shrink:0; background:linear-gradient(135deg,#D2353D,#8E1B22); color:#FFFFFF; font-weight:800; font-size:.72rem; letter-spacing:1px; padding:6px 11px; border-radius:999px; }
.bbadge { font-size:.7rem; font-weight:700; padding:5px 10px; border-radius:999px; text-align:right; }
.bbadge.unique { background:#FFF6E0; color:#A86F00; }
.bbadge.shared { background:#F3ECEA; color:#6B7380; }
.bitems { display:flex; flex-direction:column; gap:7px; }
.bitem { display:flex; align-items:center; gap:10px; background:#FBF7F4; border-radius:12px; padding:8px 10px; }
.bemoji { width:34px; height:34px; border-radius:10px; background:#FFFFFF; display:flex; align-items:center; justify-content:center; font-size:1.1rem; flex-shrink:0; }
.bname { font-weight:700; font-size:.86rem; color:var(--ink); line-height:1.3; flex:1; }
.bprice { font-size:.8rem; color:var(--muted); font-weight:700; }
.btotal { display:flex; justify-content:space-between; align-items:center; border-top:1px dashed #EBC2C4; padding-top:10px; font-size:.82rem; color:var(--muted); font-weight:600; }
.btotal b { font-size:1.15rem; color:#8E1B22; }
.bstats { display:grid; grid-template-columns:repeat(3,1fr); background:#FCEBEA; border-radius:14px; }
.bstats div { text-align:center; padding:10px 4px; }
.bstats b { display:block; font-size:1.15rem; color:#8E1B22; font-weight:800; }
.bstats span { font-size:.66rem; color:var(--muted); font-weight:600; line-height:1.25; display:block; }
.binsight { font-size:.82rem; color:var(--ink); line-height:1.5; }
.bidea { font-size:.8rem; color:#6E4A00; background:#FFF6E0; border-radius:12px; padding:9px 11px; line-height:1.5; }
.strategy { border-radius:22px; padding:22px 24px; display:grid; grid-template-columns: 1.3fr 1fr; gap:22px; align-items:center; border:1px solid var(--line); margin:6px 0 8px 0; }
.strategy h3 { margin:4px 0 6px 0; font-size:1.35rem; }
.strategy .goal { font-size:.9rem; color:var(--ink); margin:8px 0 4px 0; }
.strategy .mech { font-size:.86rem; color:var(--muted); }
.mini-kpis { display:grid; grid-template-columns:repeat(3,1fr); gap:10px; }
.mini-kpis div { background:#FFFFFF; border-radius:16px; padding:14px 10px; text-align:center; }
.mini-kpis b { display:block; font-size:1.45rem; color:#8E1B22; font-weight:800; }
.mini-kpis span { font-size:.72rem; color:var(--muted); font-weight:600; }
.partner-grid { display:grid; grid-template-columns:repeat(2,1fr); gap:16px; }
.partner { background:#FFFFFF; border:1px solid var(--line); border-radius:20px; padding:18px; box-shadow:0 6px 20px rgba(60,20,20,.04); }
.partner h4 { margin:0 0 2px 0; font-size:1rem; }
.prow { display:flex; align-items:center; gap:10px; padding:10px 0; border-top:1px solid var(--line); }
.prow:first-of-type { border-top:0; }
.prow .pn { flex:1; font-size:.84rem; font-weight:700; color:var(--ink); line-height:1.35; }
.prow .pm { font-size:.74rem; color:var(--muted); text-align:right; line-height:1.4; white-space:nowrap; }
.prow .pm b { color:#8E1B22; }
.empty-note { color:var(--muted); font-size:.84rem; padding:10px 0; }
@media (max-width: 900px) { .strategy, .partner-grid { grid-template-columns:1fr; } }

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


def load_optional_csv(filename: str) -> pd.DataFrame:
    path = locate_file(filename)
    if path is None:
        return pd.DataFrame()
    try:
        return read_csv_file(str(path))
    except Exception as exc:
        st.error(f"Gagal membaca {filename}: {exc}")
        return pd.DataFrame()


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

prices_raw = load_optional_csv("product_prices.csv")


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
        (["HERB", "PLANT", "POT"], "🌿"),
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



# ---------- harga produk (opsional) ----------
def normalize_prices(raw: pd.DataFrame) -> dict:
    if raw.empty or not {"Produk", "Harga"} <= set(raw.columns):
        return {}
    return {str(k).strip(): float(v) for k, v in zip(raw["Produk"], raw["Harga"]) if pd.notna(v)}


PRICE_MAP = normalize_prices(prices_raw)


def fmt_price(value) -> str:
    return f"£{value:,.2f}" if value is not None and pd.notna(value) else "—"


def short_segment(name: str) -> str:
    return str(name).split(" / ")[0]


def infer_total_transactions(supports, fallback: int) -> int:
    """Tebak jumlah transaksi dari nilai support (support = jumlah struk / total struk)."""
    s = np.asarray([v for v in supports if pd.notna(v) and v > 0], dtype=float)[:300]
    if len(s) == 0:
        return fallback
    s_min = s.min()
    for count in range(1, 5000):
        n = round(count / s_min)
        if n <= 0:
            continue
        err = np.abs(s * n - np.round(s * n)).max()
        if err < 1e-4:
            return int(n)
    return fallback


def build_bundles(rules_df: pd.DataFrame, n_tx: int) -> pd.DataFrame:
    """Satu paket bundling = satu kombinasi 3 produk. Beberapa aturan dengan 3 produk
    yang sama digabung; aturan dengan confidence tertinggi dipakai sebagai 'cerita' paketnya."""
    if rules_df is None or rules_df.empty:
        return pd.DataFrame()
    df = rules_df.copy()
    df["_key"] = [tuple(sorted(a | c)) for a, c in zip(df["antecedents"], df["consequents"])]
    df = df[df["_key"].apply(len) == 3]
    rows = []
    for key, g in df.groupby("_key"):
        best = g.loc[g["confidence"].idxmax()]
        prices = [PRICE_MAP.get(i) for i in key]
        rows.append({
            "key": key,
            "items": list(key),
            "pemicu": sorted(best["antecedents"]),
            "target": sorted(best["consequents"]),
            "support": float(g["support"].max()),
            "confidence": float(best["confidence"]),
            "lift": float(g["lift"].max()),
            "n_rules": len(g),
            "harga": sum(prices) if all(v is not None for v in prices) else np.nan,
        })
    b = pd.DataFrame(rows)
    b["struk"] = (b["support"] * n_tx).round().astype(int)
    return b


def promo_idea(scope, pemicu: list[str], target: list[str], items: list[str]) -> str:
    p = " + ".join(escape(i.title()) for i in pemicu)
    t = " + ".join(escape(i.title()) for i in target)
    if scope == 0:
        return f"Voucher comeback: potongan harga untuk <b>{t}</b> bila membeli <b>{p}</b>, untuk menarik pelanggan kembali berbelanja."
    if scope == 1:
        return f"Upselling: tawarkan <b>{t}</b> dengan harga spesial saat pelanggan membeli <b>{p}</b> agar nilai keranjang naik."
    if scope == 2:
        return "Paket eksklusif member: jual ketiga produk sebagai satu paket premium dengan bonus poin loyalitas."
    return f"Pajang <b>{p}</b> berdampingan dengan <b>{t}</b> dan tawarkan sebagai paket hemat di toko."


SEGMENT_PROMO = {
    0: ("Menarik kembali pelanggan yang lama tidak belanja",
        "Voucher comeback & paket hemat dengan potongan harga untuk produk pelengkap."),
    1: ("Menaikkan nilai belanja per transaksi",
        "Cross-selling & upselling: produk pelengkap dengan harga spesial saat checkout."),
    2: ("Mempertahankan pelanggan bernilai tinggi",
        "Paket eksklusif member, akses lebih dulu ke koleksi baru, dan bonus poin loyalitas."),
}


def bundle_card(rank: int, row, scope, other_segments: list[str]) -> str:
    items_html = "".join(
        f'<div class="bitem"><span class="bemoji">{get_item_emoji(i)}</span>'
        f'<span class="bname">{escape(i.title())}</span>'
        f'<span class="bprice">{fmt_price(PRICE_MAP.get(i))}</span></div>'
        for i in row["items"]
    )
    if other_segments:
        label = "Populer di" if scope == "global" else "Juga di"
        badge = f'<span class="bbadge shared">🔁 {label}: {escape(", ".join(other_segments))}</span>'
    elif scope != "global":
        badge = '<span class="bbadge unique">✨ Khas segmen ini</span>'
    else:
        badge = ""
    total = (
        f'<div class="btotal"><span>Harga normal paket</span><b>{fmt_price(row["harga"])}</b></div>'
        if pd.notna(row["harga"]) else ""
    )
    p = " + ".join(escape(i.title()) for i in row["pemicu"])
    t = " + ".join(escape(i.title()) for i in row["target"])
    return (
        f'<div class="bundle"><div class="bhead"><span class="brank">PAKET #{rank}</span>{badge}</div>'
        f'<div class="bitems">{items_html}</div>{total}'
        f'<div class="bstats">'
        f'<div><b>{row["struk"]:,}</b><span>struk berisi<br>paket ini</span></div>'
        f'<div><b>{row["confidence"]:.0%}</b><span>peluang ikut<br>dibeli</span></div>'
        f'<div><b>{row["lift"]:.1f}×</b><span>lebih kuat dari<br>kebetulan</span></div>'
        f'</div>'
        f'<div class="binsight">🎯 <b>{row["confidence"]:.0%}</b> pembeli <i>{p}</i> juga membeli <i>{t}</i>.</div>'
        f'<div class="bidea">💡 <b>Ide promo:</b> {promo_idea(scope, row["pemicu"], row["target"], row["items"])}</div>'
        f'</div>'
    )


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

PAGES = ["🏠 Beranda", "👥 Segmen Pelanggan", "🎁 Promo Bundling", "🔍 Cari Pasangan Produk", "🔗 Association Rules"]
if st.session_state.get("page") not in PAGES:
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
    st.error("File data belum ditemukan atau belum terbaca.")
    st.markdown(
        "Siapkan file berikut di folder yang sama dengan `app.py` (atau di folder `data/`): "
        "`rfm.csv`, `rules_global.csv`, `rules_cluster.csv`, dan (opsional) `product_prices.csv`."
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

# ---------- paket bundling per segmen & global ----------
TX_PER_SEGMENT = rfm.groupby("Cluster")["Frequency"].sum().astype(int).to_dict()
N_TX_GLOBAL = infer_total_transactions(rules_global["support"] if not rules_global.empty else [], int(rfm["Frequency"].sum()))
BUNDLES = {}
for cid in seg_summary["Cluster"]:
    BUNDLES[int(cid)] = build_bundles(rule_table_for_cluster(int(cid)), TX_PER_SEGMENT.get(int(cid), 0))
BUNDLES["global"] = build_bundles(rules_global, N_TX_GLOBAL)
SCOPE_NAME = {int(r.Cluster): str(r.Segment) for r in seg_summary.itertuples()}
SCOPE_NAME["global"] = "Semua Pelanggan (Global)"


def segments_with_bundle(key, exclude):
    return [
        short_segment(SCOPE_NAME[c]) for c in SCOPE_NAME
        if c != "global" and c != exclude and not BUNDLES[c].empty and key in set(BUNDLES[c]["key"])
    ]


# ============================================================
# 8. PAGE: BERANDA
# ============================================================
if page == PAGES[0]:
    html(
        f"""
<div class="hero home" style="--hero-img: url('{IMG_HERO}');">
<div>
<div class="eyebrow">🛒 Dashboard Manajemen · Strategi Promo</div>
<h1>Kenali pelanggan,<br>temukan <em>pola belanja</em>,<br>susun promo bundling tepat.</h1>
<p>Dashboard ini membantu manajemen memahami karakteristik pelanggan melalui segmentasi RFM
(K-Means Clustering) dan menemukan produk yang sering dibeli bersama (Association Rules).
Hasilnya disajikan sebagai paket bundling siap pakai untuk setiap segmen pelanggan.</p>
<div class="hero-chips">
<span class="hero-chip">👥 Segmentasi K-Means</span>
<span class="hero-chip">🧺 Association Rules</span>
<span class="hero-chip ghost">🎁 Promo Bundling per Segmen</span>
</div>
</div>
<div>{CART_SVG}</div>
</div>
"""
    )

    total_customers = rfm["CustomerID"].nunique()
    total_transactions = int(rfm["Frequency"].sum())
    total_spending = float(rfm["Monetary"].sum())
    total_bundles = sum(len(BUNDLES[c]) for c in BUNDLES if c != "global")
    html(
        f"""
<div class="kpi-grid">
<div class="kpi"><div class="kpi-icon" style="background:#FCEBEA;">👥</div><div><div class="kpi-label">Total Pelanggan</div><div class="kpi-value">{total_customers:,}</div><div class="kpi-sub">pelanggan unik</div></div></div>
<div class="kpi"><div class="kpi-icon" style="background:#FFF6E0;">🧾</div><div><div class="kpi-label">Akumulasi Transaksi</div><div class="kpi-value">{total_transactions:,}</div><div class="kpi-sub">jumlah Frequency</div></div></div>
<div class="kpi"><div class="kpi-icon" style="background:#FFF6E0;">💷</div><div><div class="kpi-label">Total Monetary</div><div class="kpi-value">£{total_spending/1e6:,.2f} jt</div><div class="kpi-sub">£{total_spending:,.0f}</div></div></div>
<div class="kpi"><div class="kpi-icon" style="background:#F8E4E5;">🎁</div><div><div class="kpi-label">Kandidat Paket Bundling</div><div class="kpi-value">{total_bundles:,}</div><div class="kpi-sub">dari {len(rules_cluster):,} aturan per segmen</div></div></div>
</div>
"""
    )

    section("Cara Kerja", "Dari data transaksi menjadi promo bundling", "Tiga langkah di balik dashboard ini.")
    html(
        """
<div class="steps">
<div class="step"><div class="step-num">01</div><div class="step-icon">👥</div><h4>Kelompokkan pelanggan</h4><p>Pelanggan dikelompokkan dengan K-Means berdasarkan RFM: kapan terakhir belanja, seberapa sering, dan berapa banyak belanjanya.</p></div>
<div class="step"><div class="step-num">02</div><div class="step-icon">🧺</div><h4>Temukan pola belanja</h4><p>Association Rules mencari kombinasi 3 produk yang sering ada di struk yang sama, terpisah untuk setiap segmen.</p></div>
<div class="step"><div class="step-num">03</div><div class="step-icon">🎁</div><h4>Susun promo bundling</h4><p>Kombinasi terkuat disajikan sebagai paket bundling per segmen, lengkap dengan harga normal dan ide mekanisme promonya.</p></div>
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
<div class="seg-foot">💡 {segment_strategy(str(row.Segment))}<br><b style="color:{s['color']};">🎁 {len(BUNDLES.get(int(row.Cluster), [])):,} kandidat paket bundling</b></div>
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
<div><b>📈 Naikkan nilai keranjang</b><span>Cross-selling lewat paket bundling per segmen.</span></div></div>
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
# 10. PAGE: PROMO BUNDLING PER SEGMEN
# ============================================================
elif page == PAGES[2]:
    page_hero(
        "Rekomendasi untuk Manajemen", "Promo Bundling per Segmen",
        "Paket tiga produk yang paling sering dibeli bersama oleh setiap segmen pelanggan, "
        "lengkap dengan harga normal, kekuatan polanya, dan ide mekanisme promo yang sesuai karakter segmen.",
        "🎁", IMG_PRODUCE, tint="rgba(150,25,30,.92)",
    )

    scope_labels = {f"{segment_style(c)['icon']} {SCOPE_NAME[c]}": c for c in SCOPE_NAME if c != "global"}
    scope_labels["🌐 Semua Pelanggan (Global)"] = "global"
    label_list = list(scope_labels.keys())
    if hasattr(st, "pills"):
        picked = st.pills("Pilih segmen target promo", label_list, default=label_list[0], key="bundle_scope")
        picked = picked or label_list[0]
    else:
        picked = st.selectbox("Pilih segmen target promo", label_list)
    scope = scope_labels[picked]
    bundles = BUNDLES.get(scope, pd.DataFrame())

    # --- kartu strategi segmen ---
    if scope == "global":
        s_style = {"color": "#8E1B22", "soft": "#F6ECEA", "icon": "🌐", "tag": "Seluruh Toko"}
        goal, mech = ("Paket umum untuk seluruh pelanggan",
                      "Pajang produk berdampingan, paket hemat di rak promo, atau bundling di kasir.")
        n_cust = int(rfm["CustomerID"].nunique())
        n_tx = N_TX_GLOBAL
    else:
        s_style = segment_style(scope)
        goal, mech = SEGMENT_PROMO.get(scope, ("Strategi segmen", segment_strategy(SCOPE_NAME[scope])))
        n_cust = int((rfm["Cluster"] == scope).sum())
        n_tx = TX_PER_SEGMENT.get(scope, 0)

    unique_count = 0
    products_covered = 0
    if not bundles.empty:
        products_covered = len({i for items in bundles["items"] for i in items})
        if scope != "global":
            unique_count = sum(1 for k in bundles["key"] if not segments_with_bundle(k, scope))

    html(
        f"""
<div class="strategy" style="background:{s_style['soft']};">
<div>
<div class="seg-tag" style="color:{s_style['color']};">{s_style['icon']} {s_style['tag']} · {n_cust:,} pelanggan · {n_tx:,} transaksi</div>
<h3>{escape(SCOPE_NAME[scope])}</h3>
<div class="goal">🎯 <b>Tujuan promo:</b> {goal}</div>
<div class="mech">🛠️ <b>Mekanisme yang disarankan:</b> {mech}</div>
</div>
<div class="mini-kpis">
<div><b>{len(bundles):,}</b><span>kandidat paket</span></div>
<div><b>{products_covered:,}</b><span>produk terlibat</span></div>
<div><b>{unique_count:,}</b><span>{'paket khas segmen' if scope != 'global' else '—'}</span></div>
</div>
</div>
"""
    )

    if bundles.empty:
        st.warning("Belum ada paket bundling untuk segmen ini. Periksa file rules_cluster.csv / rules_global.csv.")
    else:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([1.2, 1.4, 0.8, 1])
            sort_by = c1.selectbox(
                "Urutkan paket berdasarkan",
                ["Paling sering dibeli bersama", "Peluang ikut dibeli tertinggi", "Hubungan paling kuat (lift)", "Harga paket tertinggi"],
            )
            prod_count = {}
            for items in bundles["items"]:
                for i in items:
                    prod_count[i] = prod_count.get(i, 0) + 1
            ALL_PRODUCTS = "Semua produk"
            prod_options = [ALL_PRODUCTS] + sorted(prod_count, key=lambda i: (-prod_count[i], i))
            chosen_product = c2.selectbox(
                "Pilih produk dalam paket",
                prod_options,
                key=f"bundle_product_{scope}",
                format_func=lambda i: i if i == ALL_PRODUCTS else f"{get_item_emoji(i)} {i.title()}  ·  {prod_count[i]} paket",
                help="Ketik untuk mencari nama produk. Pilih 'Semua produk' untuk menampilkan seluruh paket.",
            )
            top_k = c3.selectbox("Tampilkan", [6, 9, 12, 24], index=1)
            only_unique = c4.toggle("Hanya paket khas segmen", value=False, disabled=(scope == "global"))

        view = bundles.copy()
        if chosen_product != ALL_PRODUCTS:
            view = view[np.array([chosen_product in items for items in view["items"]], dtype=bool)]
        if only_unique and scope != "global":
            view = view[np.array([not segments_with_bundle(k, scope) for k in view["key"]], dtype=bool)]
        sort_cols = {
            "Paling sering dibeli bersama": ["support", "confidence"],
            "Peluang ikut dibeli tertinggi": ["confidence", "support"],
            "Hubungan paling kuat (lift)": ["lift", "support"],
            "Harga paket tertinggi": ["harga", "support"],
        }[sort_by]
        view = view.sort_values(sort_cols, ascending=False, na_position="last").reset_index(drop=True)

        section("Rekomendasi Paket", f"Top {min(top_k, len(view))} paket bundling",
                f"Dari {len(view):,} paket yang cocok. Setiap paket berisi 3 produk yang terbukti sering ada di struk yang sama.")
        if view.empty:
            st.info("Tidak ada paket yang cocok dengan filter. Coba kata kunci lain.")
        else:
            cards = [
                bundle_card(i + 1, row, scope, segments_with_bundle(row["key"], scope))
                for i, row in view.head(top_k).iterrows()
            ]
            html(f'<div class="bundle-grid">{"".join(cards)}</div>')

            st.write("")
            export = pd.DataFrame({
                "Segmen": SCOPE_NAME[scope],
                "Produk 1": view["items"].str[0], "Produk 2": view["items"].str[1], "Produk 3": view["items"].str[2],
                "Produk pemicu": view["pemicu"].apply(" + ".join),
                "Produk yang ditawarkan": view["target"].apply(" + ".join),
                "Jumlah struk": view["struk"],
                "Support": view["support"].round(4),
                "Peluang ikut dibeli (confidence)": view["confidence"].round(3),
                "Lift": view["lift"].round(2),
                "Harga normal paket (£)": view["harga"].round(2),
            })
            with st.expander(f"📋 Lihat semua {len(view):,} paket dalam tabel & unduh"):
                st.dataframe(export, width="stretch", hide_index=True, height=380)
                st.download_button(
                    "⬇️ Unduh daftar paket (CSV)", export.to_csv(index=False).encode("utf-8"),
                    file_name=f"paket_bundling_{short_segment(SCOPE_NAME[scope]).replace(' ', '_').lower()}.csv",
                    mime="text/csv",
                )

    section("Panduan", "Cara membaca kartu paket")
    html(
        """
<div class="metric-help">
<div class="card"><b>🧾 Struk berisi paket ini</b><p>Berapa transaksi di segmen ini yang memuat ketiga produk sekaligus. Makin banyak, makin terbukti paketnya laku (Support).</p></div>
<div class="card"><b>🎯 Peluang ikut dibeli</b><p>Dari pembeli produk pemicu, berapa persen yang juga membeli produk lainnya. Makin tinggi, makin kecil risiko promonya tidak laku (Confidence).</p></div>
<div class="card"><b>🚀 Lebih kuat dari kebetulan</b><p>Seberapa kali lipat produk ini dibeli bersama dibanding jika tidak saling berhubungan. Di atas 1 berarti benar-benar berpasangan (Lift).</p></div>
</div>
"""
    )


# ============================================================
# 10b. PAGE: CARI PASANGAN PRODUK
# ============================================================
elif page == PAGES[3]:
    page_hero(
        "Simulasi Promo", "Cari Pasangan Produk",
        "Mau mempromosikan produk tertentu? Pilih produknya, lalu lihat produk apa yang paling cocok "
        "dipaketkan bersamanya untuk setiap segmen pelanggan.",
        "🔍", IMG_AISLE,
    )

    freq = {}
    for c, b in BUNDLES.items():
        if b.empty:
            continue
        for items in b["items"]:
            for i in items:
                freq[i] = freq.get(i, 0) + 1
    product_options = sorted(freq, key=lambda i: (-freq[i], i))
    if not product_options:
        st.warning("Belum ada data paket bundling.")
        st.stop()

    with st.container(border=True):
        product = st.selectbox(
            "Pilih produk yang ingin dipromosikan",
            product_options,
            format_func=lambda i: f"{get_item_emoji(i)} {i.title()}  ·  ada di {freq[i]} paket",
        )

    price = PRICE_MAP.get(product)
    scopes_order = [c for c in SCOPE_NAME if c != "global"] + ["global"]
    found_in = [short_segment(SCOPE_NAME[c]) for c in scopes_order if c != "global"
                and not BUNDLES[c].empty and BUNDLES[c]["items"].apply(lambda items: product in items).any()]
    html(
        f'<div class="basket"><span style="font-weight:800;color:#1B2430;">{get_item_emoji(product)} {escape(product.title())}</span>'
        f'<span class="chip">Harga {fmt_price(price)}</span>'
        f'<span style="color:#6B7380;font-size:.88rem;">Populer sebagai paket di segmen: '
        f'<b>{escape(", ".join(found_in)) if found_in else "belum ada (hanya pola global)"}</b></span></div>'
    )

    section("Pasangan Terbaik", "Produk yang cocok dipaketkan bersama",
            "Diurutkan dari paket yang paling sering dibeli bersama di tiap segmen.")
    blocks = []
    for c in scopes_order:
        b = BUNDLES.get(c, pd.DataFrame())
        style = segment_style(c) if c != "global" else {"color": "#8E1B22", "soft": "#F6ECEA", "icon": "🌐", "tag": "Seluruh Toko"}
        head = (f'<div class="seg-tag" style="color:{style["color"]};">{style["icon"]} {style["tag"]}</div>'
                f'<h4>{escape(SCOPE_NAME[c])}</h4>')
        if b.empty:
            blocks.append(f'<div class="partner">{head}<div class="empty-note">Belum ada data.</div></div>')
            continue
        sub = b[np.array([product in items for items in b["items"]], dtype=bool)].sort_values(["support", "confidence"], ascending=False).head(4)
        if sub.empty:
            blocks.append(f'<div class="partner">{head}<div class="empty-note">Produk ini belum membentuk paket yang kuat di segmen ini.</div></div>')
            continue
        rows_html = ""
        for _, r in sub.iterrows():
            partners = [i for i in r["items"] if i != product]
            names = " + ".join(f"{get_item_emoji(i)} {escape(i.title())}" for i in partners)
            total = fmt_price(r["harga"]) if pd.notna(r["harga"]) else "—"
            rows_html += (
                f'<div class="prow"><div class="pn">{names}</div>'
                f'<div class="pm"><b>{r["struk"]:,}</b> struk · lift <b>{r["lift"]:.1f}×</b><br>paket {total}</div></div>'
            )
        blocks.append(f'<div class="partner">{head}{rows_html}</div>')
    html(f'<div class="partner-grid">{"".join(blocks)}</div>')

    st.caption(
        "Tip: produk yang muncul sebagai pasangan di semua segmen cocok untuk promo umum di toko, "
        "sedangkan pasangan yang hanya muncul di satu segmen cocok untuk promo yang ditargetkan (misalnya lewat member/aplikasi)."
    )


# ============================================================
# 11. PAGE: ASSOCIATION RULES
# ============================================================
elif page == PAGES[4]:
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
