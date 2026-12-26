"""CareVision AI
Bilingual (Arabic + English) clinical brain imaging and medical consultation platform.

Views: welcome  ->  consult (medical chat)  |  neuro (brain scan studio + neurology assistant)  |  booking (doctor appointment & triage)
Run:   streamlit run app.py        (requires Streamlit 1.68+)
"""
from __future__ import annotations

import base64
import hashlib
import html as htmllib
import io
import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

try:
    import httpx
except Exception:  # pragma: no cover
    httpx = None

# Sync Streamlit Cloud secrets (if configured) into environment before loading models/RAG
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float, bool)) and _k not in os.environ:
            os.environ[_k] = str(_v)
except Exception:
    pass

API_BASE_URL = os.getenv("CAREVISION_API_URL", "").strip().rstrip("/")

# --------------------------------------------------------------------------- #
# Backend imports (kept exactly as the existing APIs; guarded so the UI still
# loads for design review if a backend package is unavailable)
# --------------------------------------------------------------------------- #
try:
    from rag.pipeline import NeuroVisionRAG
    from rag.config import RAGConfig
    from rag.dialogue_manager import FRAME_SCHEMAS, MedicalGUSAgent
    from rag.guardrails import is_greeting
    from rag.llm import GeminiLLM, GroqLLM, ExtractiveFallbackLLM, create_llm  # noqa: F401
    from rag.voice import transcribe_audio
except Exception:  # pragma: no cover
    NeuroVisionRAG = RAGConfig = GroqLLM = ExtractiveFallbackLLM = MedicalGUSAgent = None
    FRAME_SCHEMAS = {}
    is_greeting = lambda _t: False
    transcribe_audio = None

try:
    from vision.inference import (  # noqa: F401
        NeuroVisionAnalyzer,
        DEFAULT_HEMORRHAGE_THRESHOLDS,
        build_gradcam_visuals,
    )
except Exception:  # pragma: no cover
    NeuroVisionAnalyzer = None
    DEFAULT_HEMORRHAGE_THRESHOLDS = {}

st.set_page_config(
    page_title="CareVision AI",
    page_icon=":material/neurology:",
    layout="wide",
    initial_sidebar_state="expanded",
)

HISTORY_PATH = Path(__file__).resolve().parent / "rag_store" / "chat_history.json"
esc = htmllib.escape

# --------------------------------------------------------------------------- #
# Icons (inline SVG, single line, no emojis anywhere)
# --------------------------------------------------------------------------- #
ICONS = {
    "stethoscope": '<path d="M11 2v2"/><path d="M5 2v2"/><path d="M5 3H4a2 2 0 0 0-2 2v4a6 6 0 0 0 12 0V5a2 2 0 0 0-2-2h-1"/><path d="M8 15a6 6 0 0 0 12 0v-3"/><circle cx="20" cy="10" r="2"/>',
    "scan": '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><ellipse cx="12" cy="12" rx="5" ry="4.2"/><path d="M12 7.8v8.4"/>',
    "shield": '<path d="M12 3l7 3v5c0 4.5-3 8-7 10-4-2-7-5.5-7-10V6z"/><path d="M9 12l2 2 4-4"/>',
    "alert": '<path d="M10.3 3.9 2.4 18a2 2 0 0 0 1.7 3h15.8a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "external": '<path d="M14 4h6v6"/><path d="M20 4l-9 9"/><path d="M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>',
    "book": '<path d="M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2z"/><path d="M4 21V5"/><path d="M9 8h6"/>',
    "lock": '<rect x="6" y="11" width="12" height="9" rx="2"/><path d="M8.5 11V8a3.5 3.5 0 0 1 7 0v3"/>',
    "unlink": '<path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1"/><path d="M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1"/><path d="M4 4l16 16"/>',
    "upload": '<path d="M12 16V4"/><path d="M7 9l5-5 5 5"/><path d="M4 17v2a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-2"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 8h.01"/>',
    "chat": '<path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/>',
    "calendar": '<rect x="3" y="4" width="18" height="18" rx="2.5" ry="2.5"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/><line x1="12" y1="14" x2="12" y2="18"/><line x1="10" y1="16" x2="14" y2="16"/>',
}


def svg(name: str, size: int = 20, sw: float = 1.6) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="{size}" height="{size}" '
        f'fill="none" stroke="currentColor" stroke-width="{sw}" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>'
    )


def logo(size: int = 40) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" width="{size}" height="{size}" role="img" aria-label="CareVision AI">'
        '<rect width="40" height="40" rx="11" fill="#1E6F68"/>'
        '<g fill="none" stroke="#fff" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M20 9.6C17.7 8.6 15.2 9.9 14.7 12.2C12.6 12.6 11.4 14.6 12 16.5C10.7 17.5 10.6 19.6 11.7 20.9C11.2 22.8 12.4 24.8 14.3 25.2C14.8 27.2 16.9 28.4 18.8 27.6C19.3 27.4 19.7 27.1 20 26.8"/>'
        '<path d="M20 9.6C22.3 8.6 24.8 9.9 25.3 12.2C27.4 12.6 28.6 14.6 28 16.5C29.3 17.5 29.4 19.6 28.3 20.9C28.8 22.8 27.6 24.8 25.7 25.2C25.2 27.2 23.1 28.4 21.2 27.6C20.7 27.4 20.3 27.1 20 26.8"/>'
        '<path d="M20 9.6V26.8"/><path d="M12 16.5c2 0 3.6.8 4.6 2.2"/><path d="M28 16.5c-2 0-3.6.8-4.6 2.2"/>'
        '<path d="M16 31.5h8" stroke-width="1.4"/></g></svg>'
    )


# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{--bg:#F5F7F6;--surface:#FFFFFF;--ink:#14302E;--ink2:#42605C;--muted:#7A908C;--line:#DCE6E2;--teal:#1E6F68;--teal-d:#175750;--teal-s:#E3F0ED;--sage:#EDF2EF;--alert:#B4382E;--alert-s:#FBEEEC;--shadow:0 1px 2px rgba(20,48,46,.04),0 10px 30px rgba(20,48,46,.06);}
.stApp *:not([data-testid="stIconMaterial"]):not(code):not(pre):not(svg):not(path){font-family:'Plus Jakarta Sans','Cairo',system-ui,sans-serif;}
.stApp{background:var(--bg);color:var(--ink);}
#MainMenu,footer,[data-testid="stToolbarActions"],[data-testid="stAppDeployButton"],[data-testid="stDeployButton"],[data-testid="stDecoration"],[data-testid="stStatusWidget"]{display:none!important;visibility:hidden!important;}
[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:2rem;padding-bottom:5rem;}
h1,h2,h3,h4{color:var(--ink);letter-spacing:-.01em;}
a{color:var(--teal);}
:focus-visible{outline:2px solid var(--teal)!important;outline-offset:2px;}

/* Sidebar */
[data-testid="stSidebar"]{background:var(--sage);border-right:1px solid var(--line);}
[data-testid="stSidebar"] .block-container,[data-testid="stSidebarContent"]{padding-top:1.2rem;}
.side-brand{display:flex;align-items:center;gap:.7rem;padding:.2rem .2rem .9rem;}
.side-brand b{font-size:1.02rem;color:var(--ink);font-weight:700;}
.side-label{font-size:.78rem;font-weight:600;color:var(--muted);margin:1.1rem 0 .4rem;letter-spacing:.01em;}
.side-empty{font-size:.85rem;color:var(--muted);line-height:1.5;padding:.4rem .2rem;}
.side-foot{font-size:.74rem;color:var(--muted);line-height:1.5;margin-top:1.6rem;padding:.2rem;}

/* Buttons */
.stButton>button,.stDownloadButton>button{border-radius:12px;border:1px solid var(--line);background:#fff;color:var(--ink);font-weight:600;min-height:2.6rem;transition:border-color .15s,background .15s,box-shadow .15s;}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--teal);color:var(--teal-d);background:#fff;}
[data-testid="stBaseButton-primary"],button[kind="primary"]{background:var(--teal)!important;border:1px solid var(--teal)!important;color:#fff!important;}
[data-testid="stBaseButton-primary"] p,button[kind="primary"] p{color:#fff!important;}
[data-testid="stBaseButton-primary"]:hover,button[kind="primary"]:hover{background:var(--teal-d)!important;border-color:var(--teal-d)!important;}
[data-testid="stBaseButton-tertiary"]{background:transparent!important;border:none!important;box-shadow:none!important;color:var(--ink2)!important;}
[data-testid="stBaseButton-tertiary"]:hover{background:rgba(30,111,104,.08)!important;color:var(--teal-d)!important;}
button:disabled{opacity:.45;}

/* Sidebar history rows */
[class*="st-key-hist_"] button{justify-content:flex-start;text-align:start;padding:.45rem .6rem;min-height:2.3rem;}
[class*="st-key-hist_"] button p{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;width:100%;text-align:start;unicode-bidi:plaintext;font-weight:500;font-size:.88rem;}
[class*="st-key-hist_on_"]{background:var(--teal-s);border-radius:12px;}
[class*="st-key-hist_on_"] button p{font-weight:700;color:var(--teal-d);}
[class*="st-key-histdel_"] button{justify-content:center;padding:.2rem;color:var(--muted)!important;font-size:1.1rem;}
[class*="st-key-histdel_"] button:hover{color:var(--alert)!important;}

/* Welcome */
.hero{text-align:center;max-width:760px;margin:2.6rem auto 2.4rem;}
.hero .mark{display:inline-flex;margin-bottom:1.1rem;}
.hero h1{font-size:2.7rem;line-height:1.15;font-weight:800;margin:.2rem 0 .9rem;}
.hero p{font-size:1.08rem;line-height:1.65;color:var(--ink2);margin:0 auto;max-width:620px;}
.hero .ar{font-family:'Cairo',sans-serif;font-size:1.05rem;color:var(--muted);margin-top:.7rem;}
.st-key-card_consult,.st-key-card_neuro,.st-key-card_booking{background:#fff;border:1px solid var(--line);border-radius:26px;padding:1.8rem 1.7rem 1.5rem;box-shadow:var(--shadow);gap:.85rem;transition:border-color .2s,box-shadow .2s;}
.st-key-card_consult:hover,.st-key-card_neuro:hover,.st-key-card_booking:hover{border-color:#9CC4BE;box-shadow:0 2px 4px rgba(20,48,46,.05),0 18px 44px rgba(30,111,104,.12);}
.slot-bar{display:flex;flex-wrap:wrap;gap:.5rem;margin:.3rem 0 1rem;padding:.7rem .95rem;background:#fff;border:1px solid var(--line);border-radius:14px;}
.slot-chip{font-size:.8rem;font-weight:600;color:var(--muted);background:var(--sage);border:1px solid var(--line);border-radius:999px;padding:.25rem .72rem;}
.slot-chip.filled{background:var(--teal-s);border-color:#9CC4BE;color:var(--teal-d);}
.oc-icon{width:56px;height:56px;border-radius:16px;background:var(--teal-s);color:var(--teal);display:flex;align-items:center;justify-content:center;margin-bottom:1.1rem;}
.oc-title{font-size:1.55rem;font-weight:750;color:var(--ink);line-height:1.2;}
.oc-ar{font-family:'Cairo',sans-serif;font-size:1.05rem;color:var(--teal);margin-top:.25rem;font-weight:600;}
.oc-desc{font-size:.98rem;line-height:1.65;color:var(--ink2);margin:.9rem 0 1rem;min-height:4.8rem;}
.chips{display:flex;flex-wrap:wrap;gap:.45rem;margin-bottom:.4rem;}
.chip{font-size:.78rem;font-weight:600;color:var(--ink2);background:var(--sage);border:1px solid var(--line);border-radius:999px;padding:.28rem .7rem;}
.trust{text-align:center;margin:3.2rem auto 0;max-width:820px;}
.trust-t{font-size:.86rem;font-weight:600;color:var(--ink2);margin-bottom:.9rem;}
.trust-row{display:flex;flex-wrap:wrap;justify-content:center;gap:.6rem 0;}
.trust-row span{font-size:.86rem;font-weight:700;color:var(--muted);padding:0 1.1rem;border-inline-start:1px solid var(--line);}
.trust-row span:first-child{border-inline-start:none;}
.trust-d{font-size:.78rem;color:var(--muted);line-height:1.6;margin-top:1.1rem;}

/* Page headers */
.ph{display:flex;align-items:center;gap:.9rem;margin-bottom:1.2rem;}
.ph-i{width:42px;height:42px;border-radius:12px;background:var(--teal-s);color:var(--teal);display:flex;align-items:center;justify-content:center;flex:none;}
.ph-t{font-size:1.35rem;font-weight:750;color:var(--ink);line-height:1.2;}
.ph-d{font-size:.9rem;color:var(--muted);margin-top:.1rem;}

/* Empty state */
.empty{text-align:center;margin:2.4rem auto 1.6rem;max-width:560px;}
.empty .ei{width:58px;height:58px;border-radius:18px;background:var(--teal-s);color:var(--teal);display:inline-flex;align-items:center;justify-content:center;margin-bottom:1rem;}
.empty h2{font-size:1.6rem;font-weight:750;margin:.2rem 0 .3rem;}
.empty .ar{font-family:'Cairo',sans-serif;font-size:1.1rem;color:var(--ink2);}
.empty small{display:block;color:var(--muted);margin-top:.8rem;font-size:.82rem;}
[class*="st-key-starter_"] button{width:100%;min-height:4.4rem;border-radius:16px;background:#fff;border:1px solid var(--line);justify-content:flex-start;text-align:start;padding:.9rem 1.1rem;box-shadow:0 1px 2px rgba(20,48,46,.03);}
[class*="st-key-starter_"] button p{text-align:start;unicode-bidi:plaintext;font-weight:500;line-height:1.5;font-size:.95rem;white-space:normal;width:100%;}
[class*="st-key-starter_"] button:hover{background:var(--teal-s);border-color:#9CC4BE;}

/* Chat */
[class*="st-key-msg_user_"]{align-self:flex-end;width:fit-content!important;max-width:min(80%,680px);background:var(--teal-s);border:1px solid #CFE3DE;border-radius:18px 18px 6px 18px;padding:.75rem 1.05rem;margin:.35rem 0;gap:0;}
[class*="st-key-msg_bot_"]{background:#fff;border:1px solid var(--line);border-radius:18px 18px 18px 6px;padding:1rem 1.2rem;margin:.35rem 0 .6rem;box-shadow:0 1px 2px rgba(20,48,46,.03);gap:.6rem;}
.msg-rtl{direction:rtl;text-align:right;font-family:'Cairo','Plus Jakarta Sans',sans-serif;line-height:1.85;font-size:1.02rem;}
.msg-ltr{direction:ltr;text-align:left;line-height:1.7;font-size:.99rem;}
.msg-rtl p,.msg-ltr p{margin:.25rem 0 .6rem;}
.msg-rtl ul,.msg-rtl ol{padding-right:1.4rem;padding-left:0;}
.msg-rtl .stMarkdown *{font-family:'Cairo',sans-serif;}
.thinking{display:flex;align-items:center;gap:.7rem;color:var(--ink2);font-weight:600;padding:.2rem 0;}
.thinking .dots{display:inline-flex;gap:5px;}
.thinking .dots i{width:7px;height:7px;border-radius:50%;background:var(--teal);opacity:.25;animation:nvpulse 1.2s infinite ease-in-out;}
.thinking .dots i:nth-child(2){animation-delay:.18s;}
.thinking .dots i:nth-child(3){animation-delay:.36s;}
@keyframes nvpulse{0%,80%,100%{opacity:.25;transform:scale(.85);}40%{opacity:1;transform:scale(1.1);}}
@media (prefers-reduced-motion:reduce){.thinking .dots i{animation:none;opacity:.7;}}
.emerg{display:flex;gap:.7rem;align-items:flex-start;background:var(--alert-s);border:1px solid #F0C9C4;color:#7E2820;border-radius:12px;padding:.7rem .9rem;font-size:.9rem;line-height:1.5;font-weight:600;}
.emerg svg{flex:none;margin-top:2px;color:var(--alert);}
.ctx-chip{display:inline-flex;align-items:center;gap:.4rem;font-size:.76rem;font-weight:600;color:var(--teal-d);background:var(--teal-s);border-radius:999px;padding:.25rem .65rem;width:fit-content;}
[data-testid="stExpander"] details{border:1px solid var(--line);border-radius:12px;background:var(--bg);}
[data-testid="stExpander"] summary{font-weight:600;color:var(--ink2);}
.src-list{display:grid;gap:.55rem;}
.src{display:flex;align-items:center;gap:.8rem;background:#fff;border:1px solid var(--line);border-radius:12px;padding:.65rem .85rem;text-decoration:none!important;color:var(--ink)!important;}
a.src:hover{border-color:var(--teal);}
.src .sid{font-size:.74rem;font-weight:700;color:var(--teal-d);background:var(--teal-s);border-radius:8px;padding:.15rem .5rem;flex:none;}
.src .st{flex:1;min-width:0;}
.src .st b{display:block;font-size:.9rem;font-weight:600;line-height:1.35;}
.src .st span{display:block;font-size:.78rem;color:var(--muted);margin-top:.1rem;}
.src svg{color:var(--teal);flex:none;}
[data-testid="stBottom"]>div{background:var(--bg);}
[data-testid="stChatInput"]{border-radius:16px;border:1px solid var(--line);background:#fff;box-shadow:var(--shadow);}
[data-testid="stChatInput"] textarea{unicode-bidi:plaintext;text-align:start;}

/* Studio */
.st-key-studio,.st-key-assistant_panel{background:#fff;border:1px solid var(--line);border-radius:22px;padding:1.6rem 1.7rem;box-shadow:var(--shadow);gap:1rem;}
.st-key-assistant_panel{margin-top:1.6rem;}
.sec-h{display:flex;align-items:center;gap:.85rem;margin-bottom:.3rem;}
.sec-i{width:40px;height:40px;border-radius:12px;background:var(--teal-s);color:var(--teal);display:flex;align-items:center;justify-content:center;flex:none;}
.sec-t{font-size:1.2rem;font-weight:750;color:var(--ink);}
.sec-d{font-size:.88rem;color:var(--muted);margin-top:.05rem;}
[data-testid="stFileUploader"] section{border:1.5px dashed #B7CFC9;border-radius:16px;background:var(--bg);padding:1.3rem;}
[data-testid="stFileUploader"] label p{font-weight:600;color:var(--ink2);}
.note{display:flex;gap:.6rem;align-items:center;font-size:.85rem;color:var(--ink2);background:var(--sage);border:1px solid var(--line);border-radius:12px;padding:.6rem .85rem;}
.note svg{color:var(--teal);flex:none;}
.kpi-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:.8rem;margin:.4rem 0;}
.kpi{background:var(--bg);border:1px solid var(--line);border-radius:16px;padding:1rem 1.1rem;}
.kpi-l{font-size:.8rem;color:var(--muted);font-weight:600;}
.kpi-v{font-size:1.28rem;font-weight:750;color:var(--ink);margin:.3rem 0 .15rem;line-height:1.25;}
.kpi-s{font-size:.78rem;color:var(--muted);min-height:1rem;}
.kpi.alert{background:var(--alert-s);border-color:#F0C9C4;}
.kpi.alert .kpi-v{color:var(--alert);}
.kpi.ok .kpi-v{color:var(--teal-d);}
.urgent{display:flex;gap:.9rem;align-items:flex-start;background:var(--alert-s);border:1px solid #EDB9B2;border-radius:16px;padding:1rem 1.15rem;margin:.4rem 0;color:#7E2820;}
.urgent-i{width:38px;height:38px;border-radius:11px;background:#fff;color:var(--alert);display:flex;align-items:center;justify-content:center;flex:none;}
.urgent-t{font-weight:750;font-size:1rem;color:#8E241B;}
.urgent-s{font-size:.86rem;line-height:1.55;margin-top:.2rem;}
[class*="st-key-imgcard_"]{background:var(--bg);border:1px solid var(--line);border-radius:16px;padding:.8rem;gap:.5rem;}
[data-testid="stImage"] img{border-radius:10px;}
.img-l{font-weight:650;font-size:.9rem;color:var(--ink);line-height:1.3;}
.img-d{font-size:.78rem;color:var(--muted);line-height:1.35;margin-bottom:.45rem;}
.pb-wrap{display:grid;gap:.65rem;margin-top:.3rem;}
.pb-row{display:grid;grid-template-columns:minmax(120px,210px) 1fr 62px;align-items:center;gap:.9rem;}
.pb-label{font-size:.88rem;font-weight:600;color:var(--ink2);}
.pb-track{position:relative;height:10px;background:var(--sage);border-radius:999px;border:1px solid var(--line);}
.pb-fill{height:100%;background:#8DB9B3;border-radius:999px;}
.pb-fill.top{background:var(--teal);}
.pb-fill.top.alert{background:var(--alert);}
.pb-tick{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--ink);opacity:.55;border-radius:2px;}
.pb-val{font-size:.86rem;font-weight:700;color:var(--ink);text-align:end;}
.pb-note{font-size:.76rem;color:var(--muted);margin-top:.2rem;}
.link-banner{display:flex;align-items:center;gap:.8rem;background:var(--teal-s);border:1px solid #CFE3DE;border-radius:14px;padding:.7rem .95rem;font-size:.9rem;color:var(--ink);}
.link-banner.off{background:var(--sage);border-color:var(--line);color:var(--ink2);}
.link-banner svg{color:var(--teal);flex:none;}
.link-banner .ro{font-size:.74rem;font-weight:700;color:var(--teal-d);background:#fff;border-radius:999px;padding:.15rem .6rem;margin-inline-start:.4rem;}
.link-banner small{display:block;color:var(--muted);font-size:.8rem;margin-top:.1rem;}

@media (max-width:900px){.kpi-grid{grid-template-columns:repeat(2,1fr);}.hero h1{font-size:2rem;}.pb-row{grid-template-columns:100px 1fr 54px;}.oc-desc{min-height:0;}}
</style>
"""

HIDE_SIDEBAR_CSS = """
<style>
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="stExpandSidebarButton"],[data-testid="collapsedControl"]{display:none!important;}
.block-container{max-width:1180px;}
</style>
"""
WIDTH_CSS = {
    "consult": "<style>.block-container{max-width:900px;}</style>",
    "neuro": "<style>.block-container{max-width:1120px;}</style>",
    "booking": "<style>.block-container{max-width:900px;}</style>",
}


def H(markup: str) -> None:
    """Render HTML safely: strip indentation and blank lines so Markdown never
    turns the block into a code block."""
    flat = "\n".join(line.strip() for line in markup.strip().splitlines() if line.strip())
    st.markdown(flat, unsafe_allow_html=True)


def inject_css(view: str) -> None:
    H(BASE_CSS)
    if view == "welcome":
        H(HIDE_SIDEBAR_CSS)
    else:
        H(WIDTH_CSS.get(view, ""))


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
_AR = re.compile(r"[\u0600-\u06FF\u0750-\u077F]")
_LAT = re.compile(r"[A-Za-z]")


def is_ar(text: str) -> bool:
    a = len(_AR.findall(text or ""))
    l = len(_LAT.findall(text or ""))
    return a > 0 and a >= l * 0.6


def safe_md(text: str) -> str:
    """Neutralise raw HTML tags inside model output while keeping Markdown."""
    return re.sub(r"<(?=/?[A-Za-z!])", "&lt;", text or "")


def render_text(text: str) -> None:
    rtl = is_ar(text)
    cls, d = ("msg-rtl", "rtl") if rtl else ("msg-ltr", "ltr")
    st.markdown(f'<div class="{cls}" dir="{d}">\n\n{safe_md(text)}\n\n</div>', unsafe_allow_html=True)


def friendly_error(user_text: str) -> str:
    if is_ar(user_text):
        return "عذرًا، لم أتمكن من إكمال الطلب الآن. حاول مرة أخرى بعد لحظات."
    return "Sorry, I couldn't complete that request just now. Please try again in a moment."


def _pct(v) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return f * 100 if f <= 1.0 else f


def _pretty(label) -> str:
    s = str(label).replace("_", " ").strip()
    return s[:1].upper() + s[1:]


# --------------------------------------------------------------------------- #
# Persistence (rag_store/chat_history.json)
# --------------------------------------------------------------------------- #
def load_store() -> dict:
    data = {"general": [], "neuro": []}
    try:
        if HISTORY_PATH.exists():
            raw = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
            for k in data:
                if isinstance(raw.get(k), list):
                    data[k] = raw[k]
    except Exception:
        pass
    return data


def save_store() -> None:
    try:
        HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = HISTORY_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(st.session_state.store, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, HISTORY_PATH)
    except Exception:
        pass


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def chats(kind: str) -> list:
    return st.session_state.store[kind]


def active_chat(kind: str):
    cid = st.session_state.get(f"active_{kind}")
    return next((c for c in chats(kind) if c["id"] == cid), None)


def title_from(text: str) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    return (t[:42] + "…") if len(t) > 42 else t


# --------------------------------------------------------------------------- #
# State + callbacks
# --------------------------------------------------------------------------- #
def init_state() -> None:
    ss = st.session_state
    if "store" not in ss:
        ss.store = load_store()
    ss.setdefault("view", "welcome")
    ss.setdefault("active_general", None)
    ss.setdefault("active_neuro", None)
    ss.setdefault("pending", None)
    ss.setdefault("scan", None)
    ss.setdefault("scan_error", None)
    ss.setdefault("uploader_n", 0)
    ss.setdefault("voice_n", 0)
    ss.setdefault("last_voice_hash", None)
    ss.setdefault("voice_notice", None)
    ss.setdefault("link_scan", True)
    ss.setdefault("booking_msgs", [])
    ss.setdefault("booking_state", None)


def go(view: str) -> None:
    st.session_state.view = view


def new_chat(kind: str) -> None:
    st.session_state[f"active_{kind}"] = None
    st.session_state.pending = None


def switch_chat(kind: str, cid: str) -> None:
    st.session_state[f"active_{kind}"] = cid
    st.session_state.pending = None


def delete_chat(kind: str, cid: str) -> None:
    st.session_state.store[kind] = [c for c in chats(kind) if c["id"] != cid]
    if st.session_state.get(f"active_{kind}") == cid:
        st.session_state[f"active_{kind}"] = None
    p = st.session_state.pending
    if p and p.get("id") == cid:
        st.session_state.pending = None
    save_store()


def submit(kind: str, text: str, title: str | None = None) -> None:
    text = (text or "").strip()
    if not text:
        return
    chat = active_chat(kind)
    if chat is None:
        chat = {"id": uuid.uuid4().hex[:10], "title": title or title_from(text),
                "created": now_iso(), "updated": now_iso(), "messages": []}
        chats(kind).insert(0, chat)
        st.session_state[f"active_{kind}"] = chat["id"]
    else:
        lst = chats(kind)
        lst.remove(chat)
        lst.insert(0, chat)
    chat["messages"].append({"role": "user", "content": text})
    chat["updated"] = now_iso()
    save_store()
    st.session_state.pending = {"kind": kind, "id": chat["id"]}


def clear_scan() -> None:
    st.session_state.scan = None
    st.session_state.scan_error = None
    st.session_state.uploader_n += 1


def explain_scan() -> None:
    st.session_state.link_scan = True
    new_chat("neuro")
    submit(
        "neuro",
        "Please explain my scan results in simple terms: what the model found, what it may mean, "
        "and what I should discuss with my doctor.",
        title="Scan explanation",
    )
    st.session_state.scroll_assistant = True


# --------------------------------------------------------------------------- #
# Backends (cached once; silent provider failover)
# --------------------------------------------------------------------------- #
class FailoverLLM:
    """Transparent proxy: tries each provider in order, never surfaces provider errors."""

    def __init__(self, providers):
        object.__setattr__(self, "_providers", list(providers))

    def __call__(self, *a, **k):
        return self.__getattr__("__call__")(*a, **k)

    def __getattr__(self, name):
        providers = object.__getattribute__(self, "_providers")
        base = getattr(providers[0], name)
        if not callable(base):
            return base

        def call(*a, **k):
            err = None
            for p in providers:
                fn = getattr(p, name, None)
                if not callable(fn):
                    continue
                try:
                    return fn(*a, **k)
                except Exception as e:  # silent failover
                    err = e
            raise err if err else RuntimeError("provider unavailable")

        return call


def _install_failover(rag) -> None:
    primary = getattr(rag, "llm", None)
    if primary is None:
        return
    chain = [primary]
    for factory in (GroqLLM, ExtractiveFallbackLLM):
        if factory is None or isinstance(primary, factory):
            continue
        try:
            chain.append(factory())
        except Exception:
            pass
    if len(chain) > 1:
        try:
            rag.llm = FailoverLLM(chain)
        except Exception:
            pass


def _ensure_cloud_assets() -> None:
    """Auto-download checkpoints & verified medical KB from HF Hub when missing (e.g. Streamlit Cloud)."""
    try:
        from download_models import ensure_models

        os.environ.setdefault("HF_MODEL_REPO", "sarsoraa/carevision-ai-models")
        ensure_models()
    except Exception:
        pass


@st.cache_resource(show_spinner="Preparing your workspace...")
def _load_rag():
    # Cached ONCE: Qdrant local storage allows a single client lock across reruns.
    _ensure_cloud_assets()
    cfg = RAGConfig()
    if not (cfg.store_dir / "parent_store.json").exists() or not (cfg.store_dir / "child_store.json").exists():
        from rag.indexer import build_rag_index

        build_rag_index(cfg, embed_to_qdrant=False)

    lite = os.getenv("CAREVISION_LITE_RAG", "").strip().lower() in ("1", "true", "yes")
    use_dense = (not lite) and cfg.qdrant_dir.exists()
    rag = NeuroVisionRAG(cfg=cfg, enable_dense=use_dense, enable_reranker=False)
    _install_failover(rag)
    return rag


@st.cache_resource(show_spinner="Preparing the scan studio...")
def _load_analyzer():
    _ensure_cloud_assets()
    return NeuroVisionAnalyzer()


def get_rag():
    if NeuroVisionRAG is None:
        return None
    try:
        return _load_rag()
    except Exception:
        return None


def get_analyzer():
    if NeuroVisionAnalyzer is None:
        return None
    try:
        return _load_analyzer()
    except Exception:
        return None


def _decode_b64_img(b64_str: str | None) -> np.ndarray | None:
    if not b64_str:
        return None
    try:
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64_str))))
    except Exception:
        return None


def ask(kind: str, text: str, history: list, cnn) -> dict:
    """Call FastAPI backend if CAREVISION_API_URL is set, otherwise call local RAG."""
    if is_greeting(text):
        msg = (
            "أهلاً بك في **CareVision AI**.\n\n"
            "أنا هنا أساعدك في أي سؤال طبي أو استفسار عن الأعراض أو التحاليل أو أشعة المخ. "
            "احكيلي حاسس بإيه أو حابب تسأل عن إيه النهارده؟"
            if is_ar(text)
            else "Hello! Welcome to **CareVision AI**.\n\n"
            "I'm here to help with your health questions, symptoms, lab results, or brain imaging. "
            "How are you feeling today, or what would you like to ask about?"
        )
        return {"content": msg, "citations": [], "emergency": False, "cnn": False}

    if API_BASE_URL and httpx is not None:
        try:
            payload = {
                "query": text,
                "mode": "general" if kind == "general" else "neuro",
                "history": history,
                "cnn_result": cnn if kind != "general" else None,
            }
            r = httpx.post(f"{API_BASE_URL}/api/v1/chat", json=payload, timeout=90.0)
            r.raise_for_status()
            data = r.json()
            return {
                "content": (data.get("answer") or "").strip() or friendly_error(text),
                "citations": data.get("citations") or [],
                "emergency": bool(data.get("emergency_flag", False)),
                "cnn": bool(data.get("cnn_context_attached", False)),
            }
        except Exception:
            return {"content": friendly_error(text), "citations": [], "emergency": False, "cnn": False}

    rag = get_rag()
    resp = None
    if rag is not None:
        try:
            if kind == "general":
                resp = rag.answer_general(text, history=history)
            else:
                resp = rag.answer_neuro(text, cnn_result=cnn, history=history)
        except Exception:
            resp = None
    if resp is None:
        return {"content": friendly_error(text), "citations": [], "emergency": False, "cnn": False}
    cits = []
    for c in getattr(resp, "citations", None) or []:
        if isinstance(c, dict):
            cits.append({k: c.get(k, "") for k in ("id", "title", "source", "url")})
    answer = (getattr(resp, "answer", "") or "").strip()
    return {
        "content": answer or friendly_error(text),
        "citations": cits,
        "emergency": bool(getattr(resp, "emergency_flag", False)),
        "cnn": bool(getattr(resp, "cnn_context_attached", False)),
    }


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def render_sidebar(kind: str) -> None:
    with st.sidebar:
        H(f'<div class="side-brand">{logo(34)}<b>CareVision AI</b></div>')
        st.button("Home", icon=":material/home:", key="nav_home", on_click=go, args=("welcome",), width="stretch")
        H('<div class="side-label">Workspace</div>')
        c1, c2 = st.columns(2, gap="small")
        c1.button("Consultation", key="ws_consult", on_click=go, args=("consult",),
                  type="primary" if kind == "general" else "secondary", width="stretch")
        c2.button("Brain scan", key="ws_neuro", on_click=go, args=("neuro",),
                  type="primary" if kind == "neuro" else "secondary", width="stretch")
        st.button("Book a Doctor", icon=":material/calendar_month:", key="ws_booking", on_click=go, args=("booking",),
                  type="primary" if kind == "booking" else "secondary", width="stretch")
        st.write("")
        if kind == "booking":
            st.button("+ Reset Booking", key="reset_booking_side", on_click=reset_booking, width="stretch")
            H('<div class="side-empty">Guided doctor scheduling across specialties (General Medicine, Cardiology, Neurology, Radiology, ENT) and symptom triage in English or Arabic.</div>')
            H('<div class="side-foot">Educational scheduling demo. In emergencies, contact local emergency services immediately.</div>')
            return
        st.button("+ New Consultation" if kind == "general" else "+ New Neurology Chat",
                  key=f"new_{kind}", on_click=new_chat, args=(kind,), width="stretch")
        H(f'<div class="side-label">{"Recent consultations" if kind == "general" else "Recent neurology chats"}</div>')
        items = chats(kind)
        if not items:
            H('<div class="side-empty">Your saved conversations will appear here.</div>')
        active = st.session_state.get(f"active_{kind}")
        for c in items:
            on = c["id"] == active
            with st.container(key=f"hist_on_{kind}_{c['id']}" if on else f"hist_{kind}_{c['id']}"):
                a, b = st.columns([0.84, 0.16], gap="small", vertical_alignment="center")
                a.button(c["title"] or "Conversation", key=f"sw_{kind}_{c['id']}", type="tertiary",
                         on_click=switch_chat, args=(kind, c["id"]), width="stretch")
                with b:
                    with st.container(key=f"histdel_{kind}_{c['id']}"):
                        st.button("×", key=f"del_{kind}_{c['id']}", type="tertiary",
                                  on_click=delete_chat, args=(kind, c["id"]), help="Delete conversation",
                                  width="stretch")
        H('<div class="side-foot">Educational information only. It does not replace advice from a qualified clinician.</div>')


# --------------------------------------------------------------------------- #
# Chat rendering
# --------------------------------------------------------------------------- #
def thinking_html(ar: bool) -> str:
    txt, d = ("جاري التفكير...", "rtl") if ar else ("Thinking...", "ltr")
    return (f'<div class="thinking" dir="{d}" role="status" aria-live="polite">'
            f'<span class="dots"><i></i><i></i><i></i></span><span>{txt}</span></div>')


def render_sources(cits: list, ar: bool) -> None:
    label = f"المصادر الطبية ({len(cits)})" if ar else f"Medical sources ({len(cits)})"
    with st.expander(label):
        cards = []
        for i, c in enumerate(cits, 1):
            title = esc(str(c.get("title") or c.get("source") or "Source"))
            src = esc(str(c.get("source") or ""))
            url = str(c.get("url") or "")
            cid = esc(str(c.get("id") or i))
            inner = (f'<span class="sid">{cid}</span><span class="st"><b>{title}</b><span>{src}</span></span>')
            if url.startswith(("http://", "https://")):
                cards.append(f'<a class="src" href="{esc(url, quote=True)}" target="_blank" rel="noopener noreferrer">{inner}{svg("external", 16)}</a>')
            else:
                cards.append(f'<div class="src">{inner}</div>')
        H(f'<div class="src-list" dir="{"rtl" if ar else "ltr"}">{"".join(cards)}</div>')


def render_message(kind: str, i: int, m: dict) -> None:
    if m["role"] == "user":
        with st.container(key=f"msg_user_{kind}_{i}"):
            render_text(m["content"])
        return
    ar = is_ar(m["content"])
    with st.container(key=f"msg_bot_{kind}_{i}"):
        if m.get("emergency"):
            if ar:
                msg = "قد تكون هذه حالة طارئة. اتصل برقم الطوارئ المحلي أو توجه إلى أقرب قسم طوارئ فورًا."
            else:
                msg = "This may be an emergency. Contact your local emergency number or go to the nearest emergency department now."
            H(f'<div class="emerg" role="alert" dir="{"rtl" if ar else "ltr"}">{svg("alert", 20)}<span>{msg}</span></div>')
        render_text(m["content"])
        if m.get("cnn"):
            H(f'<div class="ctx-chip">{svg("lock", 14)}Answered with your scan as read-only context</div>')
        if m.get("citations"):
            render_sources(m["citations"], ar)


def process_pending(kind: str, chat: dict | None) -> None:
    p = st.session_state.pending
    if not p or p.get("kind") != kind:
        return
    if chat is None or chat["id"] != p.get("id") or not chat["messages"] or chat["messages"][-1]["role"] != "user":
        st.session_state.pending = None
        return
    last = chat["messages"][-1]["content"]
    with st.container(key=f"msg_bot_{kind}_pending"):
        st.empty().markdown(thinking_html(is_ar(last)), unsafe_allow_html=True)
        history = [{"role": m["role"], "content": m["content"]} for m in chat["messages"][:-1]][-12:]
        cnn = None
        scan = st.session_state.scan
        if kind == "neuro" and scan and st.session_state.get("link_scan", True):
            cnn = scan["res"].get("cnn_result")
        out = ask(kind, last, history, cnn)
    chat["messages"].append({"role": "assistant", **out})
    chat["updated"] = now_iso()
    save_store()
    st.session_state.pending = None
    st.rerun()


def starter_grid(kind: str, prompts: list[str]) -> None:
    cols = st.columns(2, gap="small")
    for i, p in enumerate(prompts):
        with cols[i % 2]:
            with st.container(key=f"starter_{kind}_{i}"):
                st.button(p, key=f"st_btn_{kind}_{i}", on_click=submit, args=(kind, p), width="stretch")


CONSULT_STARTERS = [
    "I have a fever and a sore throat. When should I see a doctor?",
    "أنا عندي برد وتكسير في جسمي، أعمل إيه؟",
    "What do high cholesterol results mean, and how can I improve them?",
    "إيه أحسن أكل لمريض السكر؟",
]
NEURO_STARTERS = [
    "What are the early warning signs of a stroke?",
    "ما الفرق بين الصداع النصفي والصداع التوتري؟",
    "How is a brain hemorrhage treated?",
    "إيه الفرق بين الأشعة المقطعية والرنين المغناطيسي للمخ؟",
]


def header(icon: str, title: str, desc: str) -> None:
    col_h, col_home = st.columns([0.85, 0.15], vertical_alignment="center")
    with col_h:
        H(f'<div class="ph"><div class="ph-i">{svg(icon, 22)}</div><div><div class="ph-t">{title}</div><div class="ph-d">{desc}</div></div></div>')
    with col_home:
        st.button("Home", icon=":material/home:", key=f"top_home_{icon}", on_click=go, args=("welcome",), width="stretch")


def render_chat_tools(kind: str, allow_voice: bool = False) -> None:
    """Discreet Material-icon toolbar for Voice (optional) and Emoji insertion."""
    emojis = ["😂", "🤣", "😅", "😊", "🤕", "🤒", "🤧", "😴", "😢", "😰", "💊", "🩺", "❤️", "🙏", "🧠", "✨"]
    if allow_voice:
        col_sp, col_voice, col_pop = st.columns([0.68, 0.16, 0.16], gap="small")
        with col_voice:
            with st.popover("Voice", icon=":material/mic:", width="stretch"):
                st.caption("Record a voice message (Arabic or English)")
                audio_file = st.audio_input(
                    "Record voice message",
                    key=f"voice_{kind}_{st.session_state.voice_n}",
                    label_visibility="collapsed",
                )
                if audio_file is not None:
                    raw = audio_file.getvalue()
                    h = hashlib.md5(raw).hexdigest()
                    if h != st.session_state.get("last_voice_hash"):
                        st.session_state.last_voice_hash = h
                        with st.spinner("Transcribing voice..."):
                            if API_BASE_URL and httpx is not None:
                                try:
                                    r = httpx.post(
                                        f"{API_BASE_URL}/api/v1/voice/transcribe",
                                        files={"file": (audio_file.name or "voice.wav", raw, "audio/wav")},
                                        timeout=45.0,
                                    )
                                    r.raise_for_status()
                                    spoken = (r.json().get("text") or "").strip()
                                except Exception:
                                    spoken = ""
                            else:
                                spoken = transcribe_audio(raw, audio_file.name or "voice.wav") if transcribe_audio else ""
                        st.session_state.voice_n += 1
                        if spoken:
                            st.session_state.voice_notice = None
                            submit(kind, spoken)
                            st.rerun()
                        else:
                            st.session_state.voice_notice = "Could not detect speech clearly. Please try recording again."
                            st.rerun()
    else:
        col_sp, col_pop = st.columns([0.84, 0.16], gap="small")

    with col_pop:
        with st.popover("Emoji", icon=":material/mood:", width="stretch"):
            st.caption("Click an emoji to add it to your message")
            for r in range(0, len(emojis), 4):
                row_cols = st.columns(4, gap="small")
                for c_idx, em in enumerate(emojis[r : r + 4]):
                    if row_cols[c_idx].button(em, key=f"em_{kind}_{r}_{c_idx}", width="stretch"):
                        st.session_state[f"insert_emoji_{kind}"] = em

    if allow_voice and st.session_state.get("voice_notice"):
        st.caption(st.session_state.pop("voice_notice"))

    em_to_insert = st.session_state.pop(f"insert_emoji_{kind}", None)
    if em_to_insert:
        try:
            import streamlit.components.v1 as components

            safe_em = json.dumps(em_to_insert)
            components.html(
                f"""<script>
                (function() {{
                    const doc = window.parent.document;
                    const ta = doc.querySelector('[data-testid="stChatInput"] textarea');
                    if (!ta) return;
                    const setter = Object.getOwnPropertyDescriptor(window.parent.HTMLTextAreaElement.prototype, 'value').set;
                    setter.call(ta, (ta.value || '') + {safe_em});
                    ta.dispatchEvent(new Event('input', {{ bubbles: true }}));
                    ta.focus();
                }})();
                </script>""",
                height=0,
            )
        except Exception:
            pass


def render_consult() -> None:
    chat = active_chat("general")
    msgs = chat["messages"] if chat else []
    header("stethoscope", "Medical Consultation", "Ask in English or Arabic. Answers cite official health sources.")
    if not msgs:
        H(f'<div class="empty"><div class="ei">{svg("stethoscope", 28)}</div><h2>How can I help today?</h2>'
          '<small>Start with a suggestion or type your own question below.</small></div>')
        starter_grid("general", CONSULT_STARTERS)
    for i, m in enumerate(msgs):
        render_message("general", i, m)
    process_pending("general", chat)
    render_chat_tools("general", allow_voice=True)
    text = st.chat_input("Ask about symptoms, tests, medications...  /  اكتب سؤالك الطبي هنا",
                         key="ci_general", disabled=bool(st.session_state.pending))
    if text:
        submit("general", text)
        st.rerun()


# --------------------------------------------------------------------------- #
# Brain scan studio
# --------------------------------------------------------------------------- #
def _box_blur(a: np.ndarray, k: int) -> np.ndarray:
    k = max(1, int(k)) | 1
    if k == 1:
        return a
    pad = k // 2
    p = np.pad(a, ((pad, pad), (pad, pad)), mode="edge")
    c = np.cumsum(p, axis=0, dtype=np.float64)
    c = np.vstack([np.zeros((1, c.shape[1])), c])
    a1 = (c[k:] - c[:-k]) / k
    c = np.cumsum(a1, axis=1)
    c = np.hstack([np.zeros((c.shape[0], 1)), c])
    return ((c[:, k:] - c[:, :-k]) / k).astype(np.float32)


def make_demo_case() -> dict:
    """Simulated head CT slice with an intraparenchymal bleed + Grad-CAM-style heatmap."""
    n = 320
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    cx, cy = n / 2, n / 2 + 4
    r = np.sqrt(((xx - cx) / 112) ** 2 + ((yy - cy) / 138) ** 2)
    rng = np.random.default_rng(11)

    img = np.zeros((n, n), np.float32)
    img[r < 1.0] = 0.30
    img[r < 0.93] = 0.92
    brain = r < 0.84
    img[brain] = 0.40
    img[brain] += (_box_blur(rng.normal(0, 1, (n, n)).astype(np.float32), 5) * 0.22)[brain]

    def blob(x0, y0, rx, ry, jitter=None):
        d = ((xx - x0) / rx) ** 2 + ((yy - y0) / ry) ** 2
        if jitter is not None:
            d = d + jitter
        return np.exp(-(d ** 2))

    img -= 0.20 * blob(cx - 17, cy - 12, 9, 27) * brain
    img -= 0.20 * blob(cx + 17, cy - 12, 9, 27) * brain
    img -= 0.12 * blob(cx, cy + 6, 3, 14) * brain
    img += 0.025 * np.exp(-(((xx - cx) / 1.6) ** 2)) * (r < 0.8)

    hx, hy = cx + 48, cy - 8
    wob = _box_blur(rng.normal(0, 1, (n, n)).astype(np.float32), 9) * 0.9
    img -= 0.08 * blob(hx, hy, 40, 32) * brain
    img += 0.36 * blob(hx, hy, 24, 17, jitter=wob * 0.25) * brain

    img = np.clip(_box_blur(img, 3), 0, 1)

    heat = np.exp(-(((xx - hx) / 34) ** 2 + ((yy - hy) / 28) ** 2))
    heat += 0.28 * np.exp(-(((xx - hx + 30) / 26) ** 2 + ((yy - hy - 26) / 22) ** 2))
    heat = _box_blur(heat * (r < 0.9), 7)
    heat = np.clip(heat / max(heat.max(), 1e-6), 0, 1)

    rr = np.clip(1.5 - np.abs(4 * heat - 3), 0, 1)
    gg = np.clip(1.5 - np.abs(4 * heat - 2), 0, 1)
    bb = np.clip(1.5 - np.abs(4 * heat - 1), 0, 1)
    color = np.stack([rr, gg, bb], -1)
    base = np.stack([img] * 3, -1)
    alpha = (heat[..., None] ** 0.8) * 0.55
    overlay = (1 - alpha) * base + alpha * color

    return {
        "ready": True,
        "modality": "CT",
        "modality_confidence": 0.97,
        "display_image": (img * 255).astype(np.uint8),
        "heatmap": (color * 255).astype(np.uint8),
        "overlay": (np.clip(overlay, 0, 1) * 255).astype(np.uint8),
        "cnn_result": {
            "modality": "CT",
            "condition": "Intraparenchymal hemorrhage",
            "hemorrhage_detected": True,
            "confidence": 0.94,
            "all_probabilities": {
                "Intraparenchymal": 0.94, "Subdural": 0.08, "Subarachnoid": 0.04,
                "Intraventricular": 0.03, "Epidural": 0.01, "No hemorrhage": 0.06,
            },
        },
        "message": "Demo case",
    }


def _img(a):
    a = np.asarray(a)
    if a.dtype != np.uint8:
        a = a.astype(np.float32)
        if a.size and a.max() <= 1.0 + 1e-6:
            a = a * 255.0
        a = np.clip(a, 0, 255).astype(np.uint8)
    return a


def run_analysis(file_bytes: bytes, name: str, modality: str) -> dict:
    if API_BASE_URL and httpx is not None:
        try:
            r = httpx.post(
                f"{API_BASE_URL}/api/v1/scan/analyze",
                files={"file": (name, file_bytes)},
                data={"modality": modality, "include_images": "true"},
                timeout=90.0,
            )
            r.raise_for_status()
            data = r.json()
            return {
                "ready": bool(data.get("ready", False)),
                "modality": data.get("modality", modality),
                "modality_confidence": data.get("modality_confidence"),
                "modality_source": data.get("modality_source", ""),
                "display_image": _decode_b64_img(data.get("display_image_b64")),
                "heatmap": _decode_b64_img(data.get("heatmap_b64")),
                "overlay": _decode_b64_img(data.get("overlay_b64")),
                "cnn_result": data.get("cnn_result"),
                "thresholds": data.get("thresholds"),
                "message": data.get("message"),
            }
        except Exception:
            return {"ready": False, "message": "Could not reach the scan analysis service. Please try again shortly."}

    analyzer = get_analyzer()
    if analyzer is None:
        return {"ready": False, "message": "Scan analysis is temporarily unavailable. Please try again shortly."}
    try:
        return analyzer.analyze_upload(file_bytes, name, modality_override=modality)
    except Exception:
        return {"ready": False, "message": "We couldn't read this file. Please check the format and try another image."}


def kpi(label: str, value: str, sub: str = "", tone: str = "") -> str:
    return (f'<div class="kpi {tone}"><div class="kpi-l">{esc(label)}</div>'
            f'<div class="kpi-v">{esc(value)}</div><div class="kpi-s">{esc(sub)}</div></div>')


def prob_bars(probs: dict, hemorrhage: bool, thresholds: dict | None = None) -> str:
    items = sorted(((k, _pct(v)) for k, v in probs.items()), key=lambda kv: -kv[1])
    if isinstance(thresholds, dict) and thresholds:
        thr_map = thresholds
    elif API_BASE_URL:
        thr_map = DEFAULT_HEMORRHAGE_THRESHOLDS if isinstance(DEFAULT_HEMORRHAGE_THRESHOLDS, dict) else {}
    else:
        analyzer = get_analyzer()
        thr_map = getattr(analyzer, "hemorrhage_thresholds", None) or (
            DEFAULT_HEMORRHAGE_THRESHOLDS if isinstance(DEFAULT_HEMORRHAGE_THRESHOLDS, dict) else {}
        )
    rows, has_tick = [], False
    for idx, (k, p) in enumerate(items):
        tick = ""
        thr = thr_map.get(k) if k in thr_map else thr_map.get(str(k).lower())
        if isinstance(thr, (int, float)):
            has_tick = True
            tick = f'<span class="pb-tick" style="left:{min(_pct(thr), 100):.1f}%"></span>'
        cls = "pb-fill"
        if idx == 0:
            cls += " top" + (" alert" if hemorrhage else "")
        rows.append(
            f'<div class="pb-row"><div class="pb-label">{esc(_pretty(k))}</div>'
            f'<div class="pb-track"><div class="{cls}" style="width:{max(p, 0.8):.1f}%"></div>{tick}</div>'
            f'<div class="pb-val">{p:.1f}%</div></div>')
    note = '<div class="pb-note">The vertical marker shows the decision threshold for each class.</div>' if has_tick else ""
    return f'<div class="pb-wrap">{"".join(rows)}</div>{note}'


def build_report(scan: dict) -> str:
    res = scan["res"]
    cnn = res.get("cnn_result") or {}
    probs = cnn.get("all_probabilities") or {}
    hem = bool(cnn.get("hemorrhage_detected"))
    modality = str(cnn.get("modality") or res.get("modality", "Unknown"))
    cond = str(cnn.get("condition", "Not available"))
    tumor_pos = modality == "MRI" and "no tumor" not in cond.lower()
    if hem:
        status_str = "Urgent clinical review recommended"
    elif tumor_pos:
        status_str = "Specialist neurology/radiology review recommended"
    else:
        status_str = "No tumor flagged" if modality == "MRI" else "No hemorrhage flagged"
    lines = [
        "# CareVision AI: Scan Report", "",
        f"- Generated: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Source: {scan.get('name', 'Uploaded scan')}",
        f"- Modality: {modality}",
        f"- Primary finding: {cond}",
        f"- Confidence: {_pct(cnn.get('confidence', 0)):.1f}%",
        f"- Status: {status_str}",
    ]
    if scan.get("demo"):
        lines.append("- Note: simulated demo case, not a real patient scan")
    lines += ["", "## Class probabilities", "", "| Class | Probability |", "|---|---|"]
    for k, v in sorted(probs.items(), key=lambda kv: -_pct(kv[1])):
        lines.append(f"| {_pretty(k)} | {_pct(v):.1f}% |")
    lines += ["", "## Important", "",
              "This automated screening supports, but does not replace, review by a qualified radiologist or physician. "
              "If symptoms are severe or worsening, seek emergency care immediately."]
    return "\n".join(lines)


def render_results(scan: dict) -> None:
    res = scan["res"]
    cnn = res.get("cnn_result") or {}
    probs = cnn.get("all_probabilities") or {}
    hem = bool(cnn.get("hemorrhage_detected"))
    top = max(probs.items(), key=lambda kv: _pct(kv[1]))[0] if probs else None
    finding = cnn.get("condition") or (_pretty(top) if top else "Not available")
    conf = _pct(cnn.get("confidence", 0))
    modality = cnn.get("modality") or res.get("modality") or "Unknown"
    tumor_pos = modality == "MRI" and "no tumor" not in str(finding).lower()
    flagged = hem or tumor_pos
    mconf = res.get("modality_confidence")
    msub = f"{_pct(mconf):.0f}% detection confidence" if mconf is not None else ""

    if scan.get("demo"):
        H(f'<div class="note">{svg("info", 18)}<span>Demo case: a simulated head CT and heatmap, shown for preview only.</span></div>')

    if hem:
        status_label = "Urgent review"
    elif tumor_pos:
        status_label = "Clinical review"
    else:
        status_label = "No tumor flagged" if modality == "MRI" else "No hemorrhage flagged"

    H('<div class="kpi-grid">'
      + kpi("Modality", str(modality), msub)
      + kpi("Primary Finding", str(finding), "Highest-scoring class", "alert" if flagged else "")
      + kpi("Confidence", f"{conf:.1f}%", "Model certainty")
      + kpi("Status", status_label,
            "Screening result, not a diagnosis", "alert" if flagged else "ok")
      + "</div>")

    if hem:
        H(f'<div class="urgent" role="alert"><div class="urgent-i">{svg("alert", 22)}</div><div>'
          '<div class="urgent-t">Possible hemorrhage detected. Urgent clinical review is recommended.</div>'
          '<div class="urgent-s">This automated screening does not replace a radiologist. If there is severe headache, weakness, '
          'confusion, or loss of consciousness, contact emergency services now.</div>'
          '<div class="urgent-s" dir="rtl" lang="ar">تم رصد اشتباه بنزيف. يُنصح بمراجعة طبية عاجلة.</div></div></div>')
    elif tumor_pos:
        H(f'<div class="urgent" role="alert"><div class="urgent-i">{svg("alert", 22)}</div><div>'
          f'<div class="urgent-t">Possible {esc(str(finding))} detected. Specialist review is recommended.</div>'
          '<div class="urgent-s">This automated MRI screening supports, but does not replace, evaluation by a qualified radiologist or neurologist.</div>'
          '<div class="urgent-s" dir="rtl" lang="ar">تم رصد اشتباه بوجود ورم في أشعة الرنين. يُنصح بمراجعة طبيب أشعة أو مخ وأعصاب مختص.</div></div></div>')

    cols = st.columns(3, gap="medium")
    panels = [
        ("Original Scan", "The image as uploaded", res.get("display_image")),
        ("Attention Heatmap", "Regions the model weighted most", res.get("heatmap")),
        ("Overlay", "Heatmap blended over the scan", res.get("overlay")),
    ]
    for i, (col, (lab, desc, arr)) in enumerate(zip(cols, panels)):
        with col:
            with st.container(key=f"imgcard_{i}"):
                H(f'<div class="img-l">{lab}</div><div class="img-d">{desc}</div>')
                if arr is not None:
                    st.image(_img(arr), width="stretch", clamp=True)

    if probs:
        H('<div class="sec-t" style="font-size:1.02rem;margin-top:.6rem">Class probabilities</div>')
        H(prob_bars(probs, flagged, thresholds=res.get("thresholds")))

    a, b, d, c = st.columns([1.35, 0.95, 0.85, 0.5], gap="small")
    a.button("Explain in Neuro Chat", key="explain", type="primary", on_click=explain_scan, width="stretch")
    b.download_button("Download Report", data=build_report(scan), key="dl_report",
                      file_name=f"carevision_report_{datetime.now():%Y%m%d_%H%M}.md",
                      mime="text/markdown", width="stretch")
    d.button("Book Doctor", icon=":material/calendar_month:", key="book_from_scan", on_click=go, args=("booking",), width="stretch")
    c.button("Clear", key="clear_scan", on_click=clear_scan, width="stretch")


def render_studio() -> None:
    with st.container(key="studio"):
        H(f'<div class="sec-h"><div class="sec-i">{svg("scan", 22)}</div><div>'
          '<div class="sec-t">Brain Scan Studio</div>'
          '<div class="sec-d">Screen a head CT or brain MRI and see which regions drove the result.</div></div></div>')
        left, right = st.columns([1.4, 1], gap="large")
        with left:
            up = st.file_uploader("Upload a scan (.dcm, .png, .jpg, .jpeg)", type=["dcm", "png", "jpg", "jpeg"],
                                  key=f"up_{st.session_state.uploader_n}")
        with right:
            mod = st.segmented_control("Modality", ["Auto", "CT", "MRI"], default="Auto", key="modality") or "Auto"
            b1, b2 = st.columns(2, gap="small")
            analyze = b1.button("Analyze Scan", key="analyze", type="primary", disabled=up is None, width="stretch")
            demo = b2.button("Load Demo Case", key="demo", width="stretch")

        if analyze and up is not None:
            with st.spinner("Analyzing scan..."):
                res = run_analysis(up.getvalue(), up.name, mod)
            if res.get("ready"):
                st.session_state.scan = {"res": res, "name": up.name, "demo": False}
                st.session_state.scan_error = None
            else:
                st.session_state.scan = None
                st.session_state.scan_error = res.get("message") or "This scan could not be analyzed."
        if demo:
            st.session_state.scan = {"res": make_demo_case(), "name": "Demo head CT", "demo": True}
            st.session_state.scan_error = None

        if st.session_state.scan_error:
            H(f'<div class="urgent" style="background:var(--sage);border-color:var(--line);color:var(--ink2)">'
              f'<div class="urgent-i" style="color:var(--teal)">{svg("info", 20)}</div>'
              f'<div class="urgent-s" style="margin:0;align-self:center">{esc(st.session_state.scan_error)}</div></div>')
            st.button("Clear", key="clear_err", on_click=clear_scan)
        if st.session_state.scan:
            render_results(st.session_state.scan)


# --------------------------------------------------------------------------- #
# Neurology assistant
# --------------------------------------------------------------------------- #
def render_assistant() -> None:
    chat = active_chat("neuro")
    msgs = chat["messages"] if chat else []
    scan = st.session_state.scan
    with st.container(key="assistant_panel"):
        H(f'<div class="sec-h"><div class="sec-i">{svg("chat", 22)}</div><div>'
          '<div class="sec-t">Neurology Assistant</div>'
          '<div class="sec-d">Ask about symptoms, imaging, and neurological conditions in English or Arabic.</div></div></div>')

        if scan:
            cnn = scan["res"].get("cnn_result") or {}
            a, b = st.columns([3, 1], gap="medium", vertical_alignment="center")
            linked = b.toggle("Use scan in answers", key="link_scan")
            what = f'{esc(str(cnn.get("modality") or scan["res"].get("modality", "Scan")))}: {esc(str(cnn.get("condition", "scan result")))}'
            if linked:
                a.markdown(f'<div class="link-banner">{svg("lock", 20)}<div><b>Active scan linked</b>'
                           f'<span class="ro">Read-Only Context</span><small>{what}</small></div></div>',
                           unsafe_allow_html=True)
            else:
                a.markdown(f'<div class="link-banner off">{svg("unlink", 20)}<div><b>Scan not linked</b>'
                           f'<small>Answers will not use {what}.</small></div></div>', unsafe_allow_html=True)

        if not msgs:
            H('<div class="empty" style="margin:1.2rem auto .8rem"><h2 style="font-size:1.25rem">What would you like to know?</h2></div>')
            starter_grid("neuro", NEURO_STARTERS)
        for i, m in enumerate(msgs):
            render_message("neuro", i, m)
        process_pending("neuro", chat)
        render_chat_tools("neuro", allow_voice=False)
        text = st.chat_input("Ask the neurology assistant...  /  اسأل مساعد الأعصاب", key="ci_neuro",
                             disabled=bool(st.session_state.pending))
        if text:
            submit("neuro", text)
            st.rerun()


def maybe_scroll_to_assistant() -> None:
    if st.session_state.get("scroll_assistant"):
        st.session_state.scroll_assistant = False
        try:
            import streamlit.components.v1 as components
            components.html(
                "<script>const el=window.parent.document.querySelector('.st-key-assistant_panel');"
                "if(el){el.scrollIntoView({behavior:'smooth',block:'start'});}</script>", height=0)
        except Exception:
            pass


def render_neuro() -> None:
    header("scan", "Brain Scan & Neurology", "Head CT and brain MRI screening with visual explanations, plus a neurology assistant.")
    render_studio()
    render_assistant()
    maybe_scroll_to_assistant()


# --------------------------------------------------------------------------- #
# Doctor Appointment Booking & Symptom Triage (GUS Frame-Based Agent)
# --------------------------------------------------------------------------- #
BOOKING_STARTERS = [
    "Book a neurology doctor in Cairo after 6 pm on Friday",
    "عايز أحجز دكتور باطنة في الجيزة يوم الأحد بعد الساعة 5",
    "Book an online cardiology consultation on Monday before 4 pm",
    "عندي صداع شديد ودوخة بقالهم يومين، محتاج تقييم للأعراض",
]

BOOKING_SLOT_LABELS = {
    "appointment_booking": [
        ("specialty", "Specialty"),
        ("city", "City"),
        ("day", "Day"),
        ("time", "Time"),
        ("visit_type", "Visit Type"),
    ],
    "symptom_triage": [
        ("symptom", "Symptom"),
        ("duration", "Duration"),
        ("severity", "Severity"),
        ("age_group", "Age Group"),
        ("red_flags", "Red Flags"),
    ],
}


def reset_booking() -> None:
    st.session_state.booking_msgs = []
    st.session_state.booking_state = None


def step_booking(text: str) -> None:
    msg = (text or "").strip()
    if not msg:
        return
    st.session_state.booking_msgs.append({"role": "user", "content": msg})
    out = None
    if API_BASE_URL and httpx is not None:
        try:
            r = httpx.post(
                f"{API_BASE_URL}/api/v1/dialogue/step",
                json={"message": msg, "dialogue_state": st.session_state.booking_state},
                timeout=45.0,
            )
            r.raise_for_status()
            out = r.json()
        except Exception:
            out = None
    if out is None and MedicalGUSAgent is not None:
        agent = MedicalGUSAgent(st.session_state.booking_state)
        out = agent.step(msg)
        if not out.get("handled"):
            state = out.get("dialogue_state") or MedicalGUSAgent.empty_state()
            state["active_frame"] = "appointment_booking"
            out = MedicalGUSAgent(state).step(msg)
    if out:
        st.session_state.booking_state = out.get("dialogue_state")
        st.session_state.booking_msgs.append({
            "role": "assistant",
            "content": out.get("answer") or friendly_error(msg),
            "emergency": bool(out.get("emergency_flag", False)),
        })
    else:
        st.session_state.booking_msgs.append({
            "role": "assistant",
            "content": friendly_error(msg),
            "emergency": False,
        })


def render_booking_slots() -> None:
    bstate = st.session_state.booking_state or {}
    active_frame = bstate.get("active_frame") or "appointment_booking"
    frames = bstate.get("frames") or {}
    slots_obj = frames.get(active_frame) or {}
    meta = BOOKING_SLOT_LABELS.get(active_frame, BOOKING_SLOT_LABELS["appointment_booking"])
    chips = []
    for key, label in meta:
        val = slots_obj.get(key)
        if val:
            vtxt = val.get("label", str(val)) if isinstance(val, dict) else str(val)
            chips.append(f'<span class="slot-chip filled">{esc(label)}: {esc(vtxt)}</span>')
        else:
            chips.append(f'<span class="slot-chip">{esc(label)}</span>')
    H(f'<div class="slot-bar">{"".join(chips)}</div>')


def render_booking() -> None:
    header(
        "calendar",
        "Doctor Appointment & Symptom Triage",
        "Book doctors across specialties or triage symptoms step-by-step in English or Arabic.",
    )
    render_booking_slots()
    msgs = st.session_state.booking_msgs
    if not msgs:
        H(
            f'<div class="empty"><div class="ei">{svg("calendar", 28)}</div>'
            '<h2>Schedule a Doctor or Check Symptoms</h2>'
            '<small>Tell us specialty, city, day &amp; time in one sentence or step-by-step (English or Arabic).</small></div>'
        )
        cols = st.columns(2, gap="small")
        for i, prompt in enumerate(BOOKING_STARTERS):
            with cols[i % 2]:
                with st.container(key=f"starter_booking_{i}"):
                    st.button(prompt, key=f"st_btn_booking_{i}", on_click=step_booking, args=(prompt,), width="stretch")
    for i, m in enumerate(msgs):
        render_message("booking", i, m)

    text = st.chat_input(
        "e.g., Neurology doctor in Cairo after 6 pm on Friday  /  احجز دكتور في القاهرة يوم الجمعة",
        key="ci_booking",
    )
    if text:
        step_booking(text)
        st.rerun()


# --------------------------------------------------------------------------- #
# Welcome
# --------------------------------------------------------------------------- #
def option_card(icon: str, title: str, desc: str, chips: list[str]) -> None:
    chips_html = "".join(f'<span class="chip">{c}</span>' for c in chips)
    H(f'<div class="oc-icon">{svg(icon, 28)}</div><div class="oc-title">{title}</div>'
      f'<p class="oc-desc">{desc}</p><div class="chips">{chips_html}</div>')


def render_welcome() -> None:
    H(f'<div class="hero"><div class="mark">{logo(60)}</div>'
      '<h1>Where Medical Vision Meets Clear Care</h1>'
      '<p>Trusted medical consultations, explainable brain scan screening, and guided doctor booking.</p></div>')
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        with st.container(key="card_consult"):
            option_card("stethoscope", "Medical Consultation",
                        "Talk through everyday symptoms, chronic conditions, lab tests, medications, and nutrition in English or Arabic.",
                        ["Symptoms", "Lab tests", "Medications", "Voice input"])
            st.button("Start a consultation", key="go_consult", type="primary", on_click=go, args=("consult",), width="stretch")
    with c2:
        with st.container(key="card_neuro"):
            option_card("scan", "Brain Scan & Neurology",
                        "Screen a head CT or brain MRI with visual Grad-CAM heatmaps, then discuss the findings with a neurology assistant.",
                        ["Head CT", "Brain MRI", "Grad-CAM", "Neurology chat"])
            st.button("Open brain scan studio", key="go_neuro", type="primary", on_click=go, args=("neuro",), width="stretch")
    with c3:
        with st.container(key="card_booking"):
            option_card("calendar", "Book a Doctor & Triage",
                        "Schedule appointments across medical specialties or run quick guided symptom triage in English or Arabic.",
                        ["All specialties", "Clinic & Online", "Time filters", "Symptom triage"])
            st.button("Book a doctor", key="go_booking", type="primary", on_click=go, args=("booking",), width="stretch")
    H('<div class="trust">'
      '<div class="trust-row"><span>WHO</span><span>NHS</span><span>NIH MedlinePlus</span><span>NIH NINDS</span><span>RSNA</span></div>'
      '<div class="trust-d" dir="rtl" lang="ar" style="font-family:Cairo,sans-serif">'
      'المعلومات المقدمة للتوعية فقط ولا تغني عن استشارة الطبيب. في الحالات الطارئة اتصل بالإسعاف.</div></div>')


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    init_state()
    view = st.session_state.view
    inject_css(view)
    if view == "welcome":
        render_welcome()
    elif view == "consult":
        render_sidebar("general")
        render_consult()
    elif view == "booking":
        render_sidebar("booking")
        render_booking()
    else:
        render_sidebar("neuro")
        render_neuro()


main()
