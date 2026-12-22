"""CineFlix — Clean Single-Page Streamlit Movies & Series Recommendation System."""

from __future__ import annotations

import html
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from auto_updater import (
    get_sync_state,
    sync_new_movies_and_series,
    trigger_background_auto_sync,
)
from chatbot_engine import ask_cineflix_bot, build_chat_search_index, resolve_api_key
from data_pipeline import (
    apply_filters,
    clear_watchlist,
    fetch_extra_details_live,
    fetch_posters_for_rows,
    fetch_series_episode_info,
    fetch_series_episodes_for_rows,
    fetch_single_title_details,
    fetch_trailer_for_title,
    load_and_prepare_data,
    load_core_data,
    load_or_build_tfidf,
    load_search_data,
    load_tfidf_only,
    load_watchlist,
    recommend_movies,
    recommend_similar_to_movie,
    search_movies_fast,
    shorten_story,
    smart_filter_selection,
    toggle_watchlist_item,
)
from fuzzy_search import load_or_build_fuzzy_index, normalize_text, resolve_search_query

ICON_PATH = Path(__file__).resolve().parent / ".streamlit" / "cineflix_icon.png"

st.set_page_config(
    page_title="CineFlix | Movies & Series Recommender",
    page_icon=str(ICON_PATH) if ICON_PATH.exists() else "✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Warm Velvet Theatre Home Background (distinct from card surfaces) */
.stApp,
[data-testid="stAppViewContainer"] {
    background-color: #0D0A10 !important;
    background-image:
        radial-gradient(64% 48% at 14% 0%, rgba(159, 18, 57, 0.18) 0%, transparent 64%),
        radial-gradient(52% 44% at 88% 4%, rgba(217, 119, 6, 0.11) 0%, transparent 62%),
        radial-gradient(70% 52% at 50% 100%, rgba(45, 22, 54, 0.28) 0%, transparent 72%) !important;
    background-attachment: fixed !important;
}
[data-testid="stHeader"] {
    background: transparent !important;
}

/* Single-page clean canvas: hide sidebar & Streamlit chrome */
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stSidebarNav"],
#MainMenu,
footer {
    display: none !important;
}

.block-container {
    padding-top: 2.0rem !important;
    padding-bottom: 3rem !important;
    max-width: 1380px;
}

/* Editorial Top Navbar */
.cine-nav {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
    padding: 0.95rem 1.35rem;
    margin-bottom: 1.05rem;
    background: linear-gradient(125deg, rgba(159, 18, 57, 0.22) 0%, rgba(25, 20, 32, 0.92) 55%, rgba(217, 119, 6, 0.12) 100%);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.12);
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.48), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    border-radius: 16px;
}
.cine-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    font-size: 1.82rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.03em;
    line-height: 1.1;
}
.cine-brand span { color: #E50914; }
.cine-svg-icon {
    display: inline-flex;
    align-items: center;
    vertical-align: -2px;
    margin-right: 0.35rem;
}
.cine-tagline {
    font-size: 0.84rem;
    color: #CBD5E1;
    margin-top: 0.24rem;
}

/* Mode Radio Pills */
div[data-testid="stRadio"] > div {
    background: rgba(24, 20, 32, 0.92);
    backdrop-filter: blur(12px);
    padding: 0.34rem;
    border-radius: 13px;
    border: 1px solid rgba(255, 255, 255, 0.13);
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.40);
    display: inline-flex;
    gap: 0.3rem;
}
div[data-testid="stRadio"] label {
    padding: 0.42rem 0.95rem !important;
    border-radius: 9px !important;
    transition: background 0.22s ease, transform 0.22s ease !important;
}
div[data-testid="stRadio"] label:hover {
    background: rgba(255, 255, 255, 0.08) !important;
}

/* Custom Inputs & Selectors */
[data-baseweb="select"] > div,
[data-baseweb="input"] > div {
    background-color: rgba(24, 21, 34, 0.92) !important;
    border-color: rgba(255, 255, 255, 0.15) !important;
    border-radius: 11px !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}
[data-baseweb="select"] > div:focus-within,
[data-baseweb="input"] > div:focus-within {
    border-color: #3B82F6 !important;
    box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.25) !important;
}

/* Animated Gloss-Sweep Buttons (Primary, Secondary, Link, Popover) */
.stButton > button,
[data-testid="stFormSubmitButton"] button,
[data-testid="stPopover"] button,
[data-testid="stLinkButton"] a {
    border-radius: 11px !important;
    font-weight: 600 !important;
    letter-spacing: 0.01em !important;
    position: relative !important;
    overflow: hidden !important;
    transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.24s ease, border-color 0.24s ease, background 0.24s ease !important;
}
.stButton > button::before,
[data-testid="stFormSubmitButton"] button::before,
[data-testid="stPopover"] button::before,
[data-testid="stLinkButton"] a::before {
    content: "";
    position: absolute;
    top: 0;
    left: -85%;
    width: 55%;
    height: 100%;
    background: linear-gradient(120deg, transparent 0%, rgba(255, 255, 255, 0.26) 50%, transparent 100%);
    transform: skewX(-20deg);
    transition: left 0.55s cubic-bezier(0.22, 1, 0.36, 1);
    pointer-events: none;
}
.stButton > button:hover::before,
[data-testid="stFormSubmitButton"] button:hover::before,
[data-testid="stPopover"] button:hover::before,
[data-testid="stLinkButton"] a:hover::before {
    left: 140%;
}
.stButton > button[kind="primary"],
[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(135deg, #E50914 0%, #B91C1C 62%, #881337 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.22) !important;
    box-shadow: 0 6px 20px rgba(229, 9, 20, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.22) !important;
}
.stButton > button[kind="primary"]:hover,
[data-testid="stFormSubmitButton"] button:hover {
    transform: translateY(-2.5px) scale(1.015) !important;
    box-shadow: 0 12px 28px rgba(229, 9, 20, 0.58), 0 0 18px rgba(251, 113, 133, 0.28) !important;
    border-color: rgba(255, 255, 255, 0.44) !important;
}
.stButton > button[kind="secondary"],
[data-testid="stPopover"] button,
[data-testid="stLinkButton"] a {
    background: linear-gradient(180deg, #22273B 0%, #191D2E 100%) !important;
    color: #E2E8F0 !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.34), inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
}
.stButton > button[kind="secondary"]:hover,
[data-testid="stPopover"] button:hover,
[data-testid="stLinkButton"] a:hover {
    transform: translateY(-2px) !important;
    border-color: #60A5FA !important;
    color: #FFFFFF !important;
    background: linear-gradient(180deg, #28304A 0%, #1E2438 100%) !important;
    box-shadow: 0 8px 24px rgba(37, 99, 235, 0.34), inset 0 0 12px rgba(59, 130, 246, 0.14) !important;
}
.stButton > button:active,
[data-testid="stFormSubmitButton"] button:active,
[data-testid="stPopover"] button:active,
[data-testid="stLinkButton"] a:active {
    transform: scale(0.96) !important;
}

/* Brand-New Cinema Film-Reel Aperture & Holographic Wave Loader */
@keyframes cineSpin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}
@keyframes waveSlide {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes barSlide {
    0% { transform: translateX(-110%); }
    100% { transform: translateX(240%); }
}
@keyframes dotBounce {
    0%, 80%, 100% { transform: translateY(0); opacity: 0.45; }
    40% { transform: translateY(-5px); opacity: 1.0; }
}
.cine-buffer-box {
    background: linear-gradient(145deg, rgba(13, 21, 40, 0.90) 0%, rgba(7, 11, 23, 0.96) 100%);
    backdrop-filter: blur(18px);
    border: 1px solid rgba(56, 189, 248, 0.38);
    border-radius: 20px;
    padding: 1.85rem 1.45rem;
    margin: 0.75rem 0 1.25rem 0;
    text-align: center;
    box-shadow: 0 16px 44px rgba(14, 165, 233, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.12);
}
.cine-prism-wrap {
    position: relative;
    width: 74px;
    height: 74px;
    margin: 0 auto 0.9rem auto;
    display: flex;
    align-items: center;
    justify-content: center;
}
.cine-conic-halo {
    position: absolute;
    inset: 0;
    border-radius: 50%;
    padding: 3px;
    background: conic-gradient(from 0deg, transparent 0%, #38BDF8 35%, #E50914 70%, #F5C518 90%, transparent 100%);
    -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
    -webkit-mask-composite: xor;
    mask-composite: exclude;
    animation: cineSpin 1.15s linear infinite;
    filter: drop-shadow(0 0 10px rgba(56, 189, 248, 0.55));
}
.cine-reel-svg {
    width: 44px;
    height: 44px;
    animation: cineSpin 3.4s linear infinite reverse;
}
.cine-wave {
    width: 170px;
    height: 4px;
    margin: 0.35rem auto 0.75rem auto;
    border-radius: 999px;
    background: linear-gradient(90deg, transparent, #38BDF8, #E50914, #F5C518, transparent);
    background-size: 200% 100%;
    animation: waveSlide 1.4s ease-in-out infinite;
}
.cine-buffer-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: -0.01em;
}
.cine-buffer-sub {
    font-size: 0.84rem;
    color: #93C5FD;
    margin: 0.2rem 0 0.85rem 0;
}
.cine-track {
    width: 240px;
    max-width: 82%;
    height: 6px;
    background: rgba(255, 255, 255, 0.08);
    border-radius: 999px;
    margin: 0 auto;
    overflow: hidden;
}
.cine-bar {
    width: 45%;
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #38BDF8, #E50914, #F5C518);
    animation: barSlide 1.05s ease-in-out infinite;
}
.cine-chat-thinking {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid rgba(56, 189, 248, 0.38);
    border-radius: 12px;
    padding: 0.5rem 0.85rem;
    margin: 0.35rem 0;
    font-size: 0.83rem;
    color: #BAE6FD;
}
.cine-dots {
    display: inline-flex;
    gap: 4px;
}
.cine-dots span {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #38BDF8;
    animation: dotBounce 1.0s ease-in-out infinite;
}
.cine-dots span:nth-child(2) { animation-delay: 0.16s; background: #E50914; }
.cine-dots span:nth-child(3) { animation-delay: 0.32s; background: #F5C518; }

/* Movie Card Box Surface (Distinct Cool Slate Steel vs Warm Theatre Background) */
@keyframes blueBackAura {
    0% {
        box-shadow: 0 0 22px 4px rgba(37, 99, 235, 0.56), 0 0 40px 7px rgba(96, 165, 250, 0.32);
    }
    50% {
        box-shadow: 0 0 32px 8px rgba(59, 130, 246, 0.72), 0 0 58px 12px rgba(96, 165, 250, 0.45);
    }
    100% {
        box-shadow: 0 0 22px 4px rgba(37, 99, 235, 0.56), 0 0 40px 7px rgba(96, 165, 250, 0.32);
    }
}
.poster-card-shell {
    position: relative;
    z-index: 5;
    pointer-events: none;
    background: #1B2030;
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 15px;
    overflow: hidden;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.50);
    transition: transform 0.26s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.26s ease;
}
.poster-frame {
    position: relative;
    width: 100%;
    height: 320px;
    overflow: hidden;
    background: #1B2030;
}
.poster-img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: center top;
    display: block;
}
.poster-fallback {
    width: 100%;
    height: 100%;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 1.25rem;
    text-align: center;
}
.poster-overlay-top {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    padding: 0.62rem 3.25rem 0.6rem 0.65rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: linear-gradient(180deg, rgba(8, 11, 18, 0.85) 0%, rgba(8, 11, 18, 0.0) 100%);
}
.poster-overlay-bottom {
    position: absolute;
    bottom: 0;
    left: 0;
    right: 0;
    padding: 1.55rem 0.78rem 0.70rem 0.78rem;
    background: linear-gradient(0deg, #1B2030 0%, rgba(27, 32, 48, 0.90) 48%, rgba(27, 32, 48, 0.0) 100%);
}
.poster-hover-tag {
    position: absolute;
    left: 0.72rem;
    right: 0.72rem;
    bottom: 4.35rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.45rem;
    padding: 0.42rem 0.62rem;
    border-radius: 10px;
    background: rgba(11, 16, 29, 0.90);
    border: 1px solid rgba(96, 165, 250, 0.68);
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.52);
    opacity: 0;
    transform: translateY(8px);
    transition: opacity 0.22s ease, transform 0.22s cubic-bezier(0.22, 1, 0.36, 1);
}
.pht-name {
    font-size: 0.78rem;
    font-weight: 700;
    color: #F8FAFC;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.pht-cta {
    flex-shrink: 0;
    font-size: 0.68rem;
    font-weight: 800;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    color: #FFFFFF;
    background: linear-gradient(135deg, #2563EB, #38BDF8);
    padding: 0.16rem 0.48rem;
    border-radius: 999px;
}
.poster-card-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1.25;
}
.poster-card-meta {
    font-size: 0.75rem;
    color: #D1D5DB;
    margin-top: 0.2rem;
}
.badge-year {
    font-size: 0.72rem;
    font-weight: 600;
    color: #F3F4F6;
    background: rgba(11, 15, 25, 0.80);
    border: 1px solid rgba(255, 255, 255, 0.16);
    padding: 0.16rem 0.5rem;
    border-radius: 999px;
}
.badge-rating {
    font-size: 0.75rem;
    font-weight: 700;
    color: #F5C518;
    background: rgba(11, 15, 25, 0.84);
    border: 1px solid rgba(245, 197, 24, 0.45);
    padding: 0.16rem 0.5rem;
    border-radius: 999px;
}
.badge-match {
    font-size: 0.71rem;
    font-weight: 700;
    color: #34D399;
    background: rgba(11, 15, 25, 0.84);
    border: 1px solid rgba(16, 185, 129, 0.45);
    padding: 0.16rem 0.48rem;
    border-radius: 999px;
    margin-right: 0.25rem;
}
.badge-saved {
    font-size: 0.70rem;
    font-weight: 700;
    color: #FDA4AF;
    background: rgba(136, 19, 55, 0.88);
    border: 1px solid rgba(251, 113, 133, 0.55);
    padding: 0.16rem 0.48rem;
    border-radius: 999px;
    margin-left: 0.25rem;
}

/* Clickable button sits behind .poster-card-shell (z-index: 2 < z-index: 5) so blue glow stays behind the card */
div[data-testid="stElementContainer"]:has(.poster-card-shell),
div[data-testid="stElementContainer"]:has(.poster-card-shell) * {
    pointer-events: none !important;
}
div[data-testid="stElementContainer"]:has(.poster-card-shell) {
    margin-bottom: 0 !important;
    position: relative;
    z-index: 5 !important;
}
div[data-testid="stElementContainer"]:has(.poster-card-shell) + div[data-testid="stElementContainer"] {
    margin-top: -322px !important;
    margin-bottom: 0 !important;
    height: 322px !important;
    width: 100% !important;
    position: relative;
    z-index: 2 !important;
}
div[data-testid="stElementContainer"]:has(.poster-card-shell) + div[data-testid="stElementContainer"] .stButton,
div[data-testid="stElementContainer"]:has(.poster-card-shell) + div[data-testid="stElementContainer"] [data-testid="stTooltipHoverTarget"] {
    width: 100% !important;
}
div[data-testid="stElementContainer"]:has(.poster-card-shell) + div[data-testid="stElementContainer"] button {
    height: 320px !important;
    min-height: 320px !important;
    width: 100% !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 15px !important;
    color: transparent !important;
    box-shadow: none !important;
    padding: 0 !important;
    cursor: pointer !important;
    transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.25s ease !important;
}
div[data-testid="stElementContainer"]:has(.poster-card-shell) + div[data-testid="stElementContainer"] button:hover {
    background: transparent !important;
    border: 1px solid rgba(56, 189, 248, 0.85) !important;
    transform: translateY(-4px) !important;
    animation: blueBackAura 1.6s ease-in-out infinite !important;
}
div[data-testid="stElementContainer"]:has(.poster-card-shell) + div[data-testid="stElementContainer"] button:active {
    background: transparent !important;
    transform: scale(0.985) !important;
    box-shadow: 0 0 36px 10px rgba(59, 130, 246, 0.72) !important;
}
div[data-testid="stElementContainer"]:has(.poster-card-shell) + div[data-testid="stElementContainer"] button:focus {
    outline: none !important;
    box-shadow: 0 0 26px 5px rgba(56, 189, 248, 0.55) !important;
}
div[data-testid="stElementContainer"]:has(.poster-card-shell):has(+ div button:hover) .poster-card-shell {
    transform: translateY(-4px) !important;
    border-color: rgba(56, 189, 248, 0.85) !important;
}
div[data-testid="stElementContainer"]:has(.poster-card-shell):has(+ div button:hover) .poster-hover-tag {
    opacity: 1 !important;
    transform: translateY(0) !important;
}

/* Corner Watchlist Heart Button (Top-Right of Poster Box) */
div[data-testid="stElementContainer"]:has(.poster-card-shell) + div[data-testid="stElementContainer"] + div[data-testid="stElementContainer"] {
    margin-top: -313px !important;
    margin-bottom: 287px !important;
    margin-left: auto !important;
    margin-right: 9px !important;
    width: 34px !important;
    height: 34px !important;
    position: relative;
    z-index: 20 !important;
}
div[data-testid="stElementContainer"]:has(.poster-card-shell) + div[data-testid="stElementContainer"] + div[data-testid="stElementContainer"] .stButton,
div[data-testid="stElementContainer"]:has(.poster-card-shell) + div[data-testid="stElementContainer"] + div[data-testid="stElementContainer"] [data-testid="stTooltipHoverTarget"] {
    width: 34px !important;
    height: 34px !important;
}
div[data-testid="stElementContainer"]:has(.poster-card-shell) + div[data-testid="stElementContainer"] + div[data-testid="stElementContainer"] button {
    width: 34px !important;
    height: 34px !important;
    min-height: 34px !important;
    padding: 0 !important;
    border-radius: 50% !important;
    font-size: 1.02rem !important;
    line-height: 1 !important;
    background: rgba(15, 19, 32, 0.86) !important;
    backdrop-filter: blur(8px) !important;
    color: #E2E8F0 !important;
    border: 1px solid rgba(255, 255, 255, 0.28) !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.45) !important;
    transition: transform 0.2s ease, background 0.2s ease, border-color 0.2s ease, color 0.2s ease !important;
}
div[data-testid="stElementContainer"]:has(.poster-card-shell) + div[data-testid="stElementContainer"] + div[data-testid="stElementContainer"] button:hover {
    transform: scale(1.12) !important;
    background: rgba(225, 29, 72, 0.90) !important;
    border-color: #FDA4AF !important;
    color: #FFFFFF !important;
}
div[data-testid="stElementContainer"]:has(.wl-is-saved) + div[data-testid="stElementContainer"] + div[data-testid="stElementContainer"] button {
    background: linear-gradient(135deg, #E11D48, #BE123C) !important;
    border-color: #FDA4AF !important;
    color: #FFFFFF !important;
}

/* Medium Detail Modal Styling */
.dlg-title {
    font-size: 1.44rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.22;
    margin-bottom: 0.2rem;
}
.dlg-tagline {
    font-size: 0.86rem;
    font-style: italic;
    color: #93C5FD;
    margin-bottom: 0.55rem;
}
.dlg-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-bottom: 0.7rem;
}
.dlg-pill {
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    background: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(96, 165, 250, 0.35);
    color: #DBEAFE;
}
.dlg-pill-gold {
    background: rgba(245, 197, 24, 0.16);
    border: 1px solid rgba(245, 197, 24, 0.45);
    color: #FDE047;
}
.dlg-pill-green {
    background: rgba(16, 185, 129, 0.15);
    border: 1px solid rgba(52, 211, 153, 0.42);
    color: #6EE7B7;
}
.dlg-verdict-box {
    background: linear-gradient(135deg, rgba(16, 26, 48, 0.92), rgba(11, 18, 34, 0.96));
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 12px;
    padding: 0.62rem 0.85rem;
    margin-bottom: 0.65rem;
}
.dlg-verdict-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.79rem;
    font-weight: 700;
    color: #E0F2FE;
    margin-bottom: 0.38rem;
}
.dlg-meter-track {
    width: 100%;
    height: 7px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.08);
    overflow: hidden;
}
.dlg-meter-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #38BDF8 0%, #34D399 55%, #F5C518 100%);
}
.dlg-info-box {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(59, 130, 246, 0.22);
    border-radius: 12px;
    padding: 0.75rem 0.9rem;
    margin-bottom: 0.65rem;
}
.dlg-row {
    font-size: 0.84rem;
    color: #D1D5DB;
    margin-bottom: 0.35rem;
    line-height: 1.4;
}
.dlg-row:last-child { margin-bottom: 0; }
.dlg-row strong { color: #F9FAFB; }
.dlg-story-box {
    background: rgba(19, 26, 42, 0.92);
    border-left: 3px solid #38BDF8;
    border-radius: 0 10px 10px 0;
    padding: 0.65rem 0.85rem;
    font-size: 0.85rem;
    color: #E5E7EB;
    line-height: 1.5;
    margin-bottom: 0.75rem;
}

.info-bar {
    font-size: 0.84rem;
    color: #A5B4FC;
    margin: 0.2rem 0 0.75rem 0;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
}
.search-assist-bar {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.36rem 0.78rem;
    border-radius: 10px;
    background: rgba(30, 41, 59, 0.78);
    border: 1px solid rgba(56, 189, 248, 0.36);
    color: #E0F2FE;
    font-size: 0.83rem;
    margin: 0.1rem 0 0.45rem 0;
}
.search-assist-bar strong {
    color: #38BDF8;
}

/* Floating Round AI Chatbot Button (Bottom-Right Corner) */
@keyframes fabBlueGlow {
    0%, 100% { box-shadow: 0 6px 22px rgba(37, 99, 235, 0.55), 0 0 0 0 rgba(56, 189, 248, 0.45); }
    50% { box-shadow: 0 12px 34px rgba(56, 189, 248, 0.80), 0 0 0 9px rgba(56, 189, 248, 0.0); }
}
div[data-testid="stElementContainer"]:has(.fab-anchor) {
    height: 0 !important;
    min-height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
}
div[data-testid="stElementContainer"]:has(.fab-anchor) + div[data-testid="stElementContainer"] {
    position: fixed !important;
    bottom: 26px !important;
    right: 28px !important;
    width: 62px !important;
    height: 62px !important;
    z-index: 9999 !important;
    margin: 0 !important;
}
div[data-testid="stElementContainer"]:has(.fab-anchor) + div[data-testid="stElementContainer"] .stButton,
div[data-testid="stElementContainer"]:has(.fab-anchor) + div[data-testid="stElementContainer"] [data-testid="stTooltipHoverTarget"] {
    width: 62px !important;
    height: 62px !important;
}
div[data-testid="stElementContainer"]:has(.fab-anchor) + div[data-testid="stElementContainer"] button {
    width: 62px !important;
    height: 62px !important;
    min-height: 62px !important;
    border-radius: 50% !important;
    padding: 0 !important;
    font-size: 1.6rem !important;
    font-weight: 700 !important;
    line-height: 1 !important;
    background: linear-gradient(135deg, #1D4ED8 0%, #0EA5E9 48%, #E50914 100%) !important;
    color: #FFFFFF !important;
    border: 2px solid rgba(186, 230, 253, 0.92) !important;
    cursor: pointer !important;
    animation: fabBlueGlow 2.4s ease-in-out infinite !important;
    transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1) !important;
}
div[data-testid="stElementContainer"]:has(.fab-anchor) + div[data-testid="stElementContainer"] button:hover {
    transform: scale(1.10) rotate(12deg) !important;
}
.chat-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(52, 211, 153, 0.4);
    color: #6EE7B7;
}
</style>
"""

GENRE_GRADIENTS = {
    "Action": "linear-gradient(135deg, #6B1D1D 0%, #171E2E 100%)",
    "Sci-Fi": "linear-gradient(135deg, #115E59 0%, #171E2E 100%)",
    "Drama": "linear-gradient(135deg, #43226E 0%, #171E2E 100%)",
    "Comedy": "linear-gradient(135deg, #854D0E 0%, #171E2E 100%)",
    "Thriller": "linear-gradient(135deg, #334155 0%, #0F172A 100%)",
    "Horror": "linear-gradient(135deg, #450A0A 0%, #0F172A 100%)",
    "Romance": "linear-gradient(135deg, #831843 0%, #171E2E 100%)",
    "Animation": "linear-gradient(135deg, #1E40AF 0%, #1E1B4B 100%)",
    "Documentary": "linear-gradient(135deg, #065F46 0%, #171E2E 100%)",
}
DEFAULT_GRADIENT = "linear-gradient(135deg, #7F1D1D 0%, #171E2E 100%)"


BRAND_LOGO_SVG = """
<svg width="38" height="38" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;">
  <defs>
    <linearGradient id="cfL1" x1="12" y1="12" x2="54" y2="52" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#38BDF8"/>
      <stop offset="55%" stop-color="#E50914"/>
      <stop offset="100%" stop-color="#F5C518"/>
    </linearGradient>
  </defs>
  <rect width="64" height="64" rx="16" fill="#0F172A"/>
  <rect x="3" y="3" width="58" height="58" rx="14" stroke="url(#cfL1)" stroke-width="2.5"/>
  <circle cx="17" cy="21" r="2.3" fill="#38BDF8"/>
  <circle cx="17" cy="32" r="2.3" fill="#F5C518"/>
  <circle cx="17" cy="43" r="2.3" fill="#E50914"/>
  <path d="M25 19.5L47.5 32L25 44.5V19.5Z" fill="#E50914"/>
  <path d="M25 19.5L47.5 32L32 32L25 19.5Z" fill="#38BDF8" opacity="0.9"/>
</svg>
"""

_SVG_PATHS = {
    "star": '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/>',
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "film": '<rect x="2" y="2" width="20" height="20" rx="2.5"/><line x1="7" y1="2" x2="7" y2="22"/><line x1="17" y1="2" x2="17" y2="22"/><line x1="2" y1="12" x2="22" y2="12"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "tag": '<path d="M12 2H2v10l9.29 9.29c.94.94 2.48.94 3.42 0l6.58-6.58c.94-.94.94-2.48 0-3.42L12 2Z"/><path d="M7 7h.01"/>',
    "globe": '<circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>',
    "lang": '<path d="m5 8 6 6"/><path d="m4 14 6-6 2-3"/><path d="M2 5h12"/><path d="M7 2h1"/><path d="m22 22-5-10-5 10"/><path d="M14 18h6"/>',
    "calendar": '<rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/>',
    "clapper": '<path d="M20.2 6 3 11l-.9-2.4c-.3-1.1.3-2.2 1.3-2.5l13.5-4c1.1-.3 2.2.3 2.5 1.3Z"/><path d="m6.2 5.3 3.1 3.9"/><path d="m12.4 3.4 3.1 4"/><path d="M3 11h18v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z"/>',
    "pen": '<path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/>',
    "cast": '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    "cash": '<line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/>',
    "book": '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>',
    "sparkle": '<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/>',
}


def _svg(name: str, color: str = "#38BDF8", size: int = 14) -> str:
    body = _SVG_PATHS.get(name, _SVG_PATHS["sparkle"])
    return (
        f'<span class="cine-svg-icon"><svg width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
        f"{body}</svg></span>"
    )


def _clean_html(markup: str) -> str:
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def render_buffer_animation(placeholder: st.delta_generator.DeltaGenerator, title: str, subtitle: str) -> None:
    placeholder.markdown(
        _clean_html(
            f"""
            <div class="cine-buffer-box">
                <div class="cine-prism-wrap">
                    <div class="cine-conic-halo"></div>
                    <svg class="cine-reel-svg" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <circle cx="32" cy="32" r="24" stroke="#38BDF8" stroke-width="2.5" stroke-dasharray="10 6"/>
                        <circle cx="32" cy="18" r="4.5" fill="#E50914"/>
                        <circle cx="32" cy="46" r="4.5" fill="#38BDF8"/>
                        <circle cx="18" cy="32" r="4.5" fill="#F5C518"/>
                        <circle cx="46" cy="32" r="4.5" fill="#60A5FA"/>
                        <circle cx="32" cy="32" r="5" fill="#FFFFFF"/>
                    </svg>
                </div>
                <div class="cine-wave"></div>
                <div class="cine-buffer-title">{html.escape(title)}</div>
                <div class="cine-buffer-sub">{html.escape(subtitle)}</div>
                <div class="cine-track"><div class="cine-bar"></div></div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_chat_thinking(placeholder: st.delta_generator.DeltaGenerator, label: str = "Searching movies & series...") -> None:
    placeholder.markdown(
        _clean_html(
            f"""
            <div class="cine-chat-thinking">
                <div class="cine-dots"><span></span><span></span><span></span></div>
                <span>{html.escape(label)}</span>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def trigger_buffer(title: str, subtitle: str, duration: float = 0.45) -> None:
    holder = st.empty()
    render_buffer_animation(holder, title, subtitle)
    time.sleep(duration)
    holder.empty()


@st.cache_resource(show_spinner=False)
def get_core_resources() -> tuple[pd.DataFrame, dict]:
    return load_core_data()


@st.cache_resource(show_spinner=False)
def get_search_resources() -> tuple[pd.DataFrame, dict]:
    search_meta = load_search_data()
    fuzzy_idx = load_or_build_fuzzy_index(None)
    return search_meta, fuzzy_idx


@st.cache_resource(show_spinner=False)
def get_tfidf_resources() -> tuple[object, object]:
    return load_tfidf_only()


@st.cache_resource(show_spinner=False)
def get_full_catalog_resources() -> tuple[pd.DataFrame, dict, object, object]:
    df_full, meta = load_and_prepare_data()
    vec, mat = get_tfidf_resources()
    return df_full, meta, vec, mat


@st.cache_resource(show_spinner=False)
def get_chat_resources() -> tuple[pd.DataFrame, object, object, object]:
    df_full, _, vec, mat = get_full_catalog_resources()
    chat_index = build_chat_search_index(df_full, mat)
    return df_full, vec, mat, chat_index


@st.cache_resource(show_spinner=False)
def get_fuzzy_resources() -> dict:
    _, fuzzy_idx = get_search_resources()
    return fuzzy_idx


def _clear_all_resource_caches() -> None:
    get_core_resources.clear()
    get_search_resources.clear()
    get_tfidf_resources.clear()
    get_full_catalog_resources.clear()
    get_chat_resources.clear()
    get_fuzzy_resources.clear()


def _find_seed_title_matches(
    df_core: pd.DataFrame,
    search_meta: pd.DataFrame,
    raw_query: str,
    fuzzy_idx: dict,
    limit: int = 30,
) -> tuple[pd.DataFrame, dict]:
    """Sub-50ms prefix-first and autocorrect title matcher for Similar Titles seed lookup."""
    q_info = resolve_search_query(raw_query, fuzzy_idx)
    eff = q_info["effective_query"]
    if not eff:
        return df_core.iloc[0:0], q_info

    titles_norm = search_meta["title_norm"]
    if len(eff) == 1:
        hit_mask = titles_norm.str.startswith(eff)
        matched = df_core.loc[hit_mask].sort_values("imdb_votes", ascending=False).head(limit)
        return matched, q_info

    starts = titles_norm.str.startswith(eff)
    word_starts = (" " + titles_norm).str.contains(" " + eff, regex=False)
    if q_info.get("is_prefix_mode") and len(eff.replace(" ", "")) <= 3:
        hit_mask = starts | word_starts
        if not hit_mask.any():
            hit_mask = titles_norm.str.contains(eff, regex=False)
        tier = starts.astype("int8") * 2 + word_starts.astype("int8")
    else:
        contains = titles_norm.str.contains(eff, regex=False)
        hit_mask = starts | word_starts | contains
        tier = starts.astype("int8") * 3 + word_starts.astype("int8") * 2 + contains.astype("int8")

    if not hit_mask.any():
        return df_core.iloc[0:0], q_info

    matched = df_core.loc[hit_mask].copy()
    matched["_tier"] = tier.loc[hit_mask]
    matched = matched.sort_values(["_tier", "imdb_votes"], ascending=[False, False]).drop(columns=["_tier"]).head(limit)
    return matched, q_info


def _poster_gradient(genres_str: str) -> str:
    primary = genres_str.split(",")[0].strip() if genres_str else ""
    return GENRE_GRADIENTS.get(primary, DEFAULT_GRADIENT)


def _format_year_span(row: pd.Series) -> str:
    start_y = f"{int(row['year'])}" if pd.notna(row["year"]) else "N/A"
    if pd.notna(row.get("end_year")) and int(row["end_year"]) > 0:
        return f"{start_y}–{int(row['end_year'])}"
    return start_y


def _format_money(amount: int) -> str:
    if amount >= 1_000_000_000:
        return f"${amount / 1_000_000_000:.2f}B"
    if amount >= 1_000_000:
        return f"${amount / 1_000_000:.1f}M"
    if amount >= 1_000:
        return f"${amount / 1_000:.0f}K"
    return f"${amount:,}"


def _parse_year_choice(choice: str, year_min: int, year_max: int) -> tuple[int, int]:
    era_map = {
        "All Years": (year_min, year_max),
        "2010 – 2019": (2010, 2019),
        "2000 – 2009": (2000, 2009),
        "1990 – 1999": (1990, 1999),
        "1980 – 1989": (1980, 1989),
        "1950 – 1979": (1950, 1979),
    }
    if choice in era_map:
        return era_map[choice]
    if choice.startswith("2020 – "):
        end_y = int(choice.split("–")[1].strip())
        return (2020, min(end_y, year_max))
    yr = int(choice)
    return (yr, yr)


def _toggle_watchlist_cb(tt_id: str, title_str: str) -> None:
    saved_now, updated_ids = toggle_watchlist_item(tt_id)
    st.session_state["watchlist_ids"] = updated_ids
    st.session_state["wl_toast"] = (
        f"Saved '{title_str}' to Watchlist!" if saved_now else f"Removed '{title_str}' from Watchlist."
    )


@st.dialog("Movie & Series Details", width="medium")
def show_movie_detail_dialog(df: pd.DataFrame, idx: int, meta_info: dict) -> None:
    """Medium-sized, richly formatted detail modal opened when clicking any poster."""
    base_row = df.loc[idx]
    row = fetch_single_title_details(str(base_row["imdb_id"]), base_row)
    poster_url = meta_info.get("poster", "")
    stars_api = meta_info.get("stars", "")
    year_span = meta_info.get("span") or _format_year_span(row)
    rating_str = f"{row['imdb_rating']:.1f} / 10" if pd.notna(row["imdb_rating"]) else "N/A"
    votes_str = f"{int(row['imdb_votes']):,} votes"

    overview = shorten_story(row.get("overview", ""), max_chars=225)
    country_str = str(row.get("countries_list", "Unknown")).strip()
    language_str = str(row.get("languages", "")).strip()
    directors_str = str(row.get("directors", "")).strip()
    writers_str = str(row.get("writers", "")).strip()
    cast_str = str(row.get("cast", "")).strip() or stars_api
    tagline_str = str(row.get("tagline", "")).strip()
    release_date_str = str(row.get("release_date", "")).strip()
    imdb_url = str(row.get("url") or f"https://www.imdb.com/title/{row['imdb_id']}/")

    if not overview or country_str == "Unknown":
        live_extra = fetch_extra_details_live(
            str(row["imdb_id"]), str(row["title"]), str(row.get("year", "")), str(row["content_type"])
        )
        if not overview and live_extra["summary"]:
            overview = shorten_story(live_extra["summary"], max_chars=225)
        if country_str == "Unknown" and live_extra["country"]:
            country_str = live_extra["country"]
        if not language_str and live_extra["language"]:
            language_str = live_extra["language"]
        if not directors_str and live_extra["network"]:
            directors_str = live_extra["network"]

    rt_val_raw = row.get("runtime_minutes")
    runtime_pill = (
        f'<span class="dlg-pill">{_svg("clock", "#38BDF8", 13)} {int(rt_val_raw)} min</span>'
        if pd.notna(rt_val_raw) and int(rt_val_raw) > 0
        else ""
    )
    orig_title_val = str(row.get("original_title") or "").strip()
    tagline_html = f'<div class="dlg-tagline">“{html.escape(tagline_str)}”</div>' if tagline_str else ""
    orig_html = (
        f'<div class="dlg-row"><strong>Original Title:</strong> {html.escape(orig_title_val)}</div>'
        if orig_title_val and orig_title_val != str(row["title"]).strip()
        else ""
    )

    col_poster, col_info = st.columns([0.85, 1.45], gap="medium")
    with col_poster:
        if poster_url:
            st.image(poster_url, width="stretch")
        else:
            grad = _poster_gradient(str(row["genres_list"]))
            st.markdown(
                _clean_html(
                    f"""
                    <div style="background:{grad}; border-radius:12px; height:300px; display:flex;
                                align-items:center; justify-content:center; padding:1.2rem; text-align:center;">
                        <div>
                            <div>{_svg("film", "#38BDF8", 38)}</div>
                            <div style="font-weight:700; font-size:1rem; color:#FFF; margin-top:0.55rem;">
                                {html.escape(str(row["title"]))}
                            </div>
                        </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
        if imdb_url:
            st.link_button("↗ Open on IMDb", imdb_url, width="stretch")

        yr_clean = str(int(row["year"])) if pd.notna(row["year"]) else ""
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_tr = pool.submit(
                fetch_trailer_for_title,
                str(row["imdb_id"]),
                str(row["title"]),
                yr_clean,
                str(row["content_type"]),
            )
            f_ep = pool.submit(
                fetch_series_episode_info,
                str(row["imdb_id"]),
                str(row["title"]),
                str(row["content_type"]),
            )
            trailer_info = f_tr.result()
            ep_info = f_ep.result()
        st.link_button("▶ Watch on YouTube", trailer_info["yt_url"], width="stretch")
        ott_q = urllib.parse.quote_plus(f"where to watch {row['title']} {yr_clean} streaming ott")
        st.link_button("◎ Find Streaming / OTT", f"https://www.google.com/search?q={ott_q}", width="stretch")

    with col_info:
        rt_val_check = row.get("runtime_minutes")
        rt_mins = int(rt_val_check) if pd.notna(rt_val_check) and int(rt_val_check) > 0 else 0
        if rt_mins >= 60:
            rt_disp = f"{rt_mins // 60}h {rt_mins % 60}m ({rt_mins} min)"
        elif rt_mins > 0:
            rt_disp = f"{rt_mins} min"
        else:
            rt_disp = ""
        runtime_pill = (
            f'<span class="dlg-pill">{_svg("clock", "#38BDF8", 13)} {rt_disp}</span>'
            if rt_disp
            else ""
        )
        decade_pill = (
            f'<span class="dlg-pill">{_svg("calendar", "#A5B4FC", 13)} {(int(row["year"]) // 10) * 10}s</span>'
            if pd.notna(row["year"])
            else ""
        )
        ep_cnt = int(ep_info.get("episodes") or 0)
        sea_cnt = int(ep_info.get("seasons") or 0)
        ep_status = str(ep_info.get("status") or "").strip()
        ep_breakdown = str(ep_info.get("breakdown") or "").strip()
        if row["content_type"] == "TV Series" and ep_cnt > 0:
            ep_lbl = f"{ep_cnt} Episodes" + (f" • {sea_cnt} Seasons" if sea_cnt > 0 else "")
            episodes_pill = f'<span class="dlg-pill">{_svg("film", "#38BDF8", 13)} {ep_lbl}</span>'
        else:
            episodes_pill = ""

        # Audience Verdict & Popularity Tier Meter
        rat_val = float(row["imdb_rating"]) if pd.notna(row["imdb_rating"]) else 0.0
        votes_val = int(row["imdb_votes"] or 0)
        if rat_val >= 8.5:
            verdict_lbl = "✦ Masterpiece"
        elif rat_val >= 7.5:
            verdict_lbl = "◈ Acclaimed Hit"
        elif rat_val >= 6.5:
            verdict_lbl = "• Crowd Favorite"
        elif rat_val > 0:
            verdict_lbl = "• Mixed / Cult"
        else:
            verdict_lbl = "✦ Upcoming / Unrated"

        if votes_val >= 500_000:
            pop_tier = "Global Blockbuster"
        elif votes_val >= 100_000:
            pop_tier = "Major Hit"
        elif votes_val >= 10_000:
            pop_tier = "Popular Pick"
        else:
            pop_tier = "Indie / Rising"
        meter_pct = int(min(100, max(12, rat_val * 10))) if rat_val > 0 else 45

        st.markdown(
            _clean_html(
                f"""
                <div class="dlg-title">{html.escape(str(row['title']))} ({html.escape(str(year_span))})</div>
                {tagline_html}
                <div class="dlg-pills">
                    <span class="dlg-pill dlg-pill-gold">{_svg("star", "#FACC15", 13)} {rating_str}</span>
                    <span class="dlg-pill">{_svg("users", "#38BDF8", 13)} {votes_str}</span>
                    <span class="dlg-pill">{_svg("film", "#38BDF8", 13)} {html.escape(str(row['format_label']))}</span>
                    <span class="dlg-pill dlg-pill-green">{pop_tier}</span>
                    {episodes_pill}
                    {runtime_pill}
                    {decade_pill}
                </div>
                <div class="dlg-verdict-box">
                    <div class="dlg-verdict-top">
                        <span>Audience Verdict: {verdict_lbl}</span>
                        <span>{int(rat_val * 10)}% Quality Index</span>
                    </div>
                    <div class="dlg-meter-track">
                        <div class="dlg-meter-fill" style="width:{meter_pct}%;"></div>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        dir_label = "Network / Studio" if row["content_type"] == "TV Series" else "Director(s)"
        budget_val = int(row.get("budget", 0) or 0)
        rev_val = int(row.get("revenue", 0) or 0)
        fin_parts = []
        if budget_val > 0:
            fin_parts.append(f"Budget: {_format_money(budget_val)}")
        if rev_val > 0:
            fin_parts.append(f"Box Office: {_format_money(rev_val)}")

        ep_detail_str = ""
        if row["content_type"] == "TV Series" and ep_cnt > 0:
            ep_detail_str = f"{ep_cnt} Episodes"
            if sea_cnt > 0:
                ep_detail_str += f" across {sea_cnt} Season{'s' if sea_cnt > 1 else ''}"
            if ep_breakdown:
                ep_detail_str += f" ({ep_breakdown})"
            if ep_status:
                ep_detail_str += f" — {ep_status}"

        info_rows = [
            orig_html,
            f'<div class="dlg-row">{_svg("tag")} <strong>Genres:</strong> {html.escape(str(row["genres_list"]))}</div>',
            f'<div class="dlg-row">{_svg("film")} <strong>Episodes:</strong> {html.escape(ep_detail_str)}</div>' if ep_detail_str else "",
            f'<div class="dlg-row">{_svg("globe")} <strong>Country:</strong> {html.escape(country_str)}</div>',
            f'<div class="dlg-row">{_svg("lang")} <strong>Language:</strong> {html.escape(language_str)}</div>' if language_str else "",
            f'<div class="dlg-row">{_svg("calendar")} <strong>Release Date:</strong> {html.escape(release_date_str)}</div>' if release_date_str else "",
            f'<div class="dlg-row">{_svg("clapper")} <strong>{dir_label}:</strong> {html.escape(directors_str)}</div>' if directors_str else "",
            f'<div class="dlg-row">{_svg("pen")} <strong>Writers:</strong> {html.escape(writers_str)}</div>' if writers_str else "",
            f'<div class="dlg-row">{_svg("cast")} <strong>Top Cast:</strong> {html.escape(cast_str)}</div>' if cast_str else "",
            f'<div class="dlg-row">{_svg("cash")} <strong>Financials:</strong> {html.escape(" | ".join(fin_parts))}</div>' if fin_parts else "",
        ]
        st.markdown(
            _clean_html(f'<div class="dlg-info-box">{"".join(r for r in info_rows if r)}</div>'),
            unsafe_allow_html=True,
        )

        if overview:
            st.markdown(
                _clean_html(
                    f'<div class="dlg-story-box">{_svg("book")} <strong>Storyline:</strong><br/>{html.escape(overview)}</div>'
                ),
                unsafe_allow_html=True,
            )

    if trailer_info.get("video_url"):
        with st.expander("▶ Watch Official Trailer", expanded=False):
            st.video(trailer_info["video_url"])

    if st.button("Find Similar Movies & Series", type="primary", width="stretch", key=f"dlg_sim_{idx}"):
        st.session_state["seed_idx"] = int(idx)
        st.session_state["mode"] = "Similar Titles"
        st.session_state["animate_next"] = (
            "Finding Similar Titles",
            f"Matching movies & series like {row['title']}...",
        )
        st.rerun()


def _close_chat_dialog() -> None:
    st.session_state["chat_open"] = False


@st.dialog("CineFlix Movie Guide", width="medium", on_dismiss=_close_chat_dialog)
def show_chatbot_dialog() -> None:
    """Fast Groq-powered Movie & Series concierge (lazy-loads chat index on open)."""
    df, tfidf_vec, tfidf_matrix, chat_index = get_chat_resources()
    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Hey! Koi bhi **movie ya web series** ke baare mein poochho — release dates, cast, "
                    "episodes/seasons, OTT availability, ya fresh recommendations."
                ),
            }
        ]

    active_key = resolve_api_key(st.session_state.get("user_groq_key", ""))
    c_stat, c_clr = st.columns([2.2, 1], vertical_alignment="center")
    with c_stat:
        if active_key:
            st.markdown(
                '<span class="chat-status-pill">● Live Catalog &amp; Web Search</span>',
                unsafe_allow_html=True,
            )
        else:
            st.warning("Enter your Groq / Grok API key below to chat.")
    with c_clr:
        if st.button("↺ Clear Chat", width="stretch", key="chat_clear_btn"):
            st.session_state["chat_messages"] = st.session_state["chat_messages"][:1]
            st.session_state.pop("chat_matched_rows", None)

    with st.expander("⌘ API Key Settings", expanded=not bool(active_key)):
        entered_key = st.text_input(
            "Groq / xAI API Key",
            value=st.session_state.get("user_groq_key", ""),
            type="password",
            placeholder="Paste key (gsk_... or xai-...)",
            key="chat_key_input",
        )
        if entered_key != st.session_state.get("user_groq_key", ""):
            st.session_state["user_groq_key"] = entered_key
            active_key = resolve_api_key(entered_key)

    # Quick starter question chips
    q1, q2, q3 = st.columns(3)
    starter = ""
    with q1:
        if st.button("Upcoming 2026–2027", width="stretch", key="qp_up"):
            starter = "Which big upcoming movies are coming in 2026 and 2027?"
    with q2:
        if st.button("Avengers & Dune Dates", width="stretch", key="qp_dates"):
            starter = "Avengers Doomsday aur Dune Part Three ki release date kya hai?"
    with q3:
        if st.button("Upcoming Indian Movies", width="stretch", key="qp_ind"):
            starter = "Upcoming Indian movies 2026-2027 kon si hai?"

    # Placeholders created BEFORE input processing so messages update in-place with ZERO rerun kickout
    chat_box = st.container(height=315)
    status_slot = st.empty()
    posters_slot = st.container()

    with st.form("chat_ask_form", clear_on_submit=True, border=False):
        c_txt, c_send = st.columns([4, 1])
        with c_txt:
            user_prompt = st.text_input(
                "Message",
                placeholder="Ask about movies, series, upcoming dates, cast...",
                label_visibility="collapsed",
            )
        with c_send:
            sent = st.form_submit_button("Send", type="primary", width="stretch")

    final_q = starter or (user_prompt.strip() if sent else "")
    if final_q:
        st.session_state["chat_messages"].append({"role": "user", "content": final_q})
        sync_cmd_re = re.compile(
            r"\b(auto\s*(?:add|update|sync)|sync\s+(?:new|latest|movies|dataset)|"
            r"add\s+new\s+movies|new\s+movies\s+add|update\s+(?:new\s+)?movies|nayi\s+movies)\b",
            re.IGNORECASE,
        )
        if sync_cmd_re.search(final_q):
            render_chat_thinking(status_slot, "AI is discovering, IMDb-verifying & adding new movies...")
            try:
                sync_res = sync_new_movies_and_series(
                    api_key=active_key,
                    df_existing=df,
                    tfidf_vec=tfidf_vec,
                    tfidf_matrix=tfidf_matrix,
                )
                added_cnt = int(sync_res.get("last_added_count") or 0)
                added_titles = sync_res.get("last_added_titles") or []
                added_ids = sync_res.get("last_added_ids") or []
                if added_cnt > 0:
                    _clear_all_resource_caches()
                    st.session_state["loaded_sync_id"] = int(sync_res.get("sync_id") or 0)
                    df_fresh, _, _, _ = get_chat_resources()
                    m_rows = df_fresh[df_fresh["imdb_id"].isin(added_ids)].head(4)
                    bullets = "\n".join(f"- **{t}**" for t in added_titles)
                    reply = f"Auto-Sync complete! Added **{added_cnt}** new IMDb-verified Movies & TV Series to `cineflix_movies_series.csv`:\n{bullets}"
                else:
                    m_rows = df.iloc[0:0]
                    reply = f"{sync_res.get('message', 'Dataset is already up to date.')} (Checked {sync_res.get('checked_candidates', 0)} live + AI candidates)."
                st.session_state["chat_messages"].append({"role": "assistant", "content": reply})
                st.session_state["chat_matched_rows"] = m_rows
            except Exception as exc:
                st.session_state["chat_messages"].append({"role": "assistant", "content": f"Sync error: {exc}"})
            finally:
                status_slot.empty()
        else:
            render_chat_thinking(status_slot, "Searching 1M+ catalog & live internet for a GPT-style answer...")
            try:
                reply, m_rows = ask_cineflix_bot(
                    df,
                    tfidf_vec,
                    tfidf_matrix,
                    user_message=final_q,
                    chat_history=st.session_state["chat_messages"][:-1],
                    api_key=active_key,
                    chat_index=chat_index,
                    use_web_search=True,
                )
                st.session_state["chat_messages"].append({"role": "assistant", "content": reply})
                st.session_state["chat_matched_rows"] = m_rows
            except Exception as exc:
                st.session_state["chat_messages"].append(
                    {"role": "assistant", "content": f"Error: {exc}"}
                )
            finally:
                status_slot.empty()

    with chat_box:
        bot_avatar = str(ICON_PATH) if ICON_PATH.exists() else ":material/auto_awesome:"
        for msg in st.session_state["chat_messages"]:
            av = bot_avatar if msg["role"] == "assistant" else ":material/person:"
            with st.chat_message(msg["role"], avatar=av):
                st.markdown(msg["content"])

    matched_df = st.session_state.get("chat_matched_rows")
    if isinstance(matched_df, pd.DataFrame) and not matched_df.empty:
        with posters_slot:
            with st.expander("▤ Matched Upcoming / Catalog Posters", expanded=False):
                p_meta = fetch_posters_for_rows(matched_df.head(4))
                m_cols = st.columns(min(4, len(matched_df)))
                for m_col, (m_idx, m_row) in zip(m_cols, matched_df.head(4).iterrows()):
                    with m_col:
                        p_url = p_meta.get(int(m_idx), {}).get("poster", "")
                        if p_url:
                            st.image(p_url, width="stretch")
                        yr_lbl = int(m_row["year"]) if pd.notna(m_row["year"]) else "TBA"
                        st.caption(f"**{m_row['title']}** ({yr_lbl})")
                        tr_q = f"{m_row['title']} {yr_lbl if yr_lbl != 'TBA' else ''} official trailer".strip()
                        st.link_button(
                            "▶ Trailer",
                            f"https://www.youtube.com/results?search_query={tr_q.replace(' ', '+')}",
                            width="stretch",
                        )


def render_movie_card(
    df: pd.DataFrame,
    row: pd.Series,
    idx: int,
    key_prefix: str,
    meta_info: dict,
    show_match: bool = False,
) -> None:
    title = html.escape(str(row["title"]))
    year_val = f"{int(row['year'])}" if pd.notna(row["year"]) else "N/A"
    genres_disp = html.escape(" • ".join([g.strip() for g in str(row["genres_list"]).split(",") if g.strip()][:2]))
    country_raw = str(row.get("countries_list", "Unknown")).split(",")[0].strip()
    sub_right = country_raw if country_raw and country_raw != "Unknown" else str(row["format_label"])
    ep_card_info = meta_info.get("ep_info") or {}
    ep_card_cnt = int(ep_card_info.get("episodes") or 0)
    if row["content_type"] == "TV Series" and ep_card_cnt > 0:
        sub_disp = html.escape(f"{genres_disp} • {ep_card_cnt} Eps • {sub_right}")
    else:
        sub_disp = html.escape(f"{genres_disp} • {sub_right}")

    rating = row["imdb_rating"]
    rating_badge = f"★ {rating:.1f}" if pd.notna(rating) else "★ N/A"

    match_html = ""
    if show_match and pd.notna(row.get("match_pct")) and float(row["match_pct"]) > 0:
        match_html = f'<span class="badge-match">{float(row["match_pct"]):.0f}%</span>'

    poster_url = meta_info.get("poster", "")
    gradient = _poster_gradient(str(row["genres_list"]))
    if poster_url:
        media_block = f'<img class="poster-img" src="{html.escape(poster_url)}" alt="{title}" loading="lazy" />'
    else:
        media_block = (
            f'<div class="poster-fallback" style="background: {gradient};">'
            f'<div>{_svg("film", "#38BDF8", 34)}</div>'
            f'<div style="font-weight:700; color:#E5E7EB; margin-top:0.45rem;">{title}</div>'
            f'</div>'
        )

    is_saved_card = bool(meta_info.get("is_saved"))
    saved_cls = " wl-is-saved" if is_saved_card else ""
    tt_id_card = str(row.get("imdb_id", "")).strip()

    st.markdown(
        _clean_html(
            f"""
            <div class="poster-card-shell{saved_cls}">
                <div class="poster-frame">
                    {media_block}
                    <div class="poster-overlay-top">
                        <span class="badge-year">{year_val}</span>
                        <div>{match_html}<span class="badge-rating">{rating_badge}</span></div>
                    </div>
                    <div class="poster-hover-tag">
                        <span class="pht-name">{title}</span>
                        <span class="pht-cta">Click</span>
                    </div>
                    <div class="poster-overlay-bottom">
                        <div class="poster-card-title">{title}</div>
                        <div class="poster-card-meta">{sub_disp}</div>
                    </div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    if st.button(
        "Open Details",
        key=f"{key_prefix}_poster_{idx}",
        width="stretch",
    ):
        st.session_state["chat_open"] = False
        show_movie_detail_dialog(df, int(idx), meta_info)

    st.button(
        "♥" if is_saved_card else "♡",
        key=f"{key_prefix}_wl_{idx}",
        help="Remove from Watchlist" if is_saved_card else "Save to Watchlist",
        on_click=_toggle_watchlist_cb,
        args=(tt_id_card, str(row["title"])),
    )


def _step_page(page_key: str, delta: int, max_pages: int) -> None:
    cur = int(st.session_state.get(page_key, 1))
    st.session_state[page_key] = max(1, min(max_pages, cur + delta))


def _expand_per_page(per_page_key: str, page_key: str, delta: int = 12, max_items: int = 60) -> None:
    cur = int(st.session_state.get(per_page_key, 12))
    st.session_state[per_page_key] = min(max_items, cur + delta)
    st.session_state[page_key] = 1


def render_movie_slider_bar(
    total_count: int,
    per_page: int,
    page_key: str,
    per_page_key: str,
    key_prefix: str,
) -> None:
    """Render Prev/Next buttons, page slider, and +12 More button below poster grid."""
    if total_count <= 0:
        return
    max_pages = max(1, (total_count + per_page - 1) // per_page)
    slider_max = min(max_pages, 100)
    cur_page = max(1, min(max_pages, int(st.session_state.get(page_key, 1))))
    start_n = (cur_page - 1) * per_page + 1
    end_n = min(total_count, cur_page * per_page)

    st.markdown("<div style='margin-top:0.6rem;'></div>", unsafe_allow_html=True)
    c_prev, c_slide, c_next, c_more = st.columns([0.9, 2.5, 0.9, 1.15], vertical_alignment="center")
    with c_prev:
        st.button(
            "◀ Prev",
            key=f"{key_prefix}_prev_btn",
            disabled=cur_page <= 1,
            on_click=_step_page,
            args=(page_key, -1, max_pages),
            width="stretch",
        )
    with c_slide:
        if slider_max > 1:
            st.session_state[page_key] = min(cur_page, slider_max)
            st.slider(
                f"Slide Movies ({start_n}–{end_n} of {total_count:,})",
                min_value=1,
                max_value=slider_max,
                step=1,
                key=page_key,
            )
        else:
            st.caption(f"Showing all {total_count:,} matching titles")
    with c_next:
        st.button(
            "Next ▶",
            key=f"{key_prefix}_next_btn",
            disabled=cur_page >= max_pages,
            on_click=_step_page,
            args=(page_key, 1, max_pages),
            width="stretch",
        )
    with c_more:
        st.button(
            "+12 More",
            key=f"{key_prefix}_more_btn",
            disabled=per_page >= 60 or end_n >= total_count,
            on_click=_expand_per_page,
            args=(per_page_key, page_key, 12, 60),
            type="primary",
            width="stretch",
        )


def render_grid(df: pd.DataFrame, recs: pd.DataFrame, key_prefix: str, show_match: bool = False) -> None:
    if recs.empty:
        st.warning("No movies or series match your selected filters. Try adjusting Category, Year, Country, or Type.")
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_p = pool.submit(fetch_posters_for_rows, recs)
        f_e = pool.submit(fetch_series_episodes_for_rows, recs)
        posters_meta = f_p.result()
        ep_meta = f_e.result()
    records = list(recs.iterrows())
    wl_set = set(st.session_state.get("watchlist_ids") or load_watchlist())
    for start in range(0, len(records), 4):
        cols = st.columns(4, gap="medium")
        for offset, (idx, row) in enumerate(records[start : start + 4]):
            with cols[offset]:
                card_meta = dict(posters_meta.get(int(idx), {"poster": "", "stars": "", "span": ""}))
                card_meta["ep_info"] = ep_meta.get(int(idx), {})
                card_meta["is_saved"] = str(row.get("imdb_id", "")).strip() in wl_set
                render_movie_card(
                    df,
                    row,
                    idx,
                    key_prefix=key_prefix,
                    meta_info=card_meta,
                    show_match=show_match,
                )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    sync_state = get_sync_state()
    cur_sync_id = int(sync_state.get("sync_id") or 0)
    if (
        "loaded_sync_id" in st.session_state
        and st.session_state["loaded_sync_id"] != cur_sync_id
    ):
        _clear_all_resource_caches()

    if "engine_ready" not in st.session_state:
        boot = st.empty()
        render_buffer_animation(
            boot,
            "Loading CineFlix...",
            "Opening lean high-speed cinema catalog",
        )
        df, meta = get_core_resources()
        boot.empty()
        st.session_state["engine_ready"] = True
    else:
        df, meta = get_core_resources()

    st.session_state["loaded_sync_id"] = cur_sync_id

    if st.session_state.get("sync_notice"):
        st.toast(str(st.session_state.pop("sync_notice")))
    if st.session_state.get("wl_toast"):
        st.toast(str(st.session_state.pop("wl_toast")))

    if "watchlist_ids" not in st.session_state:
        st.session_state["watchlist_ids"] = load_watchlist()
    if "mode" not in st.session_state:
        st.session_state["mode"] = "Explore"
    if st.session_state.get("mode") in ("✦ Recommend", "❖ Similar Titles"):
        st.session_state["mode"] = "Explore" if st.session_state["mode"] == "✦ Recommend" else "Similar Titles"
    if "search_text" not in st.session_state:
        st.session_state["search_text"] = ""
    if "seed_idx" not in st.session_state:
        match = df[df["title"].str.lower() == "inception"].sort_values("imdb_votes", ascending=False)
        st.session_state["seed_idx"] = int(match.index[0]) if not match.empty else int(df["imdb_votes"].idxmax())

    # Top Header + Mode Switcher
    col_brand, col_mode = st.columns([1.45, 1], vertical_alignment="center")
    with col_brand:
        st.markdown(
            _clean_html(
                f"""
                <div class="cine-nav">
                    <div>
                        <div class="cine-brand">{BRAND_LOGO_SVG}<span>Cine<span style="color:#E50914;">Flix</span></span></div>
                        <div class="cine-tagline">{meta['total_titles']:,} Movies &amp; TV Series • {len(meta['genres'])} Categories • {len(meta.get('countries', []))} Countries — Click any poster for details</div>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
    with col_mode:
        mode = st.radio(
            "View",
            options=["Explore", "Similar Titles", "Watchlist"],
            horizontal=True,
            label_visibility="collapsed",
            key="mode",
        )

    if "animate_next" in st.session_state:
        st.session_state.pop("animate_next", None)

    # -----------------------------------------------------------------------
    # MAIN SCREEN FILTERS (Category, Year Select, Country, Movies/Series + 3-Option More Settings)
    # -----------------------------------------------------------------------
    max_ui_year = min(max(2027, datetime.now().year + 1), int(meta["year_max"]))
    year_options = [
        "All Years",
        f"2020 – {max_ui_year}",
        "2010 – 2019",
        "2000 – 2009",
        "1990 – 1999",
        "1980 – 1989",
        "1950 – 1979",
    ] + [str(y) for y in range(max_ui_year, int(meta["year_min"]) - 1, -1)]

    f1, f2, f3, f4, f5 = st.columns([1.15, 0.95, 1.15, 1.05, 0.80], gap="small")
    with f1:
        selected_genres = st.multiselect(
            "Genre",
            options=meta["genres"],
            default=[],
            placeholder="All Genres",
            key="flt_genres",
        )
    with f2:
        year_choice = st.selectbox(
            "Release Year",
            options=year_options,
            index=0,
            key="flt_year_select",
        )
        year_range = _parse_year_choice(year_choice, int(meta["year_min"]), int(meta["year_max"]))
    with f3:
        selected_countries = st.multiselect(
            "Country",
            options=meta.get("countries", []),
            default=[],
            placeholder="All Countries",
            key="flt_countries",
        )
    with f4:
        selected_content_types = st.multiselect(
            "Movies / Series",
            options=meta["content_types"],
            default=[],
            placeholder="All (Movies & Series)",
            key="flt_content",
        )
    st.session_state.setdefault("flt_per_page", 12)
    st.session_state.setdefault("rec_page", 1)
    st.session_state.setdefault("sim_page", 1)
    with f5:
        st.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
        with st.popover("More Settings", width="stretch"):
            selected_formats = st.multiselect(
                "Format",
                options=meta["format_labels"],
                default=[],
                placeholder="All Formats",
                key="flt_format",
            )
            min_rating = st.slider("Min IMDb Rating", 0.0, 9.5, 6.0, 0.5, key="flt_rating")
            per_page = int(st.slider("Movies per Page", 12, 60, step=4, key="flt_per_page"))
            sort_by = st.selectbox(
                "Sort By",
                options=[
                    "Smart Recommendation Score",
                    "Highest IMDb Rating",
                    "Most Popular (Votes)",
                    "Newest Releases",
                ],
                index=0,
                key="flt_sort",
            )
            if st.button("Reset All", width="stretch"):
                for k in ["flt_genres", "flt_year_select", "flt_countries", "flt_content", "flt_format", "flt_rating", "flt_per_page", "flt_sort", "rec_page", "sim_page", "explore_search_input", "raw_search_override"]:
                    st.session_state.pop(k, None)
                st.session_state["search_text"] = ""
                st.session_state["animate_next"] = ("Resetting Filters", "Refreshing CineFlix home screen...")
                st.rerun()

            st.divider()
            last_sync_txt = str(sync_state.get("last_sync_utc") or "Not synced yet")[:16].replace("T", " ")
            last_add_cnt = int(sync_state.get("last_added_count") or 0)
            st.caption(f"Auto-Sync (24h): {last_sync_txt} (+{last_add_cnt} added)")
            if st.button("Sync New Movies", width="stretch", key="manual_ai_sync_btn"):
                sync_holder = st.empty()
                render_buffer_animation(
                    sync_holder,
                    "AI Auto-Sync Running",
                    "Discovering & IMDb-verifying latest movies & series...",
                )
                df_full, _, vec_full, mat_full = get_full_catalog_resources()
                res_sync = sync_new_movies_and_series(
                    api_key=resolve_api_key(st.session_state.get("user_groq_key", "")),
                    df_existing=df_full,
                    tfidf_vec=vec_full,
                    tfidf_matrix=mat_full,
                )
                sync_holder.empty()
                _clear_all_resource_caches()
                st.session_state["loaded_sync_id"] = int(res_sync.get("sync_id") or 0)
                st.session_state["sync_notice"] = str(res_sync.get("message") or "Sync complete!")
                st.rerun()

    if mode == "Watchlist":
        wl_ids = load_watchlist()
        st.session_state["watchlist_ids"] = wl_ids
        if not wl_ids:
            st.info("Your Watchlist is empty. Click any poster and choose 'Save to Watchlist' to bookmark movies & series here.")
        else:
            wl_df = df[df["imdb_id"].isin(wl_ids)].copy()
            order_map = {iid: pos for pos, iid in enumerate(wl_ids)}
            wl_df["_wl_ord"] = wl_df["imdb_id"].map(order_map)
            wl_df = wl_df.sort_values("_wl_ord").drop(columns=["_wl_ord"])
            c_wl_info, c_wl_clr = st.columns([4, 1], vertical_alignment="center")
            with c_wl_info:
                st.markdown(
                    f'<div class="info-bar"><span>Saved Watchlist: <strong>{len(wl_df)}</strong> title{"s" if len(wl_df) != 1 else ""}</span><span>Click any poster for details or to remove</span></div>',
                    unsafe_allow_html=True,
                )
            with c_wl_clr:
                if st.button("Clear Watchlist", key="clear_wl_btn", width="stretch"):
                    clear_watchlist()
                    st.session_state["watchlist_ids"] = []
                    st.rerun()
            render_grid(df, wl_df, key_prefix="wl", show_match=False)
    elif mode == "Explore":
        st.session_state.setdefault("explore_search_input", st.session_state.get("search_text", ""))
        with st.form("search_form", border=False):
            c_in, c_go = st.columns([4.5, 1])
            with c_in:
                query = st.text_input(
                    "Search",
                    placeholder="Search title, director, actor — try 'a', 'ave', or typos like 'avegers', 'puspa', 'interstelar'...",
                    label_visibility="collapsed",
                    key="explore_search_input",
                )
            with c_go:
                go = st.form_submit_button("Recommend", type="primary", width="stretch")

        if go:
            st.session_state["search_text"] = query
            st.session_state["rec_page"] = 1
            st.session_state["raw_search_override"] = ""

        active_q = st.session_state["search_text"]
        rec_sig = (
            tuple(selected_genres),
            year_choice,
            tuple(selected_countries),
            tuple(selected_content_types),
            tuple(selected_formats),
            float(min_rating),
            sort_by,
            active_q,
            st.session_state.get("raw_search_override", ""),
            int(per_page),
        )
        if st.session_state.get("rec_filter_sig") != rec_sig:
            if "rec_filter_sig" in st.session_state:
                st.session_state["rec_page"] = 1
            st.session_state["rec_filter_sig"] = rec_sig

        has_narrow = bool(
            selected_genres
            or selected_countries
            or selected_content_types
            or selected_formats
            or year_choice != "All Years"
            or sort_by == "Newest Releases"
            or active_q.strip()
        )
        flt_cache_sig = (
            cur_sync_id,
            tuple(selected_genres),
            year_choice,
            tuple(selected_countries),
            tuple(selected_content_types),
            tuple(selected_formats),
            float(min_rating),
            sort_by == "Newest Releases" or bool(active_q.strip()),
            has_narrow,
        )
        if st.session_state.get("_flt_cache_sig") == flt_cache_sig:
            filtered_indices, relax_note = st.session_state["_flt_cache_val"]
        else:
            filtered_df_tmp, relax_note = smart_filter_selection(
                df,
                selected_genres=selected_genres,
                selected_countries=selected_countries,
                selected_content_types=selected_content_types,
                selected_formats=selected_formats,
                year_range=year_range,
                min_rating=min_rating,
                min_votes=1000,
                include_ai_synced=(sort_by == "Newest Releases" or bool(active_q.strip())),
                has_narrow_selection=has_narrow,
            )
            filtered_indices = filtered_df_tmp.index.to_numpy()
            st.session_state["_flt_cache_sig"] = flt_cache_sig
            st.session_state["_flt_cache_val"] = (filtered_indices, relax_note)

        rec_page = max(1, int(st.session_state.get("rec_page", 1)))
        rec_offset = (rec_page - 1) * per_page

        if active_q.strip():
            search_meta, fuzzy_idx = get_search_resources()
            if st.session_state.get("raw_search_override") == active_q:
                q_norm_raw = normalize_text(active_q) or active_q.strip().lower()
                q_info = {
                    "raw_query": active_q,
                    "norm_query": q_norm_raw,
                    "effective_query": q_norm_raw,
                    "corrected_query": "",
                    "did_autocorrect": False,
                    "is_prefix_mode": len(q_norm_raw.replace(" ", "")) <= 3,
                }
            else:
                q_info = resolve_search_query(active_q, fuzzy_idx)

            eff_q = q_info["effective_query"] or active_q.strip()
            is_pref = bool(q_info.get("is_prefix_mode"))

            recs = search_movies_fast(
                df,
                search_meta,
                filtered_indices,
                query=eff_q,
                sort_by=sort_by,
                top_n=per_page,
                offset=rec_offset,
                selected_genres=selected_genres,
                selected_countries=selected_countries,
                selected_content_types=selected_content_types,
                selected_formats=selected_formats,
                year_range=year_range,
                min_rating=min_rating,
                is_prefix_mode=is_pref,
                tfidf_getter=get_tfidf_resources,
            )
            total_rec = int(recs.attrs.get("total_matched", len(recs)))

            max_rec_pages = max(1, (total_rec + per_page - 1) // per_page)
            if rec_page > max_rec_pages:
                rec_page = max_rec_pages
                rec_offset = (rec_page - 1) * per_page
                st.session_state["rec_page"] = rec_page

            if q_info.get("did_autocorrect"):
                c_b1, c_b2, c_b3 = st.columns([3.2, 1.4, 0.9], vertical_alignment="center")
                with c_b1:
                    st.markdown(
                        f'<div class="search-assist-bar">{_svg("sparkle")} Auto-corrected <span>&ldquo;{html.escape(active_q.strip())}&rdquo;</span> &rarr; <strong>&ldquo;{html.escape(q_info["corrected_query"])}&rdquo;</strong></div>',
                        unsafe_allow_html=True,
                    )
                with c_b2:
                    if st.button(f"Search '{active_q.strip()[:16]}' raw", key="use_raw_search_btn", width="stretch"):
                        st.session_state["raw_search_override"] = active_q
                        st.session_state["rec_page"] = 1
                        st.rerun()
                with c_b3:
                    if st.button("✕ Clear", key="clear_explore_search", width="stretch"):
                        st.session_state["search_text"] = ""
                        st.session_state["raw_search_override"] = ""
                        st.session_state.pop("explore_search_input", None)
                        st.session_state["rec_page"] = 1
                        st.rerun()
            else:
                c_b1, c_b3 = st.columns([4.6, 0.9], vertical_alignment="center")
                with c_b1:
                    lbl_prefix = (
                        f'Prefix matches starting with <strong>&ldquo;{html.escape(eff_q)}&rdquo;</strong>'
                        if is_pref
                        else f'Search results for <strong>&ldquo;{html.escape(eff_q)}&rdquo;</strong>'
                    )
                    st.markdown(
                        f'<div class="search-assist-bar">{_svg("sparkle")} {lbl_prefix}</div>',
                        unsafe_allow_html=True,
                    )
                with c_b3:
                    if st.button("✕ Clear", key="clear_explore_search", width="stretch"):
                        st.session_state["search_text"] = ""
                        st.session_state["raw_search_override"] = ""
                        st.session_state.pop("explore_search_input", None)
                        st.session_state["rec_page"] = 1
                        st.rerun()
        else:
            sort_cache_sig = (flt_cache_sig, sort_by)
            if st.session_state.get("_base_sort_sig") == sort_cache_sig:
                sorted_base_idx = st.session_state["_base_sort_idx"]
            else:
                sorted_base = recommend_movies(
                    df,
                    None,
                    None,
                    df.iloc[filtered_indices],
                    mood_query="",
                    sort_by=sort_by,
                    top_n=len(filtered_indices),
                    offset=0,
                    selected_genres=selected_genres,
                    selected_countries=selected_countries,
                )
                sorted_base_idx = sorted_base.index.to_numpy()
                st.session_state["_base_sort_sig"] = sort_cache_sig
                st.session_state["_base_sort_idx"] = sorted_base_idx

            total_rec = len(sorted_base_idx)
            max_rec_pages = max(1, (total_rec + per_page - 1) // per_page)
            rec_page = max(1, min(max_rec_pages, rec_page))
            rec_offset = (rec_page - 1) * per_page
            recs = df.iloc[sorted_base_idx[rec_offset : rec_offset + per_page]].copy()
            recs["similarity_score"] = 0.0
            recs["match_pct"] = 0.0

        yr_disp = year_choice if year_choice != "All Years" else f"{meta['year_min']}–{meta['year_max']}"
        range_lbl = f"{rec_offset + 1}–{rec_offset + len(recs)}" if len(recs) else "0"
        note_html = f" • {html.escape(relax_note)}" if relax_note else ""
        st.markdown(
            f'<div class="info-bar"><span>Showing <strong>{range_lbl}</strong> of <strong>{total_rec:,}</strong> titles ({html.escape(yr_disp)}{note_html})</span><span>{_svg("sparkle")} Click any poster for full details</span></div>',
            unsafe_allow_html=True,
        )
        render_grid(df, recs, key_prefix="rec", show_match=bool(active_q.strip()))
        render_movie_slider_bar(
            total_count=total_rec,
            per_page=per_page,
            page_key="rec_page",
            per_page_key="flt_per_page",
            key_prefix="rec",
        )

    else:
        search_meta, fuzzy_idx = get_search_resources()
        _, tfidf_matrix = get_tfidf_resources()
        c_q, c_pick = st.columns([1.2, 2])
        with c_q:
            seed_q = st.text_input("Find Movie or Series", placeholder="Type name or prefix (e.g., a, ave, Breaking Bad, incepton)...")
        if seed_q.strip():
            matches, seed_info = _find_seed_title_matches(df, search_meta, seed_q, fuzzy_idx, limit=30)
            if seed_info.get("did_autocorrect"):
                st.caption(f"Auto-corrected **{seed_q.strip()}** → **{seed_info['corrected_query']}**")
        else:
            top_pop = df.sort_values("imdb_votes", ascending=False).head(25)
            matches = pd.concat([df.loc[[st.session_state["seed_idx"]]], top_pop]).drop_duplicates(subset=["imdb_id"])

        if matches.empty:
            st.warning("No matching movie or series found.")
        else:
            opts = matches.index.tolist()
            def_i = opts.index(st.session_state["seed_idx"]) if st.session_state["seed_idx"] in opts else 0
            with c_pick:
                chosen_idx = st.selectbox(
                    "Selected Title",
                    options=opts,
                    index=def_i,
                    format_func=lambda i: (
                        f"{df.loc[i, 'title']} ({int(df.loc[i, 'year']) if pd.notna(df.loc[i, 'year']) else 'N/A'}) • {df.loc[i, 'content_type']} — ★ {df.loc[i, 'imdb_rating']:.1f}"
                        if pd.notna(df.loc[i, "imdb_rating"])
                        else f"{df.loc[i, 'title']} ({int(df.loc[i, 'year']) if pd.notna(df.loc[i, 'year']) else 'N/A'}) • {df.loc[i, 'content_type']}"
                    ),
                )
            if chosen_idx != st.session_state["seed_idx"]:
                st.session_state["seed_idx"] = int(chosen_idx)
                st.session_state["sim_page"] = 1

            sim_filters_active = bool(
                selected_genres
                or selected_countries
                or selected_content_types
                or selected_formats
                or year_choice != "All Years"
                or min_rating > 6.0
            )
            sim_sig = (
                int(chosen_idx),
                tuple(selected_genres),
                year_choice,
                tuple(selected_countries),
                tuple(selected_content_types),
                tuple(selected_formats),
                float(min_rating),
                int(per_page),
            )
            if st.session_state.get("sim_filter_sig") != sim_sig:
                if "sim_filter_sig" in st.session_state:
                    st.session_state["sim_page"] = 1
                st.session_state["sim_filter_sig"] = sim_sig

            sim_filtered_indices = None
            if sim_filters_active:
                sim_pool, _ = smart_filter_selection(
                    df,
                    selected_genres=selected_genres,
                    selected_countries=selected_countries,
                    selected_content_types=selected_content_types,
                    selected_formats=selected_formats,
                    year_range=year_range,
                    min_rating=min_rating,
                    min_votes=100,
                    include_ai_synced=True,
                    has_narrow_selection=True,
                )
                sim_filtered_indices = sim_pool.index.to_numpy()

            sim_page = max(1, int(st.session_state.get("sim_page", 1)))
            sim_offset = (sim_page - 1) * per_page
            sim_recs = recommend_similar_to_movie(
                df,
                tfidf_matrix,
                seed_idx=int(chosen_idx),
                filtered_indices=sim_filtered_indices,
                top_n=per_page,
                offset=sim_offset,
            )
            sim_total = int(sim_recs.attrs.get("total_candidates", len(sim_recs)))
            sim_lbl = f"{sim_offset + 1}–{sim_offset + len(sim_recs)}" if len(sim_recs) else "0"
            st.markdown(
                f'<div class="info-bar"><span>Showing <strong>{sim_lbl}</strong> similar titles to <strong>{html.escape(str(df.loc[chosen_idx, "title"]))}</strong></span><span>{_svg("sparkle")} Click any poster for full details</span></div>',
                unsafe_allow_html=True,
            )
            render_grid(df, sim_recs, key_prefix="sim", show_match=True)
            render_movie_slider_bar(
                total_count=sim_total,
                per_page=per_page,
                page_key="sim_page",
                per_page_key="flt_per_page",
                key_prefix="sim",
            )

    if not st.session_state.get("bg_sync_checked"):
        st.session_state["bg_sync_checked"] = True
        trigger_background_auto_sync(
            api_key=resolve_api_key(st.session_state.get("user_groq_key", "")),
            max_age_hours=24,
        )

    # Floating Round Movie Guide Chat Button (Bottom-Right Corner)
    st.markdown('<span class="fab-anchor"></span>', unsafe_allow_html=True)
    if st.button("💬", key="fab_chat_btn", help="Open CineFlix Movie Guide"):
        st.session_state["chat_open"] = True

    if st.session_state.get("chat_open"):
        show_chatbot_dialog()


if __name__ == "__main__":
    main()
