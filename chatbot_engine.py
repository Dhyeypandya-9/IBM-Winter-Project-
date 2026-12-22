"""Fast Groq / Grok AI Chatbot engine strictly scoped to Movies & TV Series."""

from __future__ import annotations

import os
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import requests

from data_pipeline import fetch_series_episodes_for_rows

if TYPE_CHECKING:
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import TfidfVectorizer

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
XAI_URL = "https://api.x.ai/v1/chat/completions"

_UPCOMING_RE = re.compile(
    r"\b(upcoming|coming soon|new release|next year|future|kab aayegi|aane wali|release date|2026|2027|2028|2029|2030|2031|2032)\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(19\d{2}|20[0-3]\d)\b")

_STOPWORDS = {
    "which", "what", "when", "where", "who", "tell", "about", "show", "give", "find",
    "upcoming", "movies", "movie", "series", "film", "films", "release", "date",
    "dates", "coming", "soon", "best", "good", "top", "new", "latest", "hai",
    "he", "kon", "kaun", "si", "ki", "ka", "ke", "kya", "me", "mein", "batao",
    "suggest", "recommend", "please", "bhai", "aur", "and", "the", "for", "with",
    "director", "directors", "imdb", "rating", "ratings", "votes", "cast", "actor",
    "actors", "actress", "trailer", "ott", "streaming", "platform", "watch", "info",
    "details", "detail", "story", "storyline", "plot", "genre", "genres", "review",
    "box", "office", "collection", "budget", "runtime", "episode", "episodes",
    "season", "seasons", "hindi", "english",
}

# Fast pre-check for blatantly off-topic queries (coding, math, weather, recipes, etc.)
_OFF_TOPIC_RE = re.compile(
    r"\b(python code|javascript|html code|css code|sql query|write a program|debug|algorithm|"
    r"solve this equation|calculate |weather forecast|temperature today|bitcoin price|crypto price|stock market|"
    r"recipe for|how to cook|biryani recipe|cricket score|football score|ipl score|world cup score|"
    r"prime minister|president of|capital of|homework|essay on|translate this paragraph|write c\+\+|java code|"
    r"photosynthesis|newton law|machine learning code)\b",
    re.IGNORECASE,
)
_MOVIE_SIGNAL_RE = re.compile(
    r"\b(movie|movies|film|films|series|show|shows|cinema|imdb|actor|actress|director|"
    r"cast|trailer|teaser|season|episode|bollywood|hollywood|tollywood|kollywood|anime|"
    r"kdrama|k-drama|thriller|comedy|drama|horror|sci-fi|action|romance|release|upcoming|"
    r"watch|netflix|prime|hotstar|jiocinema|sonyliv|zee5|disney|box office|collection|"
    r"ott|avengers|dune|batman|avatar|spider-man|breaking bad|inception|stranger things)\b",
    re.IGNORECASE,
)

# Short-lived in-memory cache for live web search queries (5 min TTL)
_WEB_SEARCH_CACHE: dict[str, tuple[float, list[dict]]] = {}
_WEB_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}

# Fastest high-quality Groq models first (<0.8s latency)
_PREFERRED_GROQ_MODELS = [
    "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
]
_CACHED_GROQ_MODEL: dict[str, str] = {}


@dataclass
class ChatSearchIndex:
    """Compact pre-filtered search index so chat retrieval finishes in milliseconds."""

    sub_df: pd.DataFrame
    orig_indices: np.ndarray
    sub_tfidf: sp.csr_matrix
    titles_lower: np.ndarray
    pop_norm: np.ndarray
    wr_norm: np.ndarray
    years: np.ndarray
    has_credits: np.ndarray


def build_chat_search_index(df: pd.DataFrame, tfidf_matrix: sp.csr_matrix) -> ChatSearchIndex:
    """Build an in-memory fast index over upcoming (2025+) and notable rated titles."""
    mask = ((df["year"] >= 2025) | (df["imdb_votes"] >= 50)).fillna(False).to_numpy()
    orig_indices = np.flatnonzero(mask)
    sub_df = df.iloc[orig_indices].reset_index(drop=True)
    sub_tfidf = tfidf_matrix[orig_indices]
    titles_lower = sub_df["title"].str.lower().to_numpy()
    pop_norm = np.clip(np.log1p(sub_df["imdb_votes"].to_numpy(dtype=np.float32)) / 15.0, 0.0, 1.0)
    wr_norm = sub_df["weighted_score"].fillna(0.0).to_numpy(dtype=np.float32) / 10.0
    years = sub_df["year"].fillna(0).to_numpy(dtype=np.int32)
    has_credits = (
        (sub_df["directors"].fillna("") != "").to_numpy().astype(np.float32) * 0.5
        + (sub_df["cast"].fillna("") != "").to_numpy().astype(np.float32) * 0.5
    )
    return ChatSearchIndex(
        sub_df=sub_df,
        orig_indices=orig_indices,
        sub_tfidf=sub_tfidf,
        titles_lower=titles_lower,
        pop_norm=pop_norm,
        wr_norm=wr_norm,
        years=years,
        has_credits=has_credits,
    )


_ENV_PATH = Path(__file__).resolve().parent / ".env"


def _read_dotenv(env_path: Path = _ENV_PATH) -> dict[str, str]:
    """Read KEY=VALUE pairs from a local .env file without extra dependencies."""
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip().removeprefix("export ").strip()
            val = val.strip().strip('"').strip("'")
            if key and val:
                values[key] = val
    except OSError:
        pass
    return values


def resolve_api_key(user_key: str = "") -> str:
    """Resolve Groq/xAI API key from UI input, environment, .env, or Streamlit secrets."""
    if user_key and user_key.strip():
        return user_key.strip()
    for env_name in ("GROQ_API_KEY", "GROK_API_KEY", "XAI_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    dotenv_vals = _read_dotenv()
    for env_name in ("GROQ_API_KEY", "GROK_API_KEY", "XAI_API_KEY"):
        val = dotenv_vals.get(env_name, "").strip()
        if val:
            return val
    try:
        import streamlit as st
        for sec_name in ("GROQ_API_KEY", "GROK_API_KEY", "XAI_API_KEY"):
            val = str(st.secrets.get(sec_name, "")).strip()
            if val:
                return val
    except Exception:
        pass
    return ""


def _pick_best_groq_model(api_key: str) -> str:
    if api_key in _CACHED_GROQ_MODEL:
        return _CACHED_GROQ_MODEL[api_key]
    try:
        r = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=5,
        )
        if r.status_code == 200:
            avail = {m["id"] for m in r.json().get("data", []) if isinstance(m, dict) and m.get("id")}
            for pref in _PREFERRED_GROQ_MODELS:
                if pref in avail:
                    _CACHED_GROQ_MODEL[api_key] = pref
                    return pref
            chat_candidates = [
                mid for mid in sorted(avail)
                if not any(bad in mid for bad in ("whisper", "orpheus", "guard", "safeguard"))
            ]
            if chat_candidates:
                _CACHED_GROQ_MODEL[api_key] = chat_candidates[0]
                return chat_candidates[0]
    except Exception:
        pass
    return "qwen/qwen3.8-27b"


def _detect_endpoint(api_key: str, model_choice: str = "Auto") -> tuple[str, str]:
    is_xai = api_key.startswith("xai-") or (model_choice.startswith("grok-") and not api_key.startswith("gsk_"))
    if is_xai:
        model = model_choice if model_choice.startswith("grok-") else "grok-3-mini"
        return XAI_URL, model
    if model_choice and model_choice != "Auto" and not model_choice.startswith("grok-"):
        return GROQ_URL, model_choice
    if api_key in _CACHED_GROQ_MODEL:
        return GROQ_URL, _CACHED_GROQ_MODEL[api_key]
    return GROQ_URL, "qwen/qwen3.8-27b"


def retrieve_chat_context(
    df: pd.DataFrame,
    tfidf_vec: Any,
    tfidf_matrix: Any,
    query: str,
    chat_index: ChatSearchIndex | None = None,
    top_k: int = 8,
) -> pd.DataFrame:
    """Ultra-fast catalog retrieval returning rows indexed against the master df."""
    from sklearn.metrics.pairwise import linear_kernel

    if chat_index is None:
        chat_index = build_chat_search_index(df, tfidf_matrix)

    sub_df = chat_index.sub_df
    q_low = query.lower().strip()
    is_upcoming = bool(_UPCOMING_RE.search(q_low))
    mentioned_years = [int(y) for y in _YEAR_RE.findall(q_low)]
    tokens = [
        t for t in re.findall(r"[a-z0-9]+", q_low)
        if len(t) >= 2 and t not in _STOPWORDS and not _YEAR_RE.fullmatch(t)
    ]

    mask = np.ones(len(sub_df), dtype=bool)
    if is_upcoming and not any(y < 2026 for y in mentioned_years):
        target_years = [y for y in mentioned_years if y >= 2026]
        if target_years:
            mask &= np.isin(chat_index.years, target_years)
        else:
            mask &= chat_index.years >= 2026
    elif mentioned_years:
        mask &= np.isin(chat_index.years, mentioned_years)

    if re.search(r"\b(tv series|series|web series|show|shows)\b", q_low) and not re.search(r"\b(movie|movies|film|films)\b", q_low):
        m_tv = mask & (sub_df["content_type"].to_numpy() == "TV Series")
        if m_tv.any():
            mask = m_tv
    elif re.search(r"\b(movie|movies|film|films)\b", q_low) and not re.search(r"\b(tv series|series|web series|show|shows)\b", q_low):
        m_mv = mask & (sub_df["content_type"].to_numpy() == "Movie")
        if m_mv.any():
            mask = m_mv

    country_aliases = {
        "india": "India", "indian": "India", "bollywood": "India", "hindi": "India",
        "tamil": "India", "telugu": "India", "south indian": "India",
        "hollywood": "United States", "american": "United States", "usa": "United States",
        "korean": "South Korea", "kdrama": "South Korea", "k-drama": "South Korea",
        "japanese": "Japan", "anime": "Japan", "japan": "Japan",
        "british": "United Kingdom", "uk": "United Kingdom",
    }
    if "countries_pipe" in sub_df.columns:
        for alias, cname in country_aliases.items():
            if re.search(rf"\b{re.escape(alias)}\b", q_low):
                m_c = mask & sub_df["countries_pipe"].str.contains(f"|{cname}|", regex=False).to_numpy()
                if m_c.sum() >= 3:
                    mask = m_c
                break

    pos_idx = np.flatnonzero(mask)
    if len(pos_idx) == 0:
        pos_idx = np.arange(len(sub_df))

    search_str = " ".join(tokens) if tokens else q_low
    q_vec = tfidf_vec.transform([search_str])
    # Multiply on submatrix slice only for filtered subset (10k-160k rows = <20ms)
    sims = linear_kernel(q_vec, chat_index.sub_tfidf[pos_idx]).ravel()

    titles_sub = chat_index.titles_lower[pos_idx].astype(str)
    title_hits = np.zeros(len(pos_idx), dtype=np.float32)
    phrase_hit = np.zeros(len(pos_idx), dtype=np.float32)
    exact_hit = np.zeros(len(pos_idx), dtype=np.float32)
    if tokens:
        for tok in tokens[:6]:
            title_hits += np.char.find(titles_sub, tok) >= 0
        tok_cov = title_hits / float(len(tokens[:6]))
        clean_phrase = " ".join(tokens[:4])
        if len(clean_phrase) >= 4:
            phrase_hit = (np.char.find(titles_sub, clean_phrase) >= 0).astype(np.float32)
            exact_hit = (titles_sub == clean_phrase).astype(np.float32)
    else:
        tok_cov = np.zeros(len(pos_idx), dtype=np.float32)

    pop_sub = chat_index.pop_norm[pos_idx]
    wr_sub = chat_index.wr_norm[pos_idx]
    cred_sub = chat_index.has_credits[pos_idx]

    if is_upcoming and not tokens:
        yr_sub = chat_index.years[pos_idx]
        near_future = np.where((yr_sub >= 2026) & (yr_sub <= 2028), 1.0, 0.3).astype(np.float32)
        score = 0.35 * pop_sub + 0.30 * cred_sub + 0.20 * wr_sub + 0.15 * near_future
    else:
        score = (
            0.28 * sims
            + 0.28 * tok_cov
            + 0.22 * phrase_hit
            + 0.35 * exact_hit
            + 0.10 * pop_sub
            + 0.05 * wr_sub
        )

    top_local = np.argpartition(-score, min(top_k, len(score) - 1))[:top_k]
    top_local = top_local[np.argsort(-score[top_local])]
    chosen_master_idx = chat_index.orig_indices[pos_idx[top_local]]
    return df.iloc[chosen_master_idx].copy()


def _format_context_block(rows: pd.DataFrame) -> str:
    if rows.empty:
        return "No matching titles found in catalog."
    ep_map = fetch_series_episodes_for_rows(rows.head(3))
    lines = []
    for idx, r in rows.iterrows():
        yr = int(r["year"]) if pd.notna(r["year"]) else "TBA"
        rdate = str(r.get("release_date", "") or "").strip()
        date_info = f"{rdate} (Year: {yr})" if rdate else f"Year: {yr} (Exact day/month not in CSV)"
        rat = f"{r['imdb_rating']:.1f}/10 ({int(r['imdb_votes']):,} votes)" if pd.notna(r["imdb_rating"]) else "Not yet rated"
        country = str(r.get("countries_list", "Unknown") or "Unknown")
        dirs = str(r.get("directors", "") or "").strip()
        cast = str(r.get("cast", "") or "").strip()
        story = str(r.get("overview", "") or "").strip()
        ep_info = ep_map.get(int(idx), {}) if str(r.get("content_type", "")) == "TV Series" else {}
        ep_txt = ""
        if ep_info.get("episodes"):
            s_cnt = int(ep_info.get("seasons") or 0)
            ep_txt = f" | Episodes: {ep_info['episodes']} Episodes" + (f" ({s_cnt} Seasons)" if s_cnt > 0 else "")
        parts = [
            f"- Title: {r['title']} | Type: {r['content_type']} ({r['format_label']}){ep_txt}",
            f"  Release: {date_info} | Genres: {r['genres_list']} | Country: {country}",
            f"  IMDb: {rat}",
        ]
        if dirs:
            parts.append(f"  Director/Network: {dirs}")
        if cast:
            parts.append(f"  Cast: {cast}")
        if story:
            parts.append(f"  Story: {story[:150]}")
        lines.append("\n".join(parts))
    return "\n".join(lines)


def _clean_web_text(raw: object, limit: int = 260) -> str:
    txt = re.sub(r"<[^>]+>", " ", str(raw or ""))
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt[:limit]


def _build_cinema_web_query(query: str) -> str:
    q = re.sub(r"\s+", " ", str(query or "")).strip()
    if not _MOVIE_SIGNAL_RE.search(q):
        return f"{q} movie OR TV series"
    return q


def _search_bing_rss(cinema_q: str) -> list[dict]:
    try:
        url = f"https://www.bing.com/search?q={urllib.parse.quote_plus(cinema_q)}&format=rss"
        resp = requests.get(url, headers=_WEB_HEADERS, timeout=2.8)
        if resp.status_code != 200 or "<item>" not in resp.text:
            return []
        root = ET.fromstring(resp.text)
        out: list[dict] = []
        for item in root.findall(".//item")[:4]:
            title = _clean_web_text(item.findtext("title"), 120)
            desc = _clean_web_text(item.findtext("description"), 260)
            link = str(item.findtext("link") or "").strip()
            if title or desc:
                out.append({"source": "Web Search", "title": title, "snippet": desc, "url": link})
        return out
    except Exception:
        return []


def _search_wikipedia_cinema(query: str) -> list[dict]:
    try:
        q = re.sub(r"\s+", " ", str(query or "")).strip()
        url = (
            "https://en.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={urllib.parse.quote_plus(q + ' film OR television series')}&format=json&srlimit=2"
        )
        resp = requests.get(url, headers={"User-Agent": "CineFlixAI/1.0"}, timeout=2.5)
        if resp.status_code != 200:
            return []
        items = (resp.json().get("query") or {}).get("search") or []
        out: list[dict] = []
        for idx, it in enumerate(items):
            title = _clean_web_text(it.get("title"), 100)
            snip = _clean_web_text(it.get("snippet"), 260)
            if idx == 0 and title:
                try:
                    sum_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title.replace(' ', '_'))}"
                    r_sum = requests.get(sum_url, headers={"User-Agent": "CineFlixAI/1.0"}, timeout=1.8)
                    if r_sum.status_code == 200:
                        ext = _clean_web_text(r_sum.json().get("extract"), 380)
                        if ext:
                            snip = ext
                except Exception:
                    pass
            if title and snip:
                out.append({"source": "Wikipedia", "title": title, "snippet": snip, "url": ""})
        return out
    except Exception:
        return []


def _search_imdb_live(query: str) -> list[dict]:
    try:
        slug = re.sub(r"[^a-z0-9]+", "_", str(query or "").lower()).strip("_")
        if len(slug) < 2:
            return []
        first = slug[0] if slug[0].isalnum() else "x"
        r = requests.get(f"https://v3.sg.media-imdb.com/suggestion/{first}/{slug[:36]}.json", timeout=2.0)
        if r.status_code != 200:
            return []
        out: list[dict] = []
        for entry in (r.json().get("d") or [])[:3]:
            if not isinstance(entry, dict) or not str(entry.get("id", "")).startswith("tt"):
                continue
            qid = str(entry.get("qid") or "")
            if qid and qid not in {"movie", "tvSeries", "tvMiniSeries", "tvMovie"}:
                continue
            yr = entry.get("y") or "TBA"
            cast = entry.get("s") or ""
            out.append(
                {
                    "source": "IMDb Live",
                    "title": f"{entry.get('l', '')} ({yr}) [{qid or 'title'}]",
                    "snippet": f"IMDb ID: {entry['id']} | Top Cast: {cast}",
                    "url": "",
                }
            )
        return out
    except Exception:
        return []


def _search_google_news_cinema(cinema_q: str) -> list[dict]:
    try:
        url = (
            "https://news.google.com/rss/search"
            f"?q={urllib.parse.quote_plus(cinema_q)}&hl=en-US&gl=US&ceid=US:en"
        )
        resp = requests.get(url, headers=_WEB_HEADERS, timeout=2.5)
        if resp.status_code != 200 or "<item>" not in resp.text:
            return []
        root = ET.fromstring(resp.text)
        out: list[dict] = []
        for item in root.findall(".//item")[:3]:
            title = _clean_web_text(item.findtext("title"), 140)
            pub = _clean_web_text(item.findtext("pubDate"), 32)
            if title:
                out.append({"source": "News", "title": title, "snippet": f"Published: {pub}", "url": ""})
        return out
    except Exception:
        return []


def fetch_live_web_context(query: str, use_news: bool = True) -> list[dict]:
    """Fetch fast parallel live internet context (Bing RSS, Wikipedia, Google News) for Movies & Series."""
    cache_key = f"{query.strip().lower()}|{int(use_news)}"
    now_ts = time.time()
    cached = _WEB_SEARCH_CACHE.get(cache_key)
    if cached and (now_ts - cached[0]) < 300.0:
        return cached[1]

    cinema_q = _build_cinema_web_query(query)
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_bing = pool.submit(_search_bing_rss, cinema_q)
        f_wiki = pool.submit(_search_wikipedia_cinema, query)
        f_imdb = pool.submit(_search_imdb_live, query)
        f_news = pool.submit(_search_google_news_cinema, cinema_q) if use_news else None
        results = f_imdb.result() + f_wiki.result() + f_bing.result() + (f_news.result() if f_news else [])

    # Deduplicate by normalized title
    seen: set[str] = set()
    deduped: list[dict] = []
    for item in results:
        key = item["title"].lower()[:50]
        if key and key not in seen:
            seen.add(key)
            deduped.append(item)
    deduped = deduped[:7]
    _WEB_SEARCH_CACHE[cache_key] = (now_ts, deduped)
    return deduped


def _format_web_block(web_items: list[dict]) -> str:
    if not web_items:
        return "No live web search results returned."
    lines = []
    for it in web_items:
        line = f"- [{it['source']}] {it['title']}"
        if it.get("snippet"):
            line += f": {it['snippet']}"
        lines.append(line)
    return "\n".join(lines)


def ask_cineflix_bot(
    df: pd.DataFrame,
    tfidf_vec: TfidfVectorizer,
    tfidf_matrix: sp.csr_matrix,
    user_message: str,
    chat_history: list[dict],
    api_key: str,
    chat_index: ChatSearchIndex | None = None,
    model_choice: str = "Auto",
    use_web_search: bool = True,
) -> tuple[str, pd.DataFrame]:
    """Retrieve fast catalog + live internet context and query Groq / Grok strictly for Movies & Series."""
    resolved_key = resolve_api_key(api_key)
    if not resolved_key:
        raise ValueError("Missing Groq / Grok API key. Please paste your API key in API Key Settings.")

    # Instant guardrail for blatantly off-topic non-cinema queries
    if _OFF_TOPIC_RE.search(user_message) and not _MOVIE_SIGNAL_RE.search(user_message):
        return (
            "Main sirf movies aur TV series ke baare mein baat karta hoon — koi film, web series, "
            "cast, IMDb rating, ya upcoming release date poochhiye!",
            df.iloc[0:0],
        )

    # Fetch local 1.07M dataset matches AND live internet search in parallel
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_cat = pool.submit(
            retrieve_chat_context,
            df,
            tfidf_vec,
            tfidf_matrix,
            user_message,
            chat_index,
            6,
        )
        f_web = pool.submit(fetch_live_web_context, user_message, True) if use_web_search else None
        matched_rows = f_cat.result()
        web_items = f_web.result() if f_web else []

    context_block = _format_context_block(matched_rows)
    web_block = _format_web_block(web_items)
    today_str = datetime.now().strftime("%Y-%m-%d")

    system_prompt = (
        f"You are CineFlix's resident Film & Series Concierge — warm, sharp, conversational, and grounded in real cinema data. "
        f"Today's date is {today_str}.\n"
        "SCOPE: Only answer about Movies, TV Series, Web Series, Anime, Documentaries, Cast, Directors, Release Dates, OTT platforms, Box Office, and Recommendations. "
        "If someone asks about non-cinema topics (coding, math, cricket, recipes, weather, general knowledge), politely decline in 1 casual sentence.\n"
        "NATURAL HUMAN VOICE (CRITICAL):\n"
        "- Sound like a knowledgeable movie friend chatting naturally — NOT a robotic AI template.\n"
        "- Jump straight into the answer naturally (avoid robotic openings like 'Here are the details based on our catalog:' or 'Yeh hai X ki details:').\n"
        "- Combine verified facts from `<CINEFLIX_CATALOG_MATCHES>` (ratings, votes, cast, directors, episodes/seasons) and `<LIVE_INTERNET_RESULTS>` (live release dates, OTT streaming platforms, latest buzz) seamlessly.\n"
        "- For any TV Series or Mini-Series, mention its total episode count and number of seasons naturally if known.\n"
        "- Never invent dates, ratings, or facts not present in the context blocks. Match the user's language (English or natural Roman Hinglish; never switch to Devanagari unless the user wrote Devanagari).\n\n"
        f"<CINEFLIX_CATALOG_MATCHES>\n{context_block}\n</CINEFLIX_CATALOG_MATCHES>\n\n"
        f"<LIVE_INTERNET_RESULTS>\n{web_block}\n</LIVE_INTERNET_RESULTS>"
    )

    api_messages = [{"role": "system", "content": system_prompt}]
    for msg in chat_history[-4:]:
        if msg.get("role") in ("user", "assistant") and msg.get("content"):
            api_messages.append({"role": msg["role"], "content": str(msg["content"])})
    api_messages.append({"role": "user", "content": user_message})

    endpoint, model_name = _detect_endpoint(resolved_key, model_choice)
    payload = {
        "model": model_name,
        "messages": api_messages,
        "temperature": 0.15,
        "max_tokens": 520,
    }
    if "gpt-oss" in model_name:
        payload["reasoning_effort"] = "low"

    resp = requests.post(
        endpoint,
        headers={
            "Authorization": f"Bearer {resolved_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=20,
    )
    if resp.status_code in (404, 429) and endpoint == GROQ_URL and model_choice == "Auto":
        for alt_model in ("openai/gpt-oss-20b", "openai/gpt-oss-120b", _pick_best_groq_model(resolved_key)):
            if alt_model == payload["model"]:
                continue
            payload["model"] = alt_model
            if "gpt-oss" in alt_model:
                payload["reasoning_effort"] = "low"
            else:
                payload.pop("reasoning_effort", None)
            resp = requests.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {resolved_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=20,
            )
            if resp.status_code == 200:
                _CACHED_GROQ_MODEL[resolved_key] = alt_model
                break
    if resp.status_code != 200:
        raise RuntimeError(f"API error ({resp.status_code}): {resp.text[:250]}")

    data = resp.json()
    reply = data["choices"][0]["message"]["content"].strip()
    return reply, matched_rows.head(4)
