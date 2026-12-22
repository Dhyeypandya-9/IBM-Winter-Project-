"""Automatic live + AI discovery, IMDb verification, and incremental dataset updater."""

from __future__ import annotations

import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

import numpy as np
import pandas as pd
import requests

if TYPE_CHECKING:
    import scipy.sparse as sp

from chatbot_engine import (
    GROQ_URL,
    XAI_URL,
    _detect_endpoint,
    _pick_best_groq_model,
    resolve_api_key,
)
from data_pipeline import (
    CACHE_CORE_PARQUET,
    CACHE_DIR,
    CACHE_PARQUET,
    CORE_COLUMNS,
    DATASET_PATH,
    METADATA_PATH,
    POSTER_CACHE_PATH,
    TFIDF_MATRIX_PATH,
    TFIDF_VEC_PATH,
    TITLE_TYPE_LABELS,
    _count_pipe_tokens,
    build_core_cache_from_df,
    build_search_cache_from_df,
    shorten_story,
)

SYNC_STATE_PATH = CACHE_DIR / "auto_sync_state.json"

CSV_COLUMNS = [
    "imdb_id",
    "title_type",
    "content_type",
    "title",
    "original_title",
    "is_adult",
    "start_year",
    "end_year",
    "runtime_minutes",
    "genres",
    "imdb_rating",
    "imdb_votes",
    "dataset_source",
    "dataset_downloaded_at_utc",
    "directors",
    "writers",
    "top_cast",
    "countries",
    "languages",
    "short_story",
]

ALLOWED_QIDS = {"movie", "tvSeries", "tvMiniSeries", "tvMovie"}
_SYNC_LOCK = threading.Lock()
_BG_RUNNING = False
_COOLDOWN_MODELS: dict[str, float] = {}


def _norm_title(title: str) -> str:
    clean = re.sub(r"\(\s*(?:19|20)\d{2}\s*\)\s*$", "", str(title or "").strip())
    return re.sub(r"[^a-z0-9]+", "", clean.lower())


def _clean_title(title: str) -> str:
    return re.sub(r"\s*\(\s*(?:19|20)\d{2}\s*\)\s*$", "", str(title or "")).strip()


def _parse_json_array(raw_text: str) -> list[dict]:
    txt = re.sub(r"<think>.*?</think>", "", str(raw_text or ""), flags=re.IGNORECASE | re.DOTALL).strip()
    if "```" in txt:
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()
    start = txt.find("[")
    end = txt.rfind("]")
    if start >= 0 and end > start:
        try:
            data = json.loads(txt[start : end + 1])
            if isinstance(data, list):
                return data
        except Exception:
            pass
    # Recover complete JSON objects even if array was truncated near max_tokens
    recovered: list[dict] = []
    for m in re.finditer(r"\{[^{}]*\}", txt):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and obj.get("title"):
                recovered.append(obj)
        except Exception:
            continue
    return recovered


def get_sync_state() -> dict:
    """Return persisted auto-sync status metadata."""
    if SYNC_STATE_PATH.exists():
        try:
            data = json.loads(SYNC_STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {
        "sync_id": 0,
        "last_sync_utc": "",
        "last_added_count": 0,
        "last_added_titles": [],
        "status": "idle",
        "message": "Ready for AI auto-sync",
    }


def _save_sync_state(state: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = CACHE_DIR / "auto_sync_state.tmp.json"
    tmp_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp_path, SYNC_STATE_PATH)


def should_auto_sync(max_age_hours: int = 24) -> bool:
    """Return True if dataset has not been auto-synced within max_age_hours."""
    state = get_sync_state()
    last_utc = str(state.get("last_sync_utc") or "").strip()
    if not last_utc:
        return True
    try:
        prev = datetime.fromisoformat(last_utc.replace("Z", "+00:00"))
        age_hours = (datetime.now(timezone.utc) - prev).total_seconds() / 3600.0
        return age_hours >= max_age_hours
    except Exception:
        return True


def _fetch_itunes_candidates() -> list[dict]:
    """Fetch current new/top movies from Apple iTunes US & India feeds."""
    candidates: list[dict] = []
    feeds = [
        ("https://itunes.apple.com/us/rss/topmovies/limit=25/json", "United States"),
        ("https://itunes.apple.com/in/rss/topmovies/limit=25/json", "India"),
    ]
    for url, default_country in feeds:
        try:
            resp = requests.get(url, timeout=6)
            if resp.status_code != 200:
                continue
            entries = (resp.json().get("feed") or {}).get("entry") or []
            if isinstance(entries, dict):
                entries = [entries]
            for entry in entries:
                raw_name = ((entry.get("im:name") or {}).get("label") or "").strip()
                title = _clean_title(raw_name)
                if not title:
                    continue
                rel = ((entry.get("im:releaseDate") or {}).get("label") or "").strip()[:10]
                yr = int(rel[:4]) if len(rel) >= 4 and rel[:4].isdigit() else None
                cat = ((entry.get("category") or {}).get("attributes") or {}).get("label") or ""
                summary = ((entry.get("summary") or {}).get("label") or "").strip()
                poster_imgs = entry.get("im:image") or []
                poster = ""
                if isinstance(poster_imgs, list) and poster_imgs:
                    poster = str((poster_imgs[-1] or {}).get("label") or "").strip()
                candidates.append(
                    {
                        "title": title,
                        "year": yr,
                        "title_type": "movie",
                        "content_type": "Movie",
                        "genres": cat,
                        "countries": default_country,
                        "release_date": rel,
                        "short_story": shorten_story(summary, max_chars=225),
                        "poster": poster,
                        "source": "iTunes Feed",
                    }
                )
        except Exception:
            continue
    return candidates


def _fetch_tvmaze_candidates() -> list[dict]:
    """Fetch current & newly premiering TV / Web series with IMDb IDs from TVMaze."""
    now_utc = datetime.now(timezone.utc)
    dates = [
        now_utc.strftime("%Y-%m-%d"),
        (now_utc + timedelta(days=1)).strftime("%Y-%m-%d"),
    ]
    urls = []
    for d_str in dates:
        urls.append(f"https://api.tvmaze.com/schedule/web?date={d_str}")
        urls.append(f"https://api.tvmaze.com/schedule?country=US&date={d_str}")
    seen_imdb: set[str] = set()
    candidates: list[dict] = []
    for url in urls:
        try:
            resp = requests.get(url, timeout=6)
            if resp.status_code != 200:
                continue
            items = resp.json()
            if not isinstance(items, list):
                continue
            for item in items:
                show = item.get("_embedded", {}).get("show") or item.get("show") or {}
                if not isinstance(show, dict):
                    continue
                imdb_id = str((show.get("externals") or {}).get("imdb") or "").strip()
                name = str(show.get("name") or "").strip()
                if not imdb_id or not name or imdb_id in seen_imdb:
                    continue
                seen_imdb.add(imdb_id)
                premiered = str(show.get("premiered") or "").strip()[:10]
                yr = int(premiered[:4]) if len(premiered) >= 4 and premiered[:4].isdigit() else None
                genres = ",".join(str(g).strip() for g in (show.get("genres") or []) if g)
                net = show.get("network") or show.get("webChannel") or {}
                country = str(((net.get("country") or {}).get("name")) or "").strip()
                network_name = str(net.get("name") or "").strip()
                lang = str(show.get("language") or "").strip()
                runtime = show.get("averageRuntime") or show.get("runtime")
                rating_avg = (show.get("rating") or {}).get("average")
                summary_raw = re.sub(r"<[^>]+>", "", str(show.get("summary") or "")).strip()
                img_obj = show.get("image") or {}
                poster = str(img_obj.get("medium") or img_obj.get("original") or "").strip()
                candidates.append(
                    {
                        "imdb_id": imdb_id,
                        "title": name,
                        "year": yr,
                        "title_type": "tvSeries",
                        "content_type": "TV Series",
                        "genres": genres,
                        "countries": country,
                        "languages": lang,
                        "directors": network_name,
                        "runtime_minutes": int(runtime) if isinstance(runtime, (int, float)) and runtime > 0 else None,
                        "imdb_rating": float(rating_avg) if isinstance(rating_avg, (int, float)) and rating_avg > 0 else None,
                        "release_date": premiered,
                        "short_story": shorten_story(summary_raw, max_chars=225),
                        "poster": poster,
                        "source": "TVMaze Schedule",
                    }
                )
        except Exception:
            continue
    return candidates


def _call_groq_json(prompt: str, system_prompt: str, api_key: str, max_tokens: int = 850) -> list[dict]:
    """Query Groq / xAI for structured JSON list of movies or metadata with rate-limit cooldown."""
    resolved = resolve_api_key(api_key)
    if not resolved:
        return []
    endpoint, primary_model = _detect_endpoint(resolved, "Auto")
    now_ts = datetime.now(timezone.utc).timestamp()
    models_to_try = [primary_model]
    if endpoint == GROQ_URL:
        for alt in ("openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"):
            if alt not in models_to_try:
                models_to_try.append(alt)
    models_to_try = [m for m in models_to_try if _COOLDOWN_MODELS.get(m, 0.0) <= now_ts] or models_to_try

    for model_name in models_to_try:
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": max_tokens,
        }
        if "gpt-oss" in model_name:
            payload["reasoning_effort"] = "low"
        try:
            resp = requests.post(
                endpoint,
                headers={"Authorization": f"Bearer {resolved}", "Content-Type": "application/json"},
                json=payload,
                timeout=10,
            )
            if resp.status_code in (404, 429):
                _COOLDOWN_MODELS[model_name] = now_ts + 600.0
                continue
            if resp.status_code != 200:
                return []
            content = resp.json()["choices"][0]["message"]["content"]
            parsed = _parse_json_array(content)
            if parsed:
                return parsed
        except Exception:
            continue
    return []


def _fetch_ai_candidates(api_key: str) -> list[dict]:
    """Ask Groq AI for recent & upcoming global/Indian releases to verify via IMDb."""
    now = datetime.now()
    yr_cur = now.year
    yr_next = yr_cur + 1
    sys_msg = (
        "You are a cinema release tracker. Return ONLY a valid JSON array of real, officially announced or recently "
        "released Movies and TV Series. Each object MUST have keys: title, year, content_type ('Movie' or 'TV Series'), "
        "genres (comma-separated), country, language, short_story (concise 1-2 sentence premise). Never invent fake titles."
    )
    user_msg = (
        f"List 18 real notable new or upcoming Movies and TV Series releasing between late {yr_cur} and {yr_next} "
        f"(include Hollywood, Indian/Bollywood/South Indian, Korean, and major OTT series)."
    )
    raw_items = _call_groq_json(user_msg, sys_msg, api_key, max_tokens=1100)
    out: list[dict] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        title = _clean_title(str(item.get("title") or ""))
        if not title:
            continue
        yr_raw = item.get("year")
        yr = int(yr_raw) if str(yr_raw or "").isdigit() else yr_cur
        ctype = "TV Series" if "series" in str(item.get("content_type") or "").lower() else "Movie"
        out.append(
            {
                "title": title,
                "year": yr,
                "title_type": "tvSeries" if ctype == "TV Series" else "movie",
                "content_type": ctype,
                "genres": str(item.get("genres") or "").strip(),
                "countries": str(item.get("country") or "").strip(),
                "languages": str(item.get("language") or "").strip(),
                "short_story": shorten_story(str(item.get("short_story") or ""), max_chars=225),
                "source": "AI Discovery",
            }
        )
    return out


def _verify_imdb_candidate(cand: dict) -> Optional[dict]:
    """Verify candidate against IMDb's live suggestion API so only real titles enter CSV."""
    title = cand.get("title", "").strip()
    if not title:
        return None
    preset_id = str(cand.get("imdb_id") or "").strip()

    try:
        if preset_id.startswith("tt"):
            url = f"https://v3.sg.media-imdb.com/suggestion/t/{preset_id}.json"
        else:
            slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
            if not slug:
                return None
            first = slug[0] if slug[0].isalnum() else "x"
            url = f"https://v3.sg.media-imdb.com/suggestion/{first}/{slug[:40]}.json"
        resp = requests.get(url, timeout=3.5)
        if resp.status_code != 200:
            return None
        entries = resp.json().get("d") or []
    except Exception:
        entries = []

    target_norm = _norm_title(title)
    target_yr = cand.get("year")
    best_entry = None

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        eid = str(entry.get("id") or "").strip()
        if not eid.startswith("tt"):
            continue
        qid = str(entry.get("qid") or "").strip()
        if qid and qid not in ALLOWED_QIDS:
            continue
        ename = str(entry.get("l") or "").strip()
        eyear = entry.get("y")
        if preset_id and eid == preset_id:
            best_entry = entry
            break
        if _norm_title(ename) == target_norm:
            if target_yr and isinstance(eyear, int) and abs(eyear - int(target_yr)) > 2:
                continue
            best_entry = entry
            break

    if best_entry is None and preset_id.startswith("tt"):
        # TVMaze already supplied a verified IMDb ID; accept cleanly
        yr = cand.get("year") or datetime.now().year
        merged = dict(cand)
        merged["imdb_id"] = preset_id
        merged["year"] = int(yr)
        return merged

    if best_entry is None:
        return None

    qid = str(best_entry.get("qid") or cand.get("title_type") or "movie").strip()
    if qid not in ALLOWED_QIDS:
        qid = "tvSeries" if cand.get("content_type") == "TV Series" else "movie"
    ctype = "TV Series" if qid in {"tvSeries", "tvMiniSeries"} else "Movie"
    eyear = best_entry.get("y") or cand.get("year") or datetime.now().year
    img_url = ((best_entry.get("i") or {}).get("imageUrl") or "").strip()
    if img_url and "._V1_." in img_url:
        img_url = img_url.replace("._V1_.", "._V1_UX440_.")
    stars = str(best_entry.get("s") or cand.get("top_cast") or "").strip()

    merged = dict(cand)
    merged.update(
        {
            "imdb_id": str(best_entry["id"]).strip(),
            "title": str(best_entry.get("l") or title).strip(),
            "title_type": qid,
            "content_type": ctype,
            "year": int(eyear),
            "top_cast": stars,
            "poster": img_url or str(cand.get("poster") or ""),
        }
    )
    return merged


def _enrich_missing_with_ai(records: list[dict], api_key: str) -> list[dict]:
    """Use one batched Groq JSON call to populate missing genres, country, language, and short story."""
    need = [
        r for r in records
        if not r.get("genres") or not r.get("countries") or not r.get("short_story")
    ]
    if not need or not resolve_api_key(api_key):
        return records

    mini = [
        {
            "imdb_id": r["imdb_id"],
            "title": r["title"],
            "year": r["year"],
            "content_type": r["content_type"],
            "known_genres": r.get("genres", ""),
            "known_country": r.get("countries", ""),
        }
        for r in need[:15]
    ]
    sys_msg = (
        "Fill missing metadata for these verified IMDb titles. Return ONLY a JSON array of objects with keys: "
        "imdb_id, genres (IMDb style like 'Action,Drama'), country, language, director, short_story (max 2 concise sentences)."
    )
    enriched = _call_groq_json(json.dumps(mini), sys_msg, api_key, max_tokens=1100)
    by_id = {str(x.get("imdb_id") or "").strip(): x for x in enriched if isinstance(x, dict)}

    for r in records:
        extra = by_id.get(r["imdb_id"])
        if not extra:
            continue
        if not r.get("genres") and extra.get("genres"):
            r["genres"] = str(extra["genres"]).strip()
        if not r.get("countries") and extra.get("country"):
            r["countries"] = str(extra["country"]).strip()
        if not r.get("languages") and extra.get("language"):
            r["languages"] = str(extra["language"]).strip()
        if not r.get("directors") and extra.get("director"):
            r["directors"] = str(extra["director"]).strip()
        if not r.get("short_story") and extra.get("short_story"):
            r["short_story"] = shorten_story(str(extra["short_story"]), max_chars=225)
    return records


def _build_parquet_rows(records: list[dict]) -> pd.DataFrame:
    """Build DataFrame matching movies_processed.parquet schema and dtypes."""
    rows: list[dict] = []
    for r in records:
        tt_type = str(r.get("title_type") or "movie")
        ctype = str(r.get("content_type") or "Movie")
        fmt_lbl = TITLE_TYPE_LABELS.get(tt_type, ctype)
        yr = pd.to_numeric(r.get("year"), errors="coerce")
        yr_disp = str(int(yr)) if pd.notna(yr) else "N/A"
        title = str(r["title"]).strip()
        genres_raw = [g.strip() for g in str(r.get("genres") or "").split(",") if g.strip()]
        genres_list = ", ".join(genres_raw) if genres_raw else "Uncategorized"
        genres_pipe = "|" + "|".join(genres_raw) + "|" if genres_raw else "|Uncategorized|"

        countries_raw = [c.strip() for c in str(r.get("countries") or "").split(",") if c.strip()]
        countries_list = ", ".join(countries_raw) if countries_raw else "Unknown"
        countries_pipe = "|" + "|".join(countries_raw) + "|" if countries_raw else "|Unknown|"

        rating_val = pd.to_numeric(r.get("imdb_rating"), errors="coerce")
        votes_val = int(r.get("imdb_votes") or 0)
        soup = f"{title} {title} {genres_list.replace(',', ' ')} {ctype} {fmt_lbl} {yr_disp}".lower()

        rows.append(
            {
                "imdb_id": str(r["imdb_id"]).strip(),
                "title": title,
                "original_title": title,
                "search_label": f"{title} ({yr_disp}) • {ctype}",
                "content_type": ctype,
                "title_type": tt_type,
                "format_label": fmt_lbl,
                "year": int(yr) if pd.notna(yr) else pd.NA,
                "end_year": pd.NA,
                "runtime_minutes": int(r["runtime_minutes"]) if r.get("runtime_minutes") else pd.NA,
                "genres_list": genres_list,
                "genres_pipe": genres_pipe,
                "imdb_rating": np.float32(rating_val) if pd.notna(rating_val) else np.float32(np.nan),
                "imdb_votes": np.int32(votes_val),
                "weighted_score": np.float32(rating_val * 0.85) if pd.notna(rating_val) else np.float32(0.0),
                "directors": str(r.get("directors") or "").strip(),
                "writers": "",
                "languages": str(r.get("languages") or "").strip(),
                "url": f"https://www.imdb.com/title/{str(r['imdb_id']).strip()}/",
                "soup": soup,
                "overview": shorten_story(str(r.get("short_story") or ""), max_chars=225),
                "tagline": "CineFlix AI Auto-Sync",
                "release_date": str(r.get("release_date") or "").strip(),
                "budget": np.int64(0),
                "revenue": np.int64(0),
                "countries_list": countries_list,
                "countries_pipe": countries_pipe,
                "cast": str(r.get("top_cast") or "").strip(),
            }
        )

    new_df = pd.DataFrame(rows)
    new_df["search_label"] = new_df["search_label"].astype("string")
    new_df["soup"] = new_df["soup"].astype("string")
    for col in ("year", "end_year", "runtime_minutes"):
        new_df[col] = pd.to_numeric(new_df[col], errors="coerce").astype("Int32")
    new_df["imdb_rating"] = new_df["imdb_rating"].astype(np.float32)
    new_df["imdb_votes"] = new_df["imdb_votes"].astype(np.int32)
    new_df["weighted_score"] = new_df["weighted_score"].astype(np.float32)
    for col in ("budget", "revenue"):
        new_df[col] = new_df[col].astype("int64")
    return new_df


def _append_to_csv_and_cache(
    new_records: list[dict],
    df_existing: Optional[pd.DataFrame] = None,
    tfidf_vec: Optional[object] = None,
    tfidf_matrix: Optional[sp.csr_matrix] = None,
) -> tuple[int, list[dict]]:
    """Append verified new titles to cineflix_movies_series.csv and update caches incrementally."""
    if not new_records or not CACHE_PARQUET.exists():
        return 0, []

    if df_existing is None:
        df_existing = pd.read_parquet(CACHE_PARQUET)
    existing_ids = set(df_existing["imdb_id"].astype(str))
    existing_norm_pairs = {
        (_norm_title(str(t)), int(y) if pd.notna(y) else 0)
        for t, y in zip(df_existing["title"], df_existing["year"])
    }

    unique_records: list[dict] = []
    seen_batch_ids: set[str] = set()
    for r in new_records:
        iid = str(r["imdb_id"]).strip()
        n_pair = (_norm_title(r["title"]), int(r["year"]))
        if not iid or iid in existing_ids or iid in seen_batch_ids or n_pair in existing_norm_pairs:
            continue
        seen_batch_ids.add(iid)
        unique_records.append(r)

    if not unique_records:
        return 0, []

    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # 1. Append cleanly to cineflix_movies_series.csv
    if DATASET_PATH.exists():
        csv_rows = [
            {
                "imdb_id": r["imdb_id"],
                "title_type": r["title_type"],
                "content_type": r["content_type"],
                "title": r["title"],
                "original_title": r["title"],
                "is_adult": 0,
                "start_year": r["year"],
                "end_year": "",
                "runtime_minutes": r.get("runtime_minutes") or "",
                "genres": r.get("genres") or "",
                "imdb_rating": r.get("imdb_rating") if r.get("imdb_rating") is not None else "",
                "imdb_votes": r.get("imdb_votes") or "",
                "dataset_source": f"CineFlix AI Auto-Sync ({r.get('source', 'Live')})",
                "dataset_downloaded_at_utc": now_utc,
                "directors": r.get("directors") or "",
                "writers": "",
                "top_cast": r.get("top_cast") or "",
                "countries": r.get("countries") or "",
                "languages": r.get("languages") or "",
                "short_story": r.get("short_story") or "",
            }
            for r in unique_records
        ]
        csv_df = pd.DataFrame(csv_rows, columns=CSV_COLUMNS)
        with open(DATASET_PATH, "rb") as f_chk:
            f_chk.seek(0, os.SEEK_END)
            needs_nl = False
            if f_chk.tell() > 0:
                f_chk.seek(-1, os.SEEK_END)
                needs_nl = f_chk.read(1) != b"\n"
        with open(DATASET_PATH, "a", encoding="utf-8", newline="") as f_out:
            if needs_nl:
                f_out.write("\n")
            csv_df.to_csv(f_out, header=False, index=False)

    # 2. Incrementally append to movies_processed.parquet & movies_core.parquet
    new_parq_df = _build_parquet_rows(unique_records)[df_existing.columns]
    updated_df = pd.concat([df_existing, new_parq_df], ignore_index=True)
    tmp_parq = CACHE_DIR / "movies_processed.tmp.parquet"
    updated_df.to_parquet(tmp_parq, index=False, compression="snappy")
    os.replace(tmp_parq, CACHE_PARQUET)
    build_core_cache_from_df(updated_df)
    build_search_cache_from_df(updated_df)

    # 3. Incrementally stack TF-IDF matrix without retraining 1.07M rows
    import joblib
    import scipy.sparse as sp

    if tfidf_vec is None and TFIDF_VEC_PATH.exists():
        tfidf_vec = joblib.load(TFIDF_VEC_PATH)
    if tfidf_matrix is None and TFIDF_MATRIX_PATH.exists():
        tfidf_matrix = sp.load_npz(TFIDF_MATRIX_PATH)
    if tfidf_vec is not None and tfidf_matrix is not None and tfidf_matrix.shape[0] == len(df_existing):
        new_mat = tfidf_vec.transform(new_parq_df["soup"].fillna(""))
        stacked = sp.vstack([tfidf_matrix, new_mat], format="csr")
        tmp_npz = CACHE_DIR / "tfidf_matrix.tmp.npz"
        sp.save_npz(tmp_npz, stacked, compressed=False)
        os.replace(tmp_npz, TFIDF_MATRIX_PATH)

    # 4. Update metadata.json
    valid_years = updated_df["year"].dropna()
    metadata = {
        "total_titles": int(len(updated_df)),
        "rated_titles": int(updated_df["imdb_rating"].notna().sum()),
        "year_min": int(valid_years.min()) if len(valid_years) else 1950,
        "year_max": int(valid_years.max()) if len(valid_years) else 2027,
        "genres": [g for g in _count_pipe_tokens(updated_df["genres_pipe"]) if g != "Uncategorized"],
        "countries": [c for c in _count_pipe_tokens(updated_df["countries_pipe"]) if c != "Unknown"],
        "content_types": updated_df["content_type"].value_counts().index.tolist(),
        "format_labels": updated_df["format_label"].value_counts().index.tolist(),
    }
    tmp_meta = CACHE_DIR / "metadata.tmp.json"
    tmp_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(tmp_meta, METADATA_PATH)

    # 5. Pre-warm poster_cache.json for new titles
    poster_cache: dict = {}
    if POSTER_CACHE_PATH.exists():
        try:
            poster_cache = json.loads(POSTER_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            poster_cache = {}
    changed_posters = False
    for r in unique_records:
        p_url = str(r.get("poster") or "").strip()
        if p_url:
            poster_cache[r["imdb_id"]] = {
                "poster": p_url,
                "stars": str(r.get("top_cast") or ""),
                "span": str(r["year"]),
            }
            changed_posters = True
    if changed_posters:
        tmp_post = CACHE_DIR / "poster_cache.tmp.json"
        tmp_post.write_text(json.dumps(poster_cache), encoding="utf-8")
        os.replace(tmp_post, POSTER_CACHE_PATH)

    return len(unique_records), unique_records


def sync_new_movies_and_series(
    api_key: str = "",
    status_callback: Optional[Callable[[str], None]] = None,
    df_existing: Optional[pd.DataFrame] = None,
    tfidf_vec: Optional[object] = None,
    tfidf_matrix: Optional[sp.csr_matrix] = None,
) -> dict:
    """Discover new movies/series via Live Feeds + AI, verify via IMDb, and append to dataset."""
    with _SYNC_LOCK:
        prev_state = get_sync_state()
        prev_sync_id = int(prev_state.get("sync_id") or 0)
        resolved_key = resolve_api_key(api_key)

        if status_callback:
            status_callback("Checking live iTunes, TVMaze & AI new release feeds...")

        with ThreadPoolExecutor(max_workers=3) as pool:
            f_itunes = pool.submit(_fetch_itunes_candidates)
            f_tvmaze = pool.submit(_fetch_tvmaze_candidates)
            f_ai = pool.submit(_fetch_ai_candidates, resolved_key)
            ai_list = f_ai.result()
            tv_list = f_tvmaze.result()
            it_list = f_itunes.result()
            raw_candidates = ai_list + tv_list + it_list

        # Pre-filter against known IMDb IDs & (normalized_title, year) pairs
        existing_ids: set[str] = set()
        existing_pairs: set[tuple[str, int]] = set()
        if df_existing is not None:
            existing_ids = set(df_existing["imdb_id"].astype(str))
            existing_pairs = {
                (_norm_title(str(t)), int(y) if pd.notna(y) else 0)
                for t, y in zip(df_existing["title"], df_existing["year"])
            }
        elif CACHE_PARQUET.exists():
            try:
                ex_df = pd.read_parquet(CACHE_PARQUET, columns=["imdb_id", "title", "year"])
                existing_ids = set(ex_df["imdb_id"].astype(str))
                existing_pairs = {
                    (_norm_title(str(t)), int(y) if pd.notna(y) else 0)
                    for t, y in zip(ex_df["title"], ex_df["year"])
                }
            except Exception:
                pass

        min_release_year = datetime.now().year - 2
        to_verify: list[dict] = []
        seen_pairs: set[tuple[str, int]] = set()
        for c in raw_candidates:
            cid = str(c.get("imdb_id") or "").strip()
            nt = _norm_title(c.get("title", ""))
            yr_val = int(c["year"]) if c.get("year") else 0
            if not nt:
                continue
            if yr_val and yr_val < min_release_year:
                continue
            if cid and cid in existing_ids:
                continue
            if not cid and (nt, yr_val) in existing_pairs:
                continue
            if (nt, yr_val) in seen_pairs and not cid:
                continue
            seen_pairs.add((nt, yr_val))
            to_verify.append(c)
            if len(to_verify) >= 25:
                break

        if status_callback:
            status_callback(f"Verifying {len(to_verify)} new candidates with IMDb...")

        verified: list[dict] = []
        if to_verify:
            with ThreadPoolExecutor(max_workers=10) as pool:
                for res in pool.map(_verify_imdb_candidate, to_verify):
                    if res and res["imdb_id"] not in existing_ids and int(res.get("year") or 0) >= min_release_year:
                        verified.append(res)

        if verified and status_callback:
            status_callback(f"Enriching {len(verified)} verified titles with AI metadata...")

        enriched = _enrich_missing_with_ai(verified, resolved_key)
        added_count, added_records = _append_to_csv_and_cache(
            enriched,
            df_existing=df_existing,
            tfidf_vec=tfidf_vec,
            tfidf_matrix=tfidf_matrix,
        )
        added_titles = [f"{r['title']} ({r['year']})" for r in added_records[:10]]
        added_ids = [str(r["imdb_id"]) for r in added_records[:12]]

        now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        new_state = {
            "sync_id": prev_sync_id + (1 if added_count > 0 else 0),
            "last_sync_utc": now_utc,
            "last_added_count": added_count,
            "last_added_titles": added_titles,
            "last_added_ids": added_ids,
            "checked_candidates": len(raw_candidates),
            "status": "ok",
            "message": (
                f"Auto-added {added_count} new titles to dataset!"
                if added_count > 0
                else "Dataset is already up to date with latest releases."
            ),
        }
        _save_sync_state(new_state)
        return new_state


def trigger_background_auto_sync(api_key: str = "", max_age_hours: int = 24) -> bool:
    """Launch a non-blocking background auto-sync once per max_age_hours."""
    global _BG_RUNNING
    if _BG_RUNNING or not should_auto_sync(max_age_hours=max_age_hours):
        return False

    def _worker() -> None:
        global _BG_RUNNING
        _BG_RUNNING = True
        try:
            sync_new_movies_and_series(api_key=api_key)
        except Exception:
            pass
        finally:
            _BG_RUNNING = False

    threading.Thread(target=_worker, daemon=True, name="CineFlixAutoSync").start()
    return True
