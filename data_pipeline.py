"""Data preprocessing, caching, poster resolution, and recommendation engine for CineFlix."""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

import numpy as np
import pandas as pd
import requests

if TYPE_CHECKING:
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "cineflix_movies_series.csv"
CACHE_DIR = BASE_DIR / ".cineflix_cache"
CACHE_PARQUET = CACHE_DIR / "movies_processed.parquet"
CACHE_CORE_PARQUET = CACHE_DIR / "movies_core.parquet"
CACHE_SEARCH_PARQUET = CACHE_DIR / "movies_search.parquet"
ENRICH_PARQUET = CACHE_DIR / "enrichment.parquet"
TFIDF_MATRIX_PATH = CACHE_DIR / "tfidf_matrix.npz"
TFIDF_VEC_PATH = CACHE_DIR / "tfidf_vectorizer.joblib"
METADATA_PATH = CACHE_DIR / "metadata.json"
POSTER_CACHE_PATH = CACHE_DIR / "poster_cache.json"
TRAILER_CACHE_PATH = CACHE_DIR / "trailer_cache.json"
SERIES_CACHE_PATH = CACHE_DIR / "series_meta_cache.json"
WATCHLIST_PATH = CACHE_DIR / "watchlist.json"

CORE_COLUMNS = [
    "imdb_id",
    "title",
    "content_type",
    "format_label",
    "year",
    "genres_list",
    "genres_pipe",
    "countries_list",
    "countries_pipe",
    "imdb_rating",
    "imdb_votes",
    "weighted_score",
    "tagline",
]

REQUIRED_COLUMNS = [
    "imdb_id",
    "title_type",
    "content_type",
    "title",
    "original_title",
    "start_year",
    "end_year",
    "runtime_minutes",
    "genres",
    "imdb_rating",
    "imdb_votes",
    "directors",
    "writers",
    "top_cast",
    "countries",
    "languages",
    "short_story",
]

TITLE_TYPE_LABELS = {
    "movie": "Movie",
    "tvSeries": "TV Series",
    "tvMovie": "TV Movie",
    "tvMiniSeries": "Mini-Series",
}


def shorten_story(text: object, max_chars: int = 225) -> str:
    """Shorten a movie/series storyline cleanly to 2-3 concise sentences."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned or len(cleaned) <= max_chars:
        return cleaned
    snippet = cleaned[:max_chars]
    last_end = max(snippet.rfind(". "), snippet.rfind("! "), snippet.rfind("? "))
    if last_end >= int(max_chars * 0.50):
        return snippet[: last_end + 1].strip()
    last_space = snippet.rfind(" ")
    if last_space > 0:
        return snippet[:last_space].rstrip(",;:- ") + "..."
    return snippet + "..."


def _parse_genres(raw: object) -> list[str]:
    """Split comma-separated genres string into clean tokens."""
    if not isinstance(raw, str) or not raw.strip() or raw.strip() == r"\N":
        return []
    return [g.strip() for g in raw.split(",") if g.strip() and g.strip() != r"\N"]


def _compute_weighted_ratings(ratings: pd.Series, counts: pd.Series) -> pd.Series:
    """Compute IMDb Bayesian weighted rating balancing score and vote volume."""
    valid_mask = ratings.notna() & (counts > 0)
    if valid_mask.sum() == 0:
        return pd.Series(0.0, index=ratings.index, dtype=np.float32)

    mean_c = float(ratings[valid_mask].mean())
    m_threshold = float(max(5000.0, counts[valid_mask].quantile(0.85)))

    r = ratings.fillna(mean_c).astype(np.float64)
    v = counts.fillna(0).astype(np.float64)
    wr = (v / (v + m_threshold)) * r + (m_threshold / (v + m_threshold)) * mean_c
    wr = np.where(ratings.notna(), wr, 0.0)
    return pd.Series(wr, index=ratings.index, dtype=np.float32)


def _count_pipe_tokens(series: pd.Series) -> list[str]:
    counter: Counter[str] = Counter()
    for val in series.dropna():
        for tok in str(val).split("|"):
            tok = tok.strip()
            if tok:
                counter[tok] += 1
    return [tok for tok, _ in counter.most_common()]


def build_cache(progress_callback: Optional[Callable[[str, float], None]] = None) -> tuple[pd.DataFrame, dict]:
    """Read cineflix_movies_series.csv, engineer features, and save fast Parquet cache."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset file not found: {DATASET_PATH}")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if progress_callback:
        progress_callback("Reading cineflix_movies_series.csv (1.07M movies & series)...", 0.20)

    df = pd.read_csv(
        DATASET_PATH,
        usecols=lambda c: c in set(REQUIRED_COLUMNS),
        low_memory=False,
    )
    df = df[df["title"].notna() & df["imdb_id"].notna()].copy()
    df["title"] = df["title"].astype(str).str.strip()
    df["imdb_id"] = df["imdb_id"].astype(str).str.strip()
    df = df[(df["title"] != "") & (df["imdb_id"] != "")].reset_index(drop=True)

    for opt_col in ["directors", "writers", "top_cast", "countries", "languages", "short_story"]:
        if opt_col not in df.columns:
            df[opt_col] = ""
        df[opt_col] = df[opt_col].fillna("").astype(str).str.strip()

    if progress_callback:
        progress_callback("Processing genres, years, runtimes & content types...", 0.50)

    df["original_title"] = df["original_title"].fillna(df["title"]).astype(str).str.strip()
    df["content_type"] = df["content_type"].fillna("Movie").astype(str).str.strip()
    df["title_type"] = df["title_type"].fillna("movie").astype(str).str.strip()
    df["format_label"] = df["title_type"].map(TITLE_TYPE_LABELS).fillna(df["content_type"])

    df["year"] = pd.to_numeric(df["start_year"], errors="coerce").astype("Int32")
    df["end_year"] = pd.to_numeric(df["end_year"], errors="coerce").astype("Int32")
    df["runtime_minutes"] = pd.to_numeric(df["runtime_minutes"], errors="coerce").astype("Int32")

    genres_parsed = [_parse_genres(v) for v in df["genres"]]
    df["genres_list"] = [", ".join(g) if g else "Uncategorized" for g in genres_parsed]
    df["genres_pipe"] = ["|" + "|".join(g) + "|" if g else "|Uncategorized|" for g in genres_parsed]

    df["imdb_rating"] = pd.to_numeric(df["imdb_rating"], errors="coerce").astype(np.float32)
    df["imdb_votes"] = pd.to_numeric(df["imdb_votes"], errors="coerce").fillna(0).astype(np.int32)
    df["weighted_score"] = _compute_weighted_ratings(df["imdb_rating"], df["imdb_votes"])

    df["url"] = "https://www.imdb.com/title/" + df["imdb_id"] + "/"
    year_disp = df["year"].astype("string").fillna("N/A")
    df["search_label"] = df["title"] + " (" + year_disp + ") • " + df["content_type"]

    # Combined semantic corpus for TF-IDF similarity
    df["soup"] = (
        df["title"]
        + " "
        + df["original_title"]
        + " "
        + df["genres_list"].str.replace(",", " ", regex=False)
        + " "
        + df["content_type"]
        + " "
        + df["format_label"]
        + " "
        + year_disp
    ).str.lower()

    keep_cols = [
        "imdb_id",
        "title",
        "original_title",
        "search_label",
        "content_type",
        "title_type",
        "format_label",
        "year",
        "end_year",
        "runtime_minutes",
        "genres_list",
        "genres_pipe",
        "imdb_rating",
        "imdb_votes",
        "weighted_score",
        "directors",
        "writers",
        "top_cast",
        "countries",
        "languages",
        "short_story",
        "url",
        "soup",
    ]
    out_df = df[keep_cols].copy()
    if ENRICH_PARQUET.exists():
        enr = pd.read_parquet(ENRICH_PARQUET)
        enr = enr.rename(
            columns={
                "countries": "enr_countries",
                "languages": "enr_languages",
                "directors": "enr_directors",
                "cast": "enr_cast",
            }
        )
        out_df = out_df.merge(enr, on="imdb_id", how="left")
        c_final = out_df["countries"].where(out_df["countries"] != "", out_df["enr_countries"].fillna(""))
        out_df["countries_list"] = c_final.apply(lambda s: s if s.strip() else "Unknown")
        out_df["countries_pipe"] = out_df["countries_list"].apply(
            lambda s: "|" + "|".join(x.strip() for x in s.split(",") if x.strip()) + "|" if s != "Unknown" else "|Unknown|"
        )
        out_df["languages"] = out_df["languages"].where(out_df["languages"] != "", out_df["enr_languages"].fillna(""))
        out_df["directors"] = out_df["directors"].where(out_df["directors"] != "", out_df["enr_directors"].fillna(""))
        out_df["cast"] = out_df["top_cast"].where(out_df["top_cast"] != "", out_df["enr_cast"].fillna(""))
        out_df["overview"] = out_df["short_story"].where(
            out_df["short_story"] != "",
            out_df["overview"].fillna("").astype(str).apply(shorten_story),
        )
        for col in ["tagline", "release_date"]:
            out_df[col] = out_df[col].fillna("").astype(str)
        for col in ["budget", "revenue"]:
            out_df[col] = pd.to_numeric(out_df[col], errors="coerce").fillna(0).astype("int64")
        out_df = out_df.drop(
            columns=["countries", "short_story", "top_cast", "enr_countries", "enr_languages", "enr_directors", "enr_cast"],
            errors="ignore",
        )
    else:
        out_df["countries_list"] = out_df["countries"].apply(lambda s: s if s.strip() else "Unknown")
        out_df["countries_pipe"] = out_df["countries_list"].apply(
            lambda s: "|" + "|".join(x.strip() for x in s.split(",") if x.strip()) + "|" if s != "Unknown" else "|Unknown|"
        )
        out_df["cast"] = out_df["top_cast"]
        out_df["overview"] = out_df["short_story"]
        for col in ["tagline", "release_date"]:
            out_df[col] = ""
        for col in ["budget", "revenue"]:
            out_df[col] = np.int64(0)
        out_df = out_df.drop(columns=["countries", "short_story", "top_cast"], errors="ignore")

    if progress_callback:
        progress_callback("Saving compressed Parquet cache...", 0.85)

    out_df.to_parquet(CACHE_PARQUET, index=False, compression="snappy")
    build_core_cache_from_df(out_df)
    build_search_cache_from_df(out_df)

    genres_sorted = [g for g in _count_pipe_tokens(out_df["genres_pipe"]) if g != "Uncategorized"]
    countries_sorted = [c for c in _count_pipe_tokens(out_df["countries_pipe"]) if c != "Unknown"]
    content_types_sorted = out_df["content_type"].value_counts().index.tolist()
    format_labels_sorted = out_df["format_label"].value_counts().index.tolist()
    valid_years = out_df["year"].dropna()

    metadata = {
        "total_titles": int(len(out_df)),
        "rated_titles": int(out_df["imdb_rating"].notna().sum()),
        "year_min": int(valid_years.min()) if len(valid_years) else 1950,
        "year_max": int(valid_years.max()) if len(valid_years) else 2026,
        "genres": genres_sorted,
        "countries": countries_sorted,
        "content_types": content_types_sorted,
        "format_labels": format_labels_sorted,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if progress_callback:
        progress_callback("Dataset cache ready!", 1.0)

    return out_df, metadata


def build_core_cache_from_df(full_df: pd.DataFrame) -> pd.DataFrame:
    """Save lean ~39 MB core index for sub-3s Streamlit cold startup."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    core_df = full_df[CORE_COLUMNS].copy()
    for cat_col in ("content_type", "format_label", "tagline"):
        core_df[cat_col] = core_df[cat_col].astype("category")
    core_df.to_parquet(CACHE_CORE_PARQUET, index=False, compression="snappy")
    return core_df


def build_search_cache_from_df(full_df: pd.DataFrame) -> pd.DataFrame:
    """Build 2-column normalized search index (title_norm, people_low) for sub-200ms search."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t_norm = _normalize_title_series(full_df["title"])
    dirs = full_df["directors"].fillna("").astype(str) if "directors" in full_df.columns else pd.Series("", index=full_df.index)
    cast = full_df["cast"].fillna("").astype(str) if "cast" in full_df.columns else pd.Series("", index=full_df.index)
    people = (dirs + " " + cast).str.lower()
    search_df = pd.DataFrame({"title_norm": t_norm, "people_low": people})
    search_df.to_parquet(CACHE_SEARCH_PARQUET, index=False, compression="snappy")
    return search_df


def load_search_data() -> pd.DataFrame:
    """Load compact 2-column search index without touching 244MB movies_processed.parquet."""
    if CACHE_SEARCH_PARQUET.exists():
        return pd.read_parquet(CACHE_SEARCH_PARQUET)
    if CACHE_PARQUET.exists():
        sub_df = pd.read_parquet(CACHE_PARQUET, columns=["title", "directors", "cast"])
        return build_search_cache_from_df(sub_df)
    full_df, _ = build_cache()
    return build_search_cache_from_df(full_df)


def load_tfidf_only() -> tuple[Any, Any]:
    """Load cached TF-IDF vectorizer & matrix directly without reading 244MB parquet."""
    import joblib
    import scipy.sparse as sp

    if TFIDF_MATRIX_PATH.exists() and TFIDF_VEC_PATH.exists():
        vec = joblib.load(TFIDF_VEC_PATH)
        mat = sp.load_npz(TFIDF_MATRIX_PATH)
        return vec, mat
    full_df, _ = load_and_prepare_data()
    return load_or_build_tfidf(full_df)


def load_core_data(
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> tuple[pd.DataFrame, dict]:
    """Load lean ~39 MB core Parquet + metadata JSON for fast app startup."""
    if CACHE_CORE_PARQUET.exists() and METADATA_PATH.exists():
        df_core = pd.read_parquet(CACHE_CORE_PARQUET)
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        return df_core, metadata
    if CACHE_PARQUET.exists() and METADATA_PATH.exists():
        full_df = pd.read_parquet(CACHE_PARQUET, columns=CORE_COLUMNS)
        df_core = build_core_cache_from_df(full_df)
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        return df_core, metadata
    full_df, metadata = build_cache(progress_callback=progress_callback)
    return full_df[CORE_COLUMNS].copy(), metadata


def fetch_single_title_details(imdb_id: str, fallback_row: pd.Series) -> pd.Series:
    """Fetch complete 28-column details for a single clicked poster via Parquet filter pushdown."""
    tt_id = str(imdb_id or "").strip()
    if tt_id and CACHE_PARQUET.exists():
        try:
            hit = pd.read_parquet(CACHE_PARQUET, filters=[("imdb_id", "==", tt_id)])
            if not hit.empty:
                return hit.iloc[0]
        except Exception:
            pass
    return fallback_row


def load_and_prepare_data(
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> tuple[pd.DataFrame, dict]:
    if CACHE_PARQUET.exists() and METADATA_PATH.exists():
        if progress_callback:
            progress_callback("Loading CineFlix high-speed index...", 0.5)
        df = pd.read_parquet(CACHE_PARQUET)
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        if progress_callback:
            progress_callback("Loaded dataset index!", 1.0)
        return df, metadata
    return build_cache(progress_callback=progress_callback)


def load_or_build_tfidf(
    df: pd.DataFrame,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> tuple[Any, Any]:
    import joblib
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import TfidfVectorizer

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if TFIDF_MATRIX_PATH.exists() and TFIDF_VEC_PATH.exists():
        if progress_callback:
            progress_callback("Loading TF-IDF recommendation vectors...", 0.6)
        vec = joblib.load(TFIDF_VEC_PATH)
        mat = sp.load_npz(TFIDF_MATRIX_PATH)
        if mat.shape[0] == len(df):
            if progress_callback:
                progress_callback("Recommendation engine online!", 1.0)
            return vec, mat

    if progress_callback:
        progress_callback("Training TF-IDF vectors across 1.07M movies & series...", 0.4)

    vec = TfidfVectorizer(
        max_features=20000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=3,
        dtype=np.float32,
    )
    mat = vec.fit_transform(df["soup"].fillna(""))

    if progress_callback:
        progress_callback("Saving TF-IDF sparse index...", 0.85)

    joblib.dump(vec, TFIDF_VEC_PATH, compress=3)
    sp.save_npz(TFIDF_MATRIX_PATH, mat)

    if progress_callback:
        progress_callback("Recommendation engine ready!", 1.0)

    return vec, mat


def apply_filters(
    df: pd.DataFrame,
    selected_genres: list[str] | None = None,
    selected_countries: list[str] | None = None,
    selected_content_types: list[str] | None = None,
    selected_formats: list[str] | None = None,
    year_range: tuple[int, int] | None = None,
    min_rating: float = 0.0,
    min_votes: int = 0,
    include_ai_synced: bool = False,
) -> pd.DataFrame:
    """Filter movies & TV series by genre, country, content type, format, year, rating, and votes."""
    mask = np.ones(len(df), dtype=bool)

    if selected_content_types:
        mask &= df["content_type"].isin(selected_content_types).to_numpy()

    if selected_formats:
        mask &= df["format_label"].isin(selected_formats).to_numpy()

    if year_range is not None:
        y_min, y_max = year_range
        years = df["year"]
        mask &= ((years >= y_min) & (years <= y_max)).fillna(False).to_numpy()

    ai_mask = (
        (df["tagline"] == "CineFlix AI Auto-Sync").to_numpy()
        if include_ai_synced and "tagline" in df.columns
        else None
    )

    if min_rating > 0.0:
        rat_ok = (df["imdb_rating"].fillna(0.0) >= min_rating).to_numpy()
        mask &= (rat_ok | ai_mask) if ai_mask is not None else rat_ok

    if min_votes > 0:
        vote_ok = (df["imdb_votes"] >= min_votes).to_numpy()
        mask &= (vote_ok | ai_mask) if ai_mask is not None else vote_ok

    if selected_genres:
        pattern = "|".join(re.escape(f"|{g}|") for g in selected_genres)
        mask &= df["genres_pipe"].str.contains(pattern, regex=True).to_numpy()

    if selected_countries and "countries_pipe" in df.columns:
        pattern = "|".join(re.escape(f"|{c}|") for c in selected_countries)
        mask &= df["countries_pipe"].str.contains(pattern, regex=True).to_numpy()

    return df.loc[mask]


def smart_filter_selection(
    df: pd.DataFrame,
    selected_genres: list[str] | None = None,
    selected_countries: list[str] | None = None,
    selected_content_types: list[str] | None = None,
    selected_formats: list[str] | None = None,
    year_range: tuple[int, int] | None = None,
    min_rating: float = 0.0,
    min_votes: int = 1000,
    include_ai_synced: bool = False,
    has_narrow_selection: bool = False,
) -> tuple[pd.DataFrame, str]:
    """Filter strictly by user selections, relaxing vote/unrated floor if narrow selection is sparse."""
    res = apply_filters(
        df,
        selected_genres=selected_genres,
        selected_countries=selected_countries,
        selected_content_types=selected_content_types,
        selected_formats=selected_formats,
        year_range=year_range,
        min_rating=min_rating,
        min_votes=min_votes,
        include_ai_synced=include_ai_synced,
    )
    if not has_narrow_selection or len(res) >= 12:
        return res, ""

    if min_votes > 100:
        res_100 = apply_filters(
            df,
            selected_genres=selected_genres,
            selected_countries=selected_countries,
            selected_content_types=selected_content_types,
            selected_formats=selected_formats,
            year_range=year_range,
            min_rating=min_rating,
            min_votes=100,
            include_ai_synced=include_ai_synced,
        )
        if len(res_100) > len(res):
            res = res_100

    if len(res) < 12 and min_votes > 0:
        res_0 = apply_filters(
            df,
            selected_genres=selected_genres,
            selected_countries=selected_countries,
            selected_content_types=selected_content_types,
            selected_formats=selected_formats,
            year_range=year_range,
            min_rating=min_rating,
            min_votes=0,
            include_ai_synced=include_ai_synced,
        )
        if len(res_0) > len(res):
            res = res_0

    note = ""
    if len(res) == 0 and min_rating <= 6.5:
        res_unrated = apply_filters(
            df,
            selected_genres=selected_genres,
            selected_countries=selected_countries,
            selected_content_types=selected_content_types,
            selected_formats=selected_formats,
            year_range=year_range,
            min_rating=0.0,
            min_votes=0,
            include_ai_synced=True,
        )
        if not res_unrated.empty:
            res = res_unrated
            note = "including unrated/new releases"

    return res, note


def _sort_candidates_by_preference(
    candidates: pd.DataFrame,
    sort_by: str,
    has_multi_pref: bool,
) -> pd.DataFrame:
    """Sort candidate frame by user-selected sort mode with multi-selection tie-breaker."""
    if sort_by == "Highest IMDb Rating":
        sort_cols = ["multi_match", "imdb_rating", "imdb_votes"] if has_multi_pref else ["imdb_rating", "imdb_votes"]
    elif sort_by == "Most Popular (Votes)":
        sort_cols = ["multi_match", "imdb_votes", "imdb_rating"] if has_multi_pref else ["imdb_votes", "imdb_rating"]
    elif sort_by == "Newest Releases":
        sort_cols = ["multi_match", "year", "weighted_score"] if has_multi_pref else ["year", "weighted_score"]
    else:
        sort_cols = ["multi_match", "weighted_score", "imdb_votes"] if has_multi_pref else ["weighted_score", "imdb_votes"]
    return candidates.sort_values(by=sort_cols, ascending=[False] * len(sort_cols), na_position="last")


def _normalize_title_series(series: pd.Series) -> pd.Series:
    """Normalize titles in vectorized form (fold dotted initials & punctuation like K.G.F -> kgf)."""
    return (
        series.astype(str)
        .str.lower()
        .str.replace(r"(?<=\b[a-z0-9])\.(?=[a-z0-9]\b)", "", regex=True)
        .str.replace(r"[^a-z0-9]+", " ", regex=True)
        .str.strip()
    )


def _compute_multi_match(
    frame: pd.DataFrame,
    selected_genres: list[str] | None,
    selected_countries: list[str] | None,
) -> np.ndarray:
    multi_score = np.zeros(len(frame), dtype=np.float32)
    if selected_genres and len(selected_genres) > 1:
        g_hits = np.zeros(len(frame), dtype=np.float32)
        for g in selected_genres:
            g_hits += frame["genres_pipe"].str.contains(f"|{g}|", regex=False).to_numpy(dtype=np.float32)
        multi_score += g_hits / float(len(selected_genres))
    if selected_countries and len(selected_countries) > 1 and "countries_pipe" in frame.columns:
        c_hits = np.zeros(len(frame), dtype=np.float32)
        for c in selected_countries:
            c_hits += frame["countries_pipe"].str.contains(f"|{c}|", regex=False).to_numpy(dtype=np.float32)
        multi_score += c_hits / float(len(selected_countries))
    return multi_score


def search_movies_fast(
    core_df: pd.DataFrame,
    search_meta: pd.DataFrame,
    filtered_indices: np.ndarray,
    query: str,
    sort_by: str = "Smart Recommendation Score",
    top_n: int = 12,
    offset: int = 0,
    selected_genres: list[str] | None = None,
    selected_countries: list[str] | None = None,
    selected_content_types: list[str] | None = None,
    selected_formats: list[str] | None = None,
    year_range: tuple[int, int] | None = None,
    min_rating: float = 0.0,
    is_prefix_mode: bool = False,
    tfidf_getter: Optional[Callable[[], tuple[Any, Any]]] = None,
) -> pd.DataFrame:
    """Sub-200ms vectorized prefix, title, director, actor & lazy-TFIDF search on lean caches."""
    from fuzzy_search import normalize_text

    q_norm = normalize_text(query)
    if not q_norm:
        out_empty = core_df.iloc[0:0].copy()
        out_empty.attrs["total_matched"] = 0
        return out_empty

    q_tokens_all = [t for t in re.findall(r"[a-z0-9]+", q_norm) if t]
    q_compact = q_norm.replace(" ", "")
    has_multi_pref = bool(
        (selected_genres and len(selected_genres) > 1)
        or (selected_countries and len(selected_countries) > 1)
    )

    # 1-character fast prefix path (e.g. 'a' -> Avatar, Attack on Titan, Avengers...)
    if len(q_compact) == 1:
        t_sub = search_meta["title_norm"].iloc[filtered_indices]
        hit_mask = t_sub.str.startswith(q_compact).to_numpy()
        hit_idx = filtered_indices[hit_mask]
        matched = core_df.iloc[hit_idx].copy()
        if not matched.empty:
            matched["multi_match"] = _compute_multi_match(matched, selected_genres, selected_countries) if has_multi_pref else np.float32(0.0)
            matched["similarity_score"] = np.float32(1.0)
            matched["match_pct"] = np.float32(99.0)
            matched = _sort_candidates_by_preference(matched, sort_by, has_multi_pref)
        out = matched.iloc[offset : offset + top_n].copy()
        out.attrs["total_matched"] = int(len(matched))
        return out

    q_tokens = (
        q_tokens_all[:4]
        if len(q_tokens_all) >= 2
        else [t for t in q_tokens_all if len(t) >= 2][:4]
    )

    def _score_pool(pool_idx: np.ndarray, sims_vec: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(pool_idx) == 0:
            z = np.zeros(0, dtype=np.float32)
            return np.zeros(0, dtype=bool), z, z

        t_sub = search_meta["title_norm"].iloc[pool_idx]
        p_sub = search_meta["people_low"].iloc[pool_idx]
        c_sub = core_df["countries_list"].iloc[pool_idx].astype(str).str.lower()

        title_exact = (t_sub == q_norm).to_numpy(dtype=np.float32)
        title_starts = t_sub.str.startswith(q_norm).to_numpy(dtype=np.float32)
        art_prefixes = ("the " + q_norm, "a " + q_norm, "an " + q_norm)
        title_art_starts = ((title_starts == 0) & t_sub.str.startswith(art_prefixes)).to_numpy(dtype=np.float32)
        title_word_starts = (" " + t_sub).str.contains(" " + q_norm, regex=False).to_numpy(dtype=np.float32)
        title_phrase = t_sub.str.contains(q_norm, regex=False).to_numpy(dtype=np.float32)

        people_phrase = p_sub.str.contains(q_norm, regex=False).to_numpy(dtype=np.float32)
        people_word_starts = (" " + p_sub).str.contains(" " + q_norm, regex=False).to_numpy(dtype=np.float32)
        country_phrase = c_sub.str.contains(q_norm, regex=False).to_numpy(dtype=np.float32)

        if len(q_tokens) >= 2:
            t_hits = np.zeros(len(pool_idx), dtype=np.float32)
            p_hits = np.zeros(len(pool_idx), dtype=np.float32)
            for tok in q_tokens:
                t_hits += t_sub.str.contains(tok, regex=False).to_numpy(dtype=np.float32)
                p_hits += p_sub.str.contains(tok, regex=False).to_numpy(dtype=np.float32)
            title_tok_ratio = t_hits / float(len(q_tokens))
            people_tok_ratio = p_hits / float(len(q_tokens))
        else:
            title_tok_ratio = title_phrase
            people_tok_ratio = people_phrase

        norm_wr = core_df["weighted_score"].iloc[pool_idx].fillna(0.0).to_numpy(dtype=np.float32) / 10.0
        pop_bonus = np.log1p(core_df["imdb_votes"].iloc[pool_idx].to_numpy(dtype=np.float32)) / 18.0
        multi_arr = (
            _compute_multi_match(core_df.iloc[pool_idx], selected_genres, selected_countries)
            if has_multi_pref
            else np.zeros(len(pool_idx), dtype=np.float32)
        )
        sims_arr = sims_vec if sims_vec is not None else np.zeros(len(pool_idx), dtype=np.float32)

        if is_prefix_mode and len(q_compact) <= 3:
            sims_eff = np.clip(
                0.55 * title_starts
                + 0.42 * title_art_starts
                + 0.25 * title_word_starts
                + 0.14 * people_word_starts,
                0.0,
                1.0,
            )
            has_match = (
                (title_starts > 0) | (title_art_starts > 0) | (title_word_starts > 0) | (people_word_starts > 0)
            )
            if not np.any(has_match):
                has_match = title_phrase > 0
                sims_eff = 0.25 * title_phrase
            blend = 0.65 * sims_eff + 0.15 * multi_arr + 0.12 * norm_wr + 0.08 * pop_bonus
        else:
            sims_eff = np.clip(
                0.18 * sims_arr
                + 0.22 * title_exact
                + 0.26 * title_starts
                + 0.18 * title_art_starts
                + 0.12 * title_word_starts
                + 0.18 * title_phrase
                + 0.18 * title_tok_ratio
                + 0.42 * np.maximum(people_phrase, country_phrase)
                + 0.24 * people_tok_ratio,
                0.0,
                1.0,
            )
            tok_req = 0.99 if len(q_tokens) >= 2 else 0.5
            has_match = (
                (title_starts > 0)
                | (title_art_starts > 0)
                | (title_word_starts > 0)
                | (title_phrase > 0)
                | (title_tok_ratio >= tok_req)
                | (people_phrase > 0)
                | (people_tok_ratio >= tok_req)
                | (country_phrase > 0)
                | (sims_arr > 0.10)
            )
            blend = 0.70 * sims_eff + 0.14 * multi_arr + 0.11 * norm_wr + 0.05 * pop_bonus

        return has_match, sims_eff, blend

    has_match, sims_eff, blend = _score_pool(filtered_indices)
    active_idx = filtered_indices[has_match]
    active_sims = sims_eff[has_match]
    active_blend = blend[has_match]

    # Fast wide fallback across 1.07M rows ONLY when popular pool had <12 hits (avoids full filter scan!)
    if len(active_idx) < 12 and len(filtered_indices) < len(search_meta):
        t_all = search_meta["title_norm"]
        wide_mask = t_all.str.contains(q_norm, regex=False).to_numpy()
        if len(q_norm) >= 4:
            wide_mask |= search_meta["people_low"].str.contains(q_norm, regex=False).to_numpy()
        cand_wide = np.flatnonzero(wide_mask)
        if len(cand_wide) > 0:
            extra_idx = np.setdiff1d(cand_wide, filtered_indices, assume_unique=True)
            if len(extra_idx) > 0:
                extra_flt = apply_filters(
                    core_df.iloc[extra_idx],
                    selected_genres=selected_genres,
                    selected_countries=selected_countries,
                    selected_content_types=selected_content_types,
                    selected_formats=selected_formats,
                    year_range=year_range,
                    min_rating=min_rating,
                    min_votes=0,
                    include_ai_synced=True,
                ).index.to_numpy()
                if len(extra_flt) > 0:
                    if len(extra_flt) > 15000:
                        top_w = np.argpartition(-core_df["imdb_votes"].iloc[extra_flt].to_numpy(), 15000)[:15000]
                        extra_flt = extra_flt[top_w]
                    e_match, e_sims, e_blend = _score_pool(extra_flt)
                    active_idx = np.concatenate([active_idx, extra_flt[e_match]])
                    active_sims = np.concatenate([active_sims, e_sims[e_match]])
                    active_blend = np.concatenate([active_blend, e_blend[e_match]])

    # Lazy TF-IDF semantic fallback ONLY when literal search yields 0 matches (mood/story queries)
    if len(active_idx) == 0 and not is_prefix_mode and tfidf_getter is not None:
        from sklearn.metrics.pairwise import linear_kernel

        tfidf_vec, tfidf_mat = tfidf_getter()
        q_vec = tfidf_vec.transform([q_norm])
        sims_vec = linear_kernel(q_vec, tfidf_mat[filtered_indices]).ravel()
        t_match, t_sims, t_blend = _score_pool(filtered_indices, sims_vec=sims_vec)
        active_idx = filtered_indices[t_match]
        active_sims = t_sims[t_match]
        active_blend = t_blend[t_match]

    total_matched = int(len(active_idx))
    if total_matched == 0:
        out_empty = core_df.iloc[0:0].copy()
        out_empty.attrs["total_matched"] = 0
        return out_empty

    votes_arr = core_df["imdb_votes"].iloc[active_idx].to_numpy(dtype=np.float32)
    order = np.lexsort((-votes_arr, -active_blend))[offset : offset + top_n]
    chosen_idx = active_idx[order]
    res = core_df.iloc[chosen_idx].copy()
    res["similarity_score"] = active_sims[order]
    res["match_pct"] = np.clip(active_sims[order] * 115.0, 0.0, 99.0)
    res.attrs["total_matched"] = total_matched
    return res


def recommend_movies(
    df: pd.DataFrame,
    tfidf_vec: TfidfVectorizer | None,
    tfidf_matrix: sp.csr_matrix | None,
    filtered_df: pd.DataFrame,
    mood_query: str = "",
    sort_by: str = "Smart Recommendation Score",
    top_n: int = 12,
    offset: int = 0,
    selected_genres: list[str] | None = None,
    selected_countries: list[str] | None = None,
    is_prefix_mode: bool = False,
    only_matches: bool = True,
) -> pd.DataFrame:
    """Rank and return top movie/series recommendations matching user selections accurately."""
    if filtered_df.empty:
        return filtered_df

    candidates = filtered_df.copy()

    # Multi-selection overlap boost (e.g., Action + Comedy puts dual-genre hits above single-genre ones)
    has_multi_pref = bool(
        (selected_genres and len(selected_genres) > 1)
        or (selected_countries and len(selected_countries) > 1)
    )
    if has_multi_pref:
        multi_score = np.zeros(len(candidates), dtype=np.float32)
        if selected_genres and len(selected_genres) > 1:
            g_hits = np.zeros(len(candidates), dtype=np.float32)
            for g in selected_genres:
                g_hits += candidates["genres_pipe"].str.contains(f"|{g}|", regex=False).to_numpy(dtype=np.float32)
            multi_score += g_hits / float(len(selected_genres))
        if selected_countries and len(selected_countries) > 1 and "countries_pipe" in candidates.columns:
            c_hits = np.zeros(len(candidates), dtype=np.float32)
            for c in selected_countries:
                c_hits += candidates["countries_pipe"].str.contains(f"|{c}|", regex=False).to_numpy(dtype=np.float32)
            multi_score += c_hits / float(len(selected_countries))
        candidates["multi_match"] = multi_score
    else:
        candidates["multi_match"] = np.float32(0.0)

    if mood_query.strip():
        from fuzzy_search import normalize_text

        q_norm = normalize_text(mood_query)
        q_raw = q_norm or mood_query.strip().lower()
        q_tokens_all = [t for t in re.findall(r"[a-z0-9]+", q_raw) if t]
        q_compact = q_raw.replace(" ", "")

        # Fast path for single-letter prefix searches (e.g. 'a' -> Avatar, Avengers, Alien...)
        if len(q_compact) == 1:
            titles_norm = _normalize_title_series(candidates["title"])
            mask_one = titles_norm.str.startswith(q_compact)
            matched_one = candidates.loc[mask_one].copy()
            if not matched_one.empty:
                matched_one["similarity_score"] = np.float32(1.0)
                matched_one["has_match"] = np.int8(1)
                matched_one["match_pct"] = np.float32(99.0)
                matched_one = _sort_candidates_by_preference(matched_one, sort_by, has_multi_pref)
            out_one = matched_one.iloc[offset : offset + top_n].copy()
            out_one.attrs["total_matched"] = int(len(matched_one))
            return out_one

        from sklearn.metrics.pairwise import linear_kernel

        q_vec = tfidf_vec.transform([q_raw])
        idx = candidates.index.to_numpy()
        sims = linear_kernel(q_vec, tfidf_matrix[idx]).ravel()
        norm_wr = candidates["weighted_score"].fillna(0.0).to_numpy() / 10.0

        # Pre-prune huge >60k pools before multi-field normalization for <0.4s latency
        if len(candidates) > 60000:
            titles_low_all = candidates["title"].str.lower()
            if len(q_compact) <= 4:
                flex_pat = r"[\.\-\s]*".join(re.escape(c) for c in q_compact)
            elif len(q_tokens_all) >= 2:
                flex_pat = r"[\s\-\.\:]*".join(re.escape(t) for t in q_tokens_all[:4])
            else:
                flex_pat = re.escape(q_raw)
            title_start_fast = titles_low_all.str.startswith(q_raw).to_numpy(dtype=np.float32)
            title_fast = titles_low_all.str.contains(flex_pat, regex=True).to_numpy(dtype=np.float32)
            dir_fast = candidates["directors"].fillna("").str.lower().str.contains(q_raw, regex=False).to_numpy(dtype=np.float32)
            cast_fast = candidates["cast"].fillna("").str.lower().str.contains(q_raw, regex=False).to_numpy(dtype=np.float32)
            pre_score = (
                0.45 * sims
                + 0.35 * title_start_fast
                + 0.30 * title_fast
                + 0.30 * np.maximum(dir_fast, cast_fast)
                + 0.10 * norm_wr
            )
            keep_pos = np.argpartition(-pre_score, 30000)[:30000]
            candidates = candidates.iloc[keep_pos].copy()
            sims = sims[keep_pos]
            norm_wr = norm_wr[keep_pos]

        titles_norm = _normalize_title_series(candidates["title"])
        titles_no_art = titles_norm.str.replace(r"^(?:the|a|an)\s+", "", regex=True)

        title_exact = (titles_norm == q_raw).to_numpy(dtype=np.float32)
        title_starts = titles_norm.str.startswith(q_raw).to_numpy(dtype=np.float32)
        title_art_starts = (
            (title_starts == 0) & titles_no_art.str.startswith(q_raw)
        ).to_numpy(dtype=np.float32)
        title_word_starts = (
            (" " + titles_norm).str.contains(" " + q_raw, regex=False).to_numpy(dtype=np.float32)
        )
        title_phrase = titles_norm.str.contains(q_raw, regex=False).to_numpy(dtype=np.float32)

        meta_phrase = np.zeros(len(candidates), dtype=np.float32)
        meta_word_starts = np.zeros(len(candidates), dtype=np.float32)
        for col in ("directors", "cast", "countries_list", "languages", "overview"):
            if col in candidates.columns:
                col_low = candidates[col].fillna("").str.lower()
                meta_phrase = np.maximum(
                    meta_phrase,
                    col_low.str.contains(q_raw, regex=False).to_numpy(dtype=np.float32),
                )
                if col in ("directors", "cast"):
                    meta_word_starts = np.maximum(
                        meta_word_starts,
                        (" " + col_low).str.contains(" " + q_raw, regex=False).to_numpy(dtype=np.float32),
                    )

        q_tokens = (
            q_tokens_all[:4]
            if len(q_tokens_all) >= 2
            else [t for t in q_tokens_all if len(t) >= 2][:4]
        )
        meta_hits = np.zeros(len(candidates), dtype=np.float32)
        title_tok_hits = np.zeros(len(candidates), dtype=np.float32)
        if q_tokens:
            for tok in q_tokens:
                title_tok_hits += titles_norm.str.contains(tok, regex=False).to_numpy(dtype=np.float32)
                tok_in_meta = np.zeros(len(candidates), dtype=bool)
                for col in ("directors", "cast", "countries_list", "languages", "overview"):
                    if col in candidates.columns:
                        tok_in_meta |= candidates[col].fillna("").str.lower().str.contains(tok, regex=False).to_numpy()
                meta_hits += tok_in_meta.astype(np.float32)
            title_tok_ratio = title_tok_hits / float(len(q_tokens))
            meta_ratio = meta_hits / float(len(q_tokens))
        else:
            title_tok_ratio = np.zeros(len(candidates), dtype=np.float32)
            meta_ratio = np.zeros(len(candidates), dtype=np.float32)

        pop_bonus = np.log1p(candidates["imdb_votes"].to_numpy()) / 18.0

        if is_prefix_mode and len(q_compact) <= 3:
            sims_eff = np.clip(
                0.55 * title_starts
                + 0.42 * title_art_starts
                + 0.25 * title_word_starts
                + 0.14 * meta_word_starts,
                0.0,
                1.0,
            )
            has_match_mask = (
                (title_starts > 0) | (title_art_starts > 0) | (title_word_starts > 0) | (meta_word_starts > 0)
            )
            if not np.any(has_match_mask):
                has_match_mask = title_phrase > 0
                sims_eff = 0.25 * title_phrase
            blend = 0.65 * sims_eff + 0.15 * candidates["multi_match"] + 0.12 * norm_wr + 0.08 * pop_bonus
        else:
            sims_eff = np.clip(
                0.18 * sims
                + 0.22 * title_exact
                + 0.26 * title_starts
                + 0.18 * title_art_starts
                + 0.12 * title_word_starts
                + 0.18 * title_phrase
                + 0.18 * title_tok_ratio
                + 0.40 * meta_phrase
                + 0.22 * meta_ratio,
                0.0,
                1.0,
            )
            has_match_mask = (
                (title_starts > 0)
                | (title_art_starts > 0)
                | (title_word_starts > 0)
                | (title_phrase > 0)
                | (title_tok_ratio >= (0.99 if len(q_tokens) >= 2 else 0.5))
                | (meta_phrase > 0)
                | (meta_ratio >= (0.99 if len(q_tokens) >= 2 else 0.5))
                | (sims > 0.10)
            )
            blend = 0.70 * sims_eff + 0.14 * candidates["multi_match"] + 0.11 * norm_wr + 0.05 * pop_bonus

        candidates["similarity_score"] = sims_eff
        candidates["has_match"] = has_match_mask.astype(np.int8)
        candidates["match_pct"] = np.clip(sims_eff * 115.0, 0.0, 99.0)
        candidates["blend_score"] = blend

        if only_matches:
            matched = candidates.loc[candidates["has_match"] == 1].sort_values(
                by=["blend_score", "imdb_votes"], ascending=[False, False]
            )
            out = matched.iloc[offset : offset + top_n].copy()
            out.attrs["total_matched"] = int(len(matched))
            return out

        candidates = candidates.sort_values(
            by=["has_match", "blend_score", "imdb_votes"], ascending=[False, False, False]
        )
        out = candidates.iloc[offset : offset + top_n].copy()
        out.attrs["total_matched"] = int(candidates["has_match"].sum())
        return out
    else:
        candidates["similarity_score"] = 0.0
        candidates["match_pct"] = 0.0
        candidates = _sort_candidates_by_preference(candidates, sort_by, has_multi_pref)

    return candidates.iloc[offset : offset + top_n]


def recommend_similar_to_movie(
    df: pd.DataFrame,
    tfidf_matrix: sp.csr_matrix,
    seed_idx: int,
    filtered_indices: Optional[np.ndarray] = None,
    top_n: int = 12,
    offset: int = 0,
) -> pd.DataFrame:
    """Find top N similar movies/series using genre, country, format, rating, and TF-IDF."""
    seed_row = df.iloc[seed_idx]
    seed_genres = {g.strip() for g in str(seed_row["genres_list"]).split(",") if g.strip() and g.strip() != "Uncategorized"}
    seed_countries = {
        c.strip() for c in str(seed_row.get("countries_list", "")).split(",") if c.strip() and c.strip() != "Unknown"
    }
    seed_type = str(seed_row["content_type"])
    seed_year = float(seed_row["year"]) if pd.notna(seed_row["year"]) else 2000.0

    if filtered_indices is not None:
        cand_indices = filtered_indices[filtered_indices != seed_idx]
    else:
        quality_mask = (df["imdb_votes"] >= 5000) & (df["imdb_rating"].fillna(0.0) >= 6.0)
        cand_indices = np.flatnonzero(quality_mask.to_numpy())
        cand_indices = cand_indices[cand_indices != seed_idx]

    if len(cand_indices) == 0:
        return df.iloc[0:0]

    # 1. TF-IDF semantic similarity
    from sklearn.metrics.pairwise import linear_kernel

    sims = linear_kernel(tfidf_matrix[seed_idx], tfidf_matrix[cand_indices]).ravel()

    # 2. Exact genre Jaccard overlap
    cand_genres_series = df["genres_list"].iloc[cand_indices]
    genre_scores = np.zeros(len(cand_indices), dtype=np.float32)
    if seed_genres:
        for pos, g_str in enumerate(cand_genres_series):
            cg = {g.strip() for g in str(g_str).split(",") if g.strip()}
            union = len(seed_genres | cg)
            if union > 0:
                genre_scores[pos] = len(seed_genres & cg) / union

    # 3. Country affinity, same content_type, era proximity, popularity, and quality boost
    same_country = np.zeros(len(cand_indices), dtype=np.float32)
    if seed_countries and "countries_pipe" in df.columns:
        c_pipes = df["countries_pipe"].iloc[cand_indices]
        for sc in seed_countries:
            same_country = np.maximum(
                same_country, c_pipes.str.contains(f"|{sc}|", regex=False).to_numpy(dtype=np.float32)
            )

    same_type = (df["content_type"].iloc[cand_indices].to_numpy() == seed_type).astype(np.float32)
    cand_years = df["year"].iloc[cand_indices].fillna(seed_year).to_numpy(dtype=np.float32)
    era_score = np.exp(-np.abs(cand_years - seed_year) / 20.0)
    wr_norm = df["weighted_score"].iloc[cand_indices].to_numpy(dtype=np.float32) / 10.0
    pop_norm = np.clip(np.log1p(df["imdb_votes"].iloc[cand_indices].to_numpy(dtype=np.float32)) / 15.0, 0.0, 1.0)

    combined = (
        0.39 * genre_scores
        + 0.17 * same_type
        + 0.23 * wr_norm
        + 0.07 * pop_norm
        + 0.06 * same_country
        + 0.04 * sims
        + 0.04 * era_score
    )
    order = np.argsort(-combined)[offset : offset + top_n]
    chosen_idx = cand_indices[order]
    chosen_scores = combined[order]

    res = df.iloc[chosen_idx].copy()
    res["similarity_score"] = chosen_scores
    res["match_pct"] = np.clip(chosen_scores * 100.0, 50.0, 99.0)
    res.attrs["total_candidates"] = int(len(cand_indices))
    return res


def _fetch_imdb_meta(imdb_id: str) -> tuple[str, dict]:
    """Fetch poster URL and cast stars from IMDb's suggestion JSON endpoint."""
    for _ in range(2):
        try:
            resp = requests.get(
                f"https://v3.sg.media-imdb.com/suggestion/t/{imdb_id}.json",
                timeout=5.5,
            )
            if resp.status_code == 200:
                items = resp.json().get("d", [])
                if items and isinstance(items[0], dict):
                    entry = items[0]
                    img_url = (entry.get("i") or {}).get("imageUrl", "")
                    if isinstance(img_url, str) and img_url.startswith("http"):
                        if "._V1_." in img_url:
                            img_url = img_url.replace("._V1_.", "._V1_UX440_.")
                    else:
                        img_url = ""
                    stars = str(entry.get("s", "") or "").strip()
                    span = str(entry.get("yr", "") or "").strip()
                    return imdb_id, {"poster": img_url, "stars": stars, "span": span}
                return imdb_id, {"poster": "", "stars": "", "span": ""}
        except Exception:
            continue
    return imdb_id, {"poster": "", "stars": "", "span": ""}


def fetch_posters_for_rows(rows: pd.DataFrame) -> dict[int, dict]:
    """Return {df_index: {'poster': url, 'stars': str, 'span': str}} with persistent JSON cache."""
    if rows.empty:
        return {}

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict] = {}
    if POSTER_CACHE_PATH.exists():
        try:
            cache = json.loads(POSTER_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    idx_to_id: dict[int, str] = {}
    missing_ids: list[str] = []
    for idx, row in rows.iterrows():
        tt_id = str(row.get("imdb_id", "")).strip()
        if tt_id:
            idx_to_id[int(idx)] = tt_id
            cached_entry = cache.get(tt_id)
            if (not cached_entry or not cached_entry.get("poster")) and tt_id not in missing_ids:
                missing_ids.append(tt_id)

    if missing_ids:
        with ThreadPoolExecutor(max_workers=10) as pool:
            for tt_id, info in pool.map(_fetch_imdb_meta, missing_ids):
                if info.get("poster") or tt_id not in cache:
                    cache[tt_id] = info
        try:
            POSTER_CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
        except Exception:
            pass

    return {
        idx: cache.get(tt_id, {"poster": "", "stars": "", "span": ""})
        for idx, tt_id in idx_to_id.items()
    }


def fetch_extra_details_live(imdb_id: str, title: str, year: str, content_type: str) -> dict:
    """Fallback live lookup (TVMaze for series, Wikipedia search/summary for films) when fields are blank."""
    extra = {"summary": "", "country": "", "language": "", "network": ""}
    if content_type == "TV Series":
        try:
            r = requests.get(f"https://api.tvmaze.com/lookup/shows?imdb={imdb_id}", timeout=3.0)
            if r.status_code == 200:
                d = r.json()
                extra["summary"] = re.sub(r"<[^>]+>", "", str(d.get("summary") or "")).strip()
                net = d.get("network") or d.get("webChannel") or {}
                extra["country"] = str(((net.get("country") or {}).get("name")) or "")
                extra["language"] = str(d.get("language") or "")
                extra["network"] = str(net.get("name") or "")
                if extra["summary"]:
                    return extra
        except Exception:
            pass

    headers = {"User-Agent": "CineFlixApp/1.0"}
    candidates = [title.replace(" ", "_")]
    if content_type == "TV Series":
        candidates.append(f"{title.replace(' ', '_')}_(TV_series)")
    else:
        if year and year.isdigit():
            candidates.append(f"{title.replace(' ', '_')}_({year}_film)")
        candidates.append(f"{title.replace(' ', '_')}_(film)")

    for slug in candidates:
        try:
            r_w = requests.get(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(slug)}",
                headers=headers,
                timeout=2.2,
            )
            if r_w.status_code == 200:
                jd = r_w.json()
                if jd.get("type") == "standard" and jd.get("extract"):
                    txt = str(jd["extract"])
                    if any(w in txt.lower() for w in ("film", "movie", "series", "television", "drama", "comedy", "directed", "starring")):
                        extra["summary"] = txt[:500]
                        return extra
        except Exception:
            pass
    return extra


def fetch_trailer_for_title(imdb_id: str, title: str, year: str, content_type: str = "Movie") -> dict:
    """Resolve an official YouTube or iTunes MP4 trailer URL with persistent JSON caching."""
    tt_id = str(imdb_id or "").strip()
    yr_str = str(year or "").strip() if str(year or "").strip() not in ("", "N/A", "<NA>", "nan", "None") else ""
    kind_hint = "series trailer" if content_type == "TV Series" else "official trailer"
    q = " ".join(part for part in (str(title or "").strip(), yr_str, kind_hint) if part)
    search_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(q)}"

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict] = {}
    if TRAILER_CACHE_PATH.exists():
        try:
            cache = json.loads(TRAILER_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    if tt_id and tt_id in cache and cache[tt_id].get("video_url"):
        cached = dict(cache[tt_id])
        cached.setdefault("search_url", search_url)
        return cached

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        )
    }
    video_url = ""
    source = ""

    # 1. Fast YouTube official trailer lookup
    try:
        r_yt = requests.get(search_url, headers=headers, timeout=3.5)
        if r_yt.status_code == 200:
            vids = re.findall(r'"videoId":"([A-Za-z0-9_-]{11})"', r_yt.text)
            if vids:
                video_url = f"https://www.youtube.com/watch?v={vids[0]}"
                source = "YouTube"
    except Exception:
        pass

    # 2. Fallback: Bing Search RSS for youtube.com/watch trailer link
    if not video_url:
        try:
            bing_q = f"site:youtube.com/watch {q}"
            r_b = requests.get(
                f"https://www.bing.com/search?q={urllib.parse.quote_plus(bing_q)}&format=rss",
                headers=headers,
                timeout=3.0,
            )
            if r_b.status_code == 200 and "<item>" in r_b.text:
                root = ET.fromstring(r_b.text)
                for item in root.findall(".//item")[:5]:
                    lnk = str(item.findtext("link") or "")
                    m_v = re.search(r"v=([A-Za-z0-9_-]{11})", lnk)
                    if m_v:
                        video_url = f"https://www.youtube.com/watch?v={m_v.group(1)}"
                        source = "YouTube"
                        break
        except Exception:
            pass

    # 3. Fallback: Apple iTunes official MP4 trailer preview
    if not video_url and content_type != "TV Series":
        try:
            r_it = requests.get(
                f"https://itunes.apple.com/search?term={urllib.parse.quote_plus(str(title or '').strip())}&media=movie&limit=5",
                timeout=3.0,
            )
            if r_it.status_code == 200:
                t_low = str(title or "").strip().lower()
                for res in r_it.json().get("results", []):
                    if res.get("previewUrl") and t_low in str(res.get("trackName", "")).lower():
                        video_url = str(res["previewUrl"])
                        source = "Apple Trailers"
                        break
        except Exception:
            pass

    info = {
        "video_url": video_url,
        "yt_url": video_url if "youtube.com" in video_url else search_url,
        "search_url": search_url,
        "source": source or "YouTube Search",
    }
    if tt_id and video_url:
        cache[tt_id] = info
        try:
            TRAILER_CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
        except Exception:
            pass
    return info


def _tvmaze_get_json(url: str, timeout: float = 2.2) -> tuple[int, object]:
    """GET JSON from TVMaze with a single 429 rate-limit backoff retry."""
    for attempt in range(2):
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 429 and attempt == 0:
                time.sleep(0.35)
                continue
            return r.status_code, (r.json() if r.status_code == 200 else None)
        except Exception:
            if attempt == 0:
                time.sleep(0.10)
    return 0, None


def _fetch_series_meta_one(imdb_id: str, title: str = "") -> tuple[str, dict, bool]:
    """Fetch total episodes, seasons, and status for a TV Series via TVMaze."""
    tt_id = str(imdb_id or "").strip()
    info = {"episodes": 0, "seasons": 0, "status": "", "breakdown": ""}
    if not tt_id:
        return tt_id, info, False

    st1, show_obj = _tvmaze_get_json(f"https://api.tvmaze.com/lookup/shows?imdb={tt_id}", timeout=3.5)
    if not show_obj and title.strip() and st1 in (0, 404):
        st2, cand = _tvmaze_get_json(
            f"https://api.tvmaze.com/singlesearch/shows?q={urllib.parse.quote_plus(title.strip())}",
            timeout=3.0,
        )
        if isinstance(cand, dict):
            c_name = re.sub(r"[^a-z0-9]+", "", str(cand.get("name") or "").lower())
            t_name = re.sub(r"[^a-z0-9]+", "", title.lower())
            if c_name and c_name == t_name:
                show_obj = cand
            elif st2 == 404:
                return tt_id, info, True

    if isinstance(show_obj, dict) and show_obj.get("id"):
        sid = show_obj["id"]
        info["status"] = str(show_obj.get("status") or "").strip()
        st3, emb_data = _tvmaze_get_json(
            f"https://api.tvmaze.com/shows/{sid}?embed[]=episodes&embed[]=seasons",
            timeout=4.0,
        )
        if isinstance(emb_data, dict):
            emb = emb_data.get("_embedded") or {}
            eps = emb.get("episodes") or []
            seas = emb.get("seasons") or []
            real_eps = [e for e in eps if isinstance(e, dict) and (e.get("number") is not None)]
            info["episodes"] = len(real_eps) if real_eps else len(eps)
            info["seasons"] = len(seas) if seas else (
                len({e.get("season") for e in real_eps if e.get("season")}) if real_eps else 0
            )
            if info["seasons"] > 1 and real_eps:
                per_s: Counter[int] = Counter()
                for e in real_eps:
                    s_num = e.get("season")
                    if isinstance(s_num, int) and s_num > 0:
                        per_s[s_num] += 1
                if per_s:
                    parts = [f"S{s}:{per_s[s]}" for s in sorted(per_s)[:6]]
                    if len(per_s) > 6:
                        parts.append("...")
                    info["breakdown"] = " • ".join(parts)
            return tt_id, info, (st3 == 200)
        return tt_id, info, False
    return tt_id, info, (st1 == 404)


def fetch_series_episode_info(imdb_id: str, title: str = "", content_type: str = "TV Series") -> dict:
    """Return cached or live episode & season metadata for a single TV Series."""
    if content_type != "TV Series":
        return {"episodes": 0, "seasons": 0, "status": "", "breakdown": ""}

    tt_id = str(imdb_id or "").strip()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict] = {}
    if SERIES_CACHE_PATH.exists():
        try:
            cache = json.loads(SERIES_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    cached = cache.get(tt_id)
    if cached and (int(cached.get("episodes") or 0) > 0 or cached.get("checked_ok")):
        return cached

    _, info, ok = _fetch_series_meta_one(tt_id, title)
    if tt_id and (ok or info["episodes"] > 0):
        to_save = dict(info)
        if ok:
            to_save["checked_ok"] = True
        cache[tt_id] = to_save
        try:
            SERIES_CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
        except Exception:
            pass
    return info


def fetch_series_episodes_for_rows(rows: pd.DataFrame) -> dict[int, dict]:
    """Batch-fetch episode & season counts for TV Series rows with JSON caching."""
    empty_res: dict[int, dict] = {}
    if rows.empty:
        return empty_res

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict] = {}
    if SERIES_CACHE_PATH.exists():
        try:
            cache = json.loads(SERIES_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    series_rows: list[tuple[int, str, str]] = []
    missing: list[tuple[str, str]] = []
    seen_miss: set[str] = set()
    for idx, row in rows.iterrows():
        if str(row.get("content_type", "")) != "TV Series":
            continue
        tt_id = str(row.get("imdb_id", "")).strip()
        title = str(row.get("title", "")).strip()
        if tt_id:
            series_rows.append((int(idx), tt_id, title))
            cached = cache.get(tt_id)
            if not (cached and (int(cached.get("episodes") or 0) > 0 or cached.get("checked_ok"))) and tt_id not in seen_miss:
                missing.append((tt_id, title))
                seen_miss.add(tt_id)

    if missing:
        changed = False
        with ThreadPoolExecutor(max_workers=6) as pool:
            for tt_id, info, ok in pool.map(lambda p: _fetch_series_meta_one(p[0], p[1]), missing):
                if ok or info["episodes"] > 0:
                    to_save = dict(info)
                    if ok:
                        to_save["checked_ok"] = True
                    cache[tt_id] = to_save
                    changed = True
        if changed:
            try:
                SERIES_CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
            except Exception:
                pass

    return {
        idx: cache.get(tt_id, {"episodes": 0, "seasons": 0, "status": "", "breakdown": ""})
        for idx, tt_id, _ in series_rows
    }


def load_watchlist() -> list[str]:
    """Load persisted IMDb IDs from local watchlist JSON (newest saved first)."""
    if not WATCHLIST_PATH.exists():
        return []
    try:
        data = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list):
            seen: set[str] = set()
            clean: list[str] = []
            for item in data:
                sid = str(item or "").strip()
                if sid and sid not in seen:
                    seen.add(sid)
                    clean.append(sid)
            return clean
    except Exception:
        pass
    return []


def save_watchlist(imdb_ids: list[str]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    WATCHLIST_PATH.write_text(json.dumps(imdb_ids, indent=2), encoding="utf-8")


def toggle_watchlist_item(imdb_id: str) -> tuple[bool, list[str]]:
    """Add or remove imdb_id in persistent watchlist; return (is_saved_now, updated_ids)."""
    tt_id = str(imdb_id or "").strip()
    items = load_watchlist()
    if not tt_id:
        return False, items
    if tt_id in items:
        items = [x for x in items if x != tt_id]
        save_watchlist(items)
        return False, items
    items = [tt_id] + items
    save_watchlist(items)
    return True, items


def clear_watchlist() -> None:
    save_watchlist([])
