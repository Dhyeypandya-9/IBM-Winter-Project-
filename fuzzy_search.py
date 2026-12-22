"""Fast prefix, phonetic, Damerau-Levenshtein, and char n-gram autocorrect engine for CineFlix."""

from __future__ import annotations

import marshal
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cineflix_cache"
FUZZY_INDEX_BIN = CACHE_DIR / "fuzzy_index_v5.bin"
FUZZY_INDEX_WMAT = CACHE_DIR / "fuzzy_wmat_v5.npz"
FUZZY_INDEX_PATH = CACHE_DIR / "fuzzy_index.joblib"
FUZZY_INDEX_VERSION = 5

_DOT_ABBREV_RE = re.compile(r"(?<=\b[a-z0-9])\.(?=[a-z0-9]\b)")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_ARTICLE_PREFIX_RE = re.compile(r"^(?:the|a|an)\s+")
_CONSONANT_STRIP_RE = re.compile(r"[aeiouy]+")
_REPEAT_CHAR_RE = re.compile(r"(.)\1+")

_STOP_SKIP = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "by", "is", "it"}


def normalize_text(text: object) -> str:
    """Fold accents, collapse dotted initials (K.G.F -> kgf), and normalize whitespace."""
    raw = str(text or "").strip().lower()
    if not raw:
        return ""
    folded = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
    folded = _DOT_ABBREV_RE.sub("", folded)
    folded = _NON_ALNUM_RE.sub(" ", folded)
    return _MULTI_SPACE_RE.sub(" ", folded).strip()


def _skeleton(word: str) -> str:
    """Build vowel-stripped consonant skeleton preserving the leading character."""
    if len(word) <= 2:
        return word
    head = word[0]
    tail = _CONSONANT_STRIP_RE.sub("", word[1:])
    collapsed = _REPEAT_CHAR_RE.sub(r"\1", head + tail)
    return collapsed


def _damerau_levenshtein(a: str, b: str, max_dist: int = 3) -> int:
    """Compute bounded optimal string alignment (Damerau-Levenshtein) distance."""
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if a == b:
        return 0
    if la == 0:
        return lb
    if lb == 0:
        return la

    prev2 = list(range(lb + 1))
    prev1 = list(range(lb + 1))
    curr = [0] * (lb + 1)

    for i in range(1, la + 1):
        curr[0] = i
        ai = a[i - 1]
        row_min = curr[0]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            val = min(
                prev1[j] + 1,      # deletion
                curr[j - 1] + 1,   # insertion
                prev1[j - 1] + cost,  # substitution
            )
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == b[j - 1]:
                trans = prev2[j - 2] + 1
                if trans < val:
                    val = trans
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev2, prev1, curr = prev1, curr, prev2

    return prev1[lb]


def build_fuzzy_index(df: pd.DataFrame) -> dict[str, Any]:
    """Build a compact (<25 MB, ~4-6s) vocabulary, SymSpell, skeleton, and char-ngram index."""
    from sklearn.feature_extraction.text import CountVectorizer

    votes_arr = df["imdb_votes"].fillna(0).to_numpy(dtype=np.int64)
    if "tagline" in df.columns:
        ai_mask = (df["tagline"].astype(str) == "CineFlix AI Auto-Sync").to_numpy()
    else:
        ai_mask = np.zeros(len(df), dtype=bool)

    keep_mask = (votes_arr >= 20) | ai_mask
    sub = df.loc[keep_mask]
    sub_votes = votes_arr[keep_mask]

    word_max_votes: dict[str, int] = {}
    word_df_count: dict[str, int] = {}
    joined_best: dict[str, tuple[str, int]] = {}
    acronym_best: dict[str, tuple[str, int]] = {}
    top_prefix_words: set[str] = set()

    titles_list = sub["title"].astype(str).tolist()
    dirs_list = sub["directors"].fillna("").astype(str).tolist() if "directors" in sub.columns else [""] * len(sub)
    casts_list = sub["cast"].fillna("").astype(str).tolist() if "cast" in sub.columns else [""] * len(sub)

    for title_s, dir_s, cast_s, v_raw in zip(titles_list, dirs_list, casts_list, sub_votes):
        v = int(v_raw) if int(v_raw) > 0 else 50
        t_norm = normalize_text(title_s)
        if t_norm:
            t_tokens = t_norm.split()
            for tok in t_tokens:
                if len(tok) >= 2:
                    if v > word_max_votes.get(tok, 0):
                        word_max_votes[tok] = v
                    word_df_count[tok] = word_df_count.get(tok, 0) + 1
                    if v >= 5000 and len(tok) >= 4:
                        top_prefix_words.add(tok)

            if v >= 300 and 2 <= len(t_tokens) <= 5:
                for i in range(len(t_tokens) - 1):
                    w1, w2 = t_tokens[i], t_tokens[i + 1]
                    if len(w1) >= 2 and len(w2) >= 2:
                        joined = w1 + w2
                        if 5 <= len(joined) <= 22:
                            prev = joined_best.get(joined)
                            if prev is None or v > prev[1]:
                                joined_best[joined] = (f"{w1} {w2}", v)

            if v >= 30000 and 3 <= len(t_tokens) <= 7:
                acro = "".join(w[0] for w in t_tokens if w)
                if 3 <= len(acro) <= 7:
                    prev = acronym_best.get(acro)
                    if prev is None or v > prev[1]:
                        acronym_best[acro] = (t_norm, v)

        # Include directors & cast tokens (plus joined name bigrams like 'shahrukh')
        if v >= 200:
            for meta_s, w_scale in ((dir_s, 0.75), (cast_s, 0.65)):
                if not meta_s:
                    continue
                m_norm = normalize_text(meta_s)
                if not m_norm:
                    continue
                eff_v = int(v * w_scale)
                m_tokens = m_norm.split()
                for tok in m_tokens:
                    if len(tok) >= 2:
                        if eff_v > word_max_votes.get(tok, 0):
                            word_max_votes[tok] = eff_v
                        word_df_count[tok] = word_df_count.get(tok, 0) + 1
                if eff_v >= 2000 and len(m_tokens) >= 2:
                    for i in range(len(m_tokens) - 1):
                        w1, w2 = m_tokens[i], m_tokens[i + 1]
                        if len(w1) >= 2 and len(w2) >= 2:
                            joined = w1 + w2
                            if 5 <= len(joined) <= 22:
                                prev = joined_best.get(joined)
                                if prev is None or eff_v > prev[1]:
                                    joined_best[joined] = (f"{w1} {w2}", eff_v)

    # Keep joined pairs when spaced phrase beats or complements literal joined token, and inject into vocab
    joined_map: dict[str, str] = {}
    for joined, (spaced, jv) in joined_best.items():
        if jv >= 1500 and word_max_votes.get(joined, 0) < max(5000, jv // 2):
            joined_map[joined] = spaced
            if jv > word_max_votes.get(joined, 0):
                word_max_votes[joined] = jv
                word_df_count[joined] = word_df_count.get(joined, 0) + 5

    # Rank vocabulary by popularity + document frequency, cap at 60k tokens for <0.7s binary load
    ranked_words = sorted(
        word_max_votes.items(),
        key=lambda kv: (kv[1], word_df_count.get(kv[0], 0)),
        reverse=True,
    )[:60000]

    words: list[str] = [w for w, _ in ranked_words]
    w_votes_list: list[int] = [int(v) for _, v in ranked_words]
    w_votes_arr = np.array(w_votes_list, dtype=np.int64)
    word_votes: dict[str, int] = dict(ranked_words)
    word_to_idx: dict[str, int] = {w: i for i, w in enumerate(words)}

    # Keep only strong acronyms that do not collide with real popular words
    acronym_map: dict[str, str] = {}
    for acro, (phrase, v) in acronym_best.items():
        if word_votes.get(acro, 0) < 15000 and acro not in _STOP_SKIP:
            acronym_map[acro] = phrase

    # Build SymSpell 1-delete, consonant skeleton, and 3-5 char anagram maps on top 40k words
    del_index: dict[str, list[int]] = defaultdict(list)
    skel_index: dict[str, list[int]] = defaultdict(list)
    anagram_3_5: dict[str, list[int]] = defaultdict(list)

    top_n = min(40000, len(words))
    for i in range(top_n):
        w = words[i]
        lw = len(w)
        if lw >= 4:
            for pos in range(lw):
                d_key = w[:pos] + w[pos + 1 :]
                bucket = del_index[d_key]
                if len(bucket) < 12:
                    bucket.append(i)
            sk = _skeleton(w)
            if len(sk) >= 2:
                sb = skel_index[sk]
                if len(sb) < 10:
                    sb.append(i)
        if 3 <= lw <= 5 and w_votes_arr[i] >= 5000:
            s_key = "".join(sorted(w))
            ab = anagram_3_5[s_key]
            if len(ab) < 8:
                ab.append(i)

    # Top 40k popular normalized titles (with vote counts) for fast prefix detection
    pop_sub = sub.sort_values("imdb_votes", ascending=False).head(40000)
    top_titles_norm: list[str] = []
    top_titles_votes: list[int] = []
    seen_tn: set[str] = set()
    for t_raw, v_raw in zip(pop_sub["title"].astype(str).tolist(), pop_sub["imdb_votes"].fillna(0).tolist()):
        tn = normalize_text(t_raw)
        if tn and tn not in seen_tn:
            seen_tn.add(tn)
            top_titles_norm.append(tn)
            top_titles_votes.append(int(v_raw or 0))

    from sklearn.feature_extraction.text import CountVectorizer

    vec = CountVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 3),
        binary=True,
        dtype=np.float32,
    )
    w_mat = vec.fit_transform(words).tocsc()
    vec_vocab = {str(k): int(v) for k, v in vec.vocabulary_.items()}

    index_obj = {
        "version": FUZZY_INDEX_VERSION,
        "words": words,
        "word_votes": word_votes,
        "w_votes_list": w_votes_list,
        "w_votes_arr": w_votes_arr,
        "word_to_idx": word_to_idx,
        "del_index": dict(del_index),
        "skel_index": dict(skel_index),
        "anagram_3_5": dict(anagram_3_5),
        "joined_map": joined_map,
        "acronym_map": acronym_map,
        "top_titles_norm": top_titles_norm,
        "top_titles_votes": top_titles_votes,
        "vec_vocab": vec_vocab,
        "w_mat": w_mat,
    }
    return index_obj


def _hydrate_fuzzy_index(raw_dict: dict[str, Any], w_mat: Any) -> dict[str, Any]:
    """Reconstruct fast lookup tables from marshal primitives without sklearn."""
    words: list[str] = raw_dict["words"]
    w_votes_list: list[int] = raw_dict["w_votes_list"]
    raw_dict["w_votes_arr"] = np.array(w_votes_list, dtype=np.int64)
    raw_dict["word_votes"] = dict(zip(words, w_votes_list))
    raw_dict["word_to_idx"] = {w: i for i, w in enumerate(words)}
    raw_dict["w_mat"] = w_mat
    return raw_dict


def load_or_build_fuzzy_index(df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Load binary marshal+npz fuzzy index (~0.6s, zero sklearn import) or build it."""
    import scipy.sparse as sp

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if FUZZY_INDEX_BIN.exists() and FUZZY_INDEX_WMAT.exists():
        try:
            with open(FUZZY_INDEX_BIN, "rb") as f_in:
                loaded = marshal.loads(f_in.read())
            if isinstance(loaded, dict) and loaded.get("version") == FUZZY_INDEX_VERSION:
                w_mat = sp.load_npz(FUZZY_INDEX_WMAT)
                return _hydrate_fuzzy_index(loaded, w_mat)
        except Exception:
            pass

    if df is None:
        parq_path = CACHE_DIR / "movies_processed.parquet"
        df = pd.read_parquet(parq_path, columns=["title", "directors", "cast", "imdb_votes", "tagline"])

    built = build_fuzzy_index(df)
    try:
        serializable = {
            "version": FUZZY_INDEX_VERSION,
            "words": built["words"],
            "w_votes_list": built["w_votes_list"],
            "del_index": built["del_index"],
            "skel_index": built["skel_index"],
            "anagram_3_5": built["anagram_3_5"],
            "joined_map": built["joined_map"],
            "acronym_map": built["acronym_map"],
            "top_titles_norm": built["top_titles_norm"],
            "top_titles_votes": built["top_titles_votes"],
            "vec_vocab": built["vec_vocab"],
        }
        tmp_bin = CACHE_DIR / "fuzzy_index_v5.tmp.bin"
        with open(tmp_bin, "wb") as f_out:
            f_out.write(marshal.dumps(serializable))
        tmp_bin.replace(FUZZY_INDEX_BIN)
        sp.save_npz(FUZZY_INDEX_WMAT, built["w_mat"], compressed=False)
        if FUZZY_INDEX_PATH.exists():
            FUZZY_INDEX_PATH.unlink(missing_ok=True)
    except Exception:
        pass
    return built


def _max_prefix_title_votes(
    q_norm: str,
    top_titles_norm: list[str],
    top_titles_votes: list[int] | None = None,
) -> int:
    """Return max vote count among popular titles starting with q_norm (top_titles is vote-sorted)."""
    for idx_t, tn in enumerate(top_titles_norm):
        if tn.startswith(q_norm) or (len(q_norm) >= 2 and _ARTICLE_PREFIX_RE.sub("", tn).startswith(q_norm)):
            if top_titles_votes and idx_t < len(top_titles_votes):
                return int(top_titles_votes[idx_t])
            return 10000
    return 0


def _is_word_prefix(tok: str, top_prefix_words: set[str]) -> bool:
    if len(tok) < 4:
        return False
    return any(w.startswith(tok) for w in top_prefix_words if len(w) > len(tok) and w[0] == tok[0])


def _best_token_correction(tok: str, idx: dict[str, Any]) -> tuple[str, int]:
    """Find best autocorrect candidate for a single token; returns (chosen_token, dist)."""
    if len(tok) <= 2 or tok.isdigit():
        return tok, 0

    word_votes: dict[str, int] = idx["word_votes"]
    words: list[str] = idx["words"]
    w_votes_arr: np.ndarray = idx["w_votes_arr"]
    del_index: dict[str, list[int]] = idx["del_index"]
    skel_index: dict[str, list[int]] = idx["skel_index"]
    anagram_3_5: dict[str, list[int]] = idx["anagram_3_5"]
    word_to_idx: dict[str, int] = idx["word_to_idx"]
    vec_vocab: dict[str, int] = idx["vec_vocab"]
    w_mat = idx["w_mat"]

    tok_votes = word_votes.get(tok, 0)

    # Strong real word in catalog -> keep intact (avoids replacing words like 'travel' or 'hole')
    if tok_votes >= 8000:
        return tok, 0

    lt = len(tok)
    cand_indices: set[int] = set()

    # 1. Exact 1-delete lookups (catches missing char in tok OR extra char in tok)
    if tok in del_index:
        cand_indices.update(del_index[tok])
    if lt >= 4:
        for pos in range(lt):
            d_key = tok[:pos] + tok[pos + 1 :]
            if d_key in word_to_idx:
                cand_indices.add(word_to_idx[d_key])
            if d_key in del_index:
                cand_indices.update(del_index[d_key])

    # 2. Consonant skeleton matches (catches missing/swapped vowels like shwashank -> shawshank)
    sk = _skeleton(tok)
    if sk in skel_index:
        cand_indices.update(skel_index[sk])

    # 3. Short transposition / anagram (catches kfg -> kgf)
    if 3 <= lt <= 5:
        s_key = "".join(sorted(tok))
        if s_key in anagram_3_5:
            cand_indices.update(anagram_3_5[s_key])

    # 4. Sparse char-ngram top candidates without sklearn import
    if lt >= 4:
        padded = f" {tok} "
        ngrams = {padded[i : i + n] for n in (2, 3) for i in range(len(padded) - n + 1)}
        cols = [vec_vocab[g] for g in ngrams if g in vec_vocab]
        if cols:
            scores = np.asarray(w_mat[:, cols].sum(axis=1)).ravel()
            top_k = 45
            if len(scores) > top_k:
                top_pos = np.argpartition(-scores, top_k)[:top_k]
            else:
                top_pos = np.arange(len(scores))
            for p in top_pos:
                if scores[p] >= 2.0:
                    cand_indices.add(int(p))

    max_dist = 1 if lt <= 4 else (2 if lt <= 8 else max(2, lt // 3))

    best_word = tok
    best_score = -1e9
    best_dist = 0
    tok_sk = _skeleton(tok)

    for ci in cand_indices:
        cw = words[ci]
        if cw == tok:
            continue
        cv = int(w_votes_arr[ci])
        if cv < 500:
            continue
        dist = _damerau_levenshtein(tok, cw, max_dist=max_dist)
        if dist > max_dist or dist == 0:
            continue
        if lt <= 3 and (dist > 1 or cv < 15000):
            continue
        if lt == 4 and dist > 1:
            continue
        if dist >= 2 and cv < 25000 and _skeleton(cw) != tok_sk:
            continue

        same_start = 1.4 if cw[0] == tok[0] else 0.0
        same_skel = 1.5 if _skeleton(cw) == tok_sk else 0.0
        len_pen = abs(len(cw) - lt) * 0.25
        score = (-3.6 * dist) + same_start + same_skel - len_pen + (np.log10(cv + 10.0) * 0.85)
        if score > best_score:
            best_score = score
            best_word = cw
            best_dist = dist

    if best_word == tok:
        return tok, 0

    best_v = word_votes.get(best_word, 0)
    # Only replace an existing catalog word if the correction is overwhelmingly more popular
    if tok_votes == 0:
        return best_word, best_dist
    if best_dist == 1 and best_v >= max(10000, tok_votes * 12):
        return best_word, best_dist
    if best_dist == 2 and best_v >= max(100000, tok_votes * 80):
        return best_word, best_dist
    return tok, 0


def resolve_search_query(query: str, fuzzy_index: dict[str, Any] | None) -> dict[str, Any]:
    """Resolve prefix queries ('a', 'ave') and typo queries ('avegers', 'puspa', 'kfg', 'cristopher nolan')."""
    raw = str(query or "").strip()
    q_norm = normalize_text(raw)
    res: dict[str, Any] = {
        "raw_query": raw,
        "norm_query": q_norm,
        "effective_query": q_norm,
        "corrected_query": "",
        "did_autocorrect": False,
        "is_prefix_mode": False,
        "did_you_mean": "",
    }
    if not q_norm or fuzzy_index is None:
        return res

    tokens = q_norm.split()
    q_compact = q_norm.replace(" ", "")
    top_titles_norm: list[str] = fuzzy_index.get("top_titles_norm", [])
    top_titles_votes: list[int] = fuzzy_index.get("top_titles_votes", [])
    joined_map: dict[str, str] = fuzzy_index.get("joined_map", {})
    acronym_map: dict[str, str] = fuzzy_index.get("acronym_map", {})
    word_votes: dict[str, int] = fuzzy_index.get("word_votes", {})

    # 1. Single-token short prefix handling ('a', 'av', 'ave', 'bat', etc.)
    if len(tokens) == 1 and len(q_compact) <= 3:
        if _max_prefix_title_votes(q_compact, top_titles_norm, top_titles_votes) > 0:
            res["is_prefix_mode"] = True
            return res
        if q_compact in acronym_map:
            exp = acronym_map[q_compact]
            res["effective_query"] = exp
            res["corrected_query"] = exp
            res["did_autocorrect"] = True
            return res

    # 2. Acronym expansion for 4+ char acronyms like 'ddlj', 'lotr', 'himym'
    if len(tokens) == 1 and q_compact in acronym_map and word_votes.get(q_compact, 0) < 15000:
        if _max_prefix_title_votes(q_compact, top_titles_norm, top_titles_votes) < 10000:
            exp = acronym_map[q_compact]
            res["effective_query"] = exp
            res["corrected_query"] = exp
            res["did_autocorrect"] = True
            return res

    # 3. Direct joined phrase expansion ('ironman' -> 'iron man', 'spiderman' -> 'spider man')
    if len(tokens) == 1 and q_compact in joined_map:
        exp = joined_map[q_compact]
        res["effective_query"] = exp
        res["corrected_query"] = exp
        res["did_autocorrect"] = True
        return res

    # 4. If multi-char single token starts popular titles ('aveng', 'incept', 'avatar'), keep prefix mode
    if len(tokens) == 1 and len(q_compact) >= 4:
        pref_votes = _max_prefix_title_votes(q_compact, top_titles_norm, top_titles_votes)
        if pref_votes >= 25000:
            res["is_prefix_mode"] = True
            return res

    # 5. Token-by-token typo autocorrect (and joined-name expansion like 'sahrukh' -> 'shah rukh')
    corr_tokens: list[str] = []
    any_changed = False
    for tok in tokens:
        cand, _ = _best_token_correction(tok, fuzzy_index)
        if cand in joined_map:
            expanded = joined_map[cand]
            corr_tokens.extend(expanded.split())
            any_changed = True
        else:
            if cand != tok:
                any_changed = True
            corr_tokens.append(cand)

    corr_str = " ".join(corr_tokens).strip()
    if any_changed and corr_str and corr_str != q_norm:
        res["effective_query"] = corr_str
        res["corrected_query"] = corr_str
        res["did_autocorrect"] = True
        return res

    # 6. Prefix flag for multi-word prefix queries (e.g. 'avatar the way', 'the dark kn')
    if _max_prefix_title_votes(q_norm, top_titles_norm, top_titles_votes) > 0:
        res["is_prefix_mode"] = True

    return res
