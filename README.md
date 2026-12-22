# CineFlix — Movies & TV Series Recommendation System

A fast, single-page **Streamlit** web application for discovering Movies and TV Series across **1,073,835+ IMDb titles** (`1947–2032`, **30 genres**, **239 countries**), featuring smart prefix & typo auto-correct search, high-speed tiered Parquet/binary caching, hybrid TF-IDF similarity recommendations, inline official trailers, TV series season/episode breakdowns, corner Watchlist bookmarking, 24h AI-assisted catalog auto-sync, and an integrated Movie Guide chatbot.

## Key Features

- **Single-Page Discovery (`Explore`)**: Filter directly on the main screen by **Genre** (30 categories), **Release Year** (era presets or individual years `1947–2032`), **Country** (239 countries), and **Movies / Series**, plus a compact **More Settings** popover (**Format**, **Min IMDb Rating**, **Movies per Page** `12–60`, **Sort By**, **Reset All**, and **Sync New Movies**).
- **Smart Prefix & Typo Auto-Correct Search**:
  - **Prefix Matching**: Typing short prefixes like `"a"` or `"ave"` immediately surfaces titles starting with that prefix (e.g., *Avatar*, *Attack on Titan*, *Avengers: Endgame*, *Avenue 5*).
  - **Fuzzy Typo Resolution**: Automatically corrects misspellings, dropped vowels, transpositions, joined names, and blockbusters acronyms using SymSpell 1-deletes, consonant skeletons, Damerau-Levenshtein edit distance, and character n-grams (e.g., `avegers` → `avengers`, `puspa` → `pushpa`, `kfg` → `kgf`, `cristopher nolan` → `christopher nolan`, `ddlj` → `dilwale dulhania le jayenge`), with a one-click raw-search toggle and Clear button.
- **High-Speed Tiered Caching**:
  - Cold startup loads a lean `39.2 MB` `movies_core.parquet` index (`~9.5s` full cold browser render).
  - Explore search runs sub-second (`~94–500 ms` query scoring) over a compact 2-column `movies_search.parquet` index and a binary `marshal` + uncompressed CSC `fuzzy_index_v5` cache, deferring heavy TF-IDF matrix loading until needed for semantic mood queries or `Similar Titles`.
- **Rich Poster Grid, Corner Watchlist & Detail Modal**:
  - Hover any poster card for quick title info; bookmark or remove titles anytime from the top-right corner **Watchlist (`♡`/`♥`)** button and manage saved items in the **Watchlist** tab.
  - Click any poster to view full 28-column details via single-row Parquet pushdown: tagline, IMDb rating & vote count, audience quality meter, cast, director/network, country, language, storyline, **TV series season & episode counts**, OTT lookup link, and **inline official trailer** playback.
- **Similar Titles Engine**: Hybrid recommender combining 20,000-feature TF-IDF cosine similarity, genre Jaccard overlap, country & content-type affinity, era proximity, and IMDb Bayesian weighted ratings.
- **CineFlix Movie Guide Chatbot & 24h AI Auto-Sync**:
  - Groq/xAI-powered assistant grounded in both the local catalog and live IMDb/web/Wikipedia data, strictly scoped to Movies & TV Series.
  - Background + manual **AI Auto-Sync** discovers recent/upcoming releases from iTunes, TVMaze, and AI feeds, verifies them on IMDb, and appends them incrementally to the CSV and Parquet/TF-IDF caches.

## Project Structure

| File | Purpose |
| :--- | :--- |
| `app.py` | Single-page Velvet Theatre UI (`Explore`, `Similar Titles`, `Watchlist`), sliders, detail modal, corner Watchlist toggles, and chatbot dialog |
| `data_pipeline.py` | Dataset preprocessing, lean `movies_core` & `movies_search` Parquet caches, `search_movies_fast`, hybrid recommender, live posters, trailers, TVMaze episode counts, and persistent watchlist |
| `fuzzy_search.py` | Prefix resolver and binary `marshal`/CSC fuzzy autocorrect engine (`fuzzy_index_v5`) |
| `chatbot_engine.py` | Hybrid catalog + live web/IMDb/Wikipedia retrieval and Groq/xAI Movie Guide chatbot |
| `auto_updater.py` | 24-hour background & manual AI + live feed movie/series discovery, IMDb verification, and incremental cache updater |
| `requirements.txt` | Python dependencies (`streamlit`, `pandas`, `numpy`, `scikit-learn`, `scipy`, `joblib`, `pyarrow`, `requests`, `reportlab`) |
| `CineFlix_Project_Report.pdf` | Project overview, system architecture, and screenshots of the working UI |

## Local Setup

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd "cine flix"
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure your API key**
   Copy `.env.example` to `.env` and add your Groq (`gsk_...`) or xAI (`xai-...`) API key:
   ```bash
   cp .env.example .env
   ```
   *(Or set `GROQ_API_KEY = "..."` in `.streamlit/secrets.toml`.)*

4. **Dataset (`cineflix_movies_series.csv`)**
   Place `cineflix_movies_series.csv` in the project root directory (gitignored due to GitHub's 100 MB file size limit; Parquet/fuzzy caches build automatically in `.cineflix_cache/` on first run).

5. **Run the app**
   ```bash
   streamlit run app.py
   ```
