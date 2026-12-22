# CineFlix — Movies & TV Series Recommendation System

A fast, single-page Streamlit web application for discovering Movies and TV Series across **1.07M+ IMDb titles**, featuring multi-facet filtering, hybrid similarity recommendations, live official trailers, TV series episode/season counts, persistent Watchlist, AI-assisted catalog auto-sync, and an integrated Movie Guide chatbot.

## Key Features
- **Single-Page Discovery**: Filter by Genre, Release Year, Country, Movies/Series, Format, Minimum IMDb Rating, and Sort Order (`Smart Recommendation Score`, `Highest IMDb Rating`, `Most Popular`, `Newest Releases`), with a paginated poster grid + slider (`12`–`60` per page).
- **Rich Poster Cards & Detail Modal**: Hover any poster for quick title info; click the top-right corner heart (`♡`/`♥`) to bookmark to your persistent **Watchlist** tab, or click the poster to view cast, director/network, storyline, audience quality index, **TV series episode & season breakdown**, OTT search link, and inline **Official Trailer** playback.
- **Similar Titles Engine**: Combines 20,000-feature TF-IDF vectors, genre Jaccard overlap, country & content-type affinity, era proximity, and IMDb Bayesian weighted ratings.
- **CineFlix Movie Guide (Chatbot)**: Hybrid retrieval over the local catalog plus live web/Wikipedia/IMDb results, strictly scoped to Movies & TV Series.
- **AI & Live Auto-Sync**: Checks iTunes, TVMaze, and AI discovery feeds with IMDb verification and appends new releases incrementally to the dataset and Parquet/TF-IDF caches.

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
   *(Or place `GROQ_API_KEY = "..."` in `.streamlit/secrets.toml`.)*

4. **Dataset (`cineflix_movies_series.csv`)**
   Place `cineflix_movies_series.csv` in the project root directory (excluded from regular Git tracking due to GitHub's 100 MB file limit).

5. **Run the app**
   ```bash
   streamlit run app.py
   ```
