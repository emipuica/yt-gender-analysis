"""Central configuration for the YouTube gender engagement analysis project.

Holds API credentials (loaded from the environment), search queries, path
constants, and tunable collection parameters. No other module should hardcode
paths or magic numbers -- import them from here.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load variables from a .env file in the project root (if present) into os.environ.
load_dotenv()

# Silence joblib/loky's "could not find the number of physical cores" warning on
# Windows environments without `wmic` on PATH. Setting it strictly below the
# logical core count makes loky short-circuit before the physical-core probe.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 4) - 1)))

# --------------------------------------------------------------------------- #
# Credentials (loaded from environment / .env -- never hardcode real keys)
# --------------------------------------------------------------------------- #
YOUTUBE_API_KEY: str | None = os.getenv("YOUTUBE_API_KEY")
GENDERIZE_API_KEY: str | None = os.getenv("GENDERIZE_API_KEY") or None

# --------------------------------------------------------------------------- #
# Paths -- everything is derived from this file's location via pathlib
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
RESULTS_DIR: Path = DATA_DIR / "results"
EDA_DIR: Path = RESULTS_DIR / "eda"

# Raw output files written by the collection scripts.
VIDEOS_RAW_CSV: Path = RAW_DIR / "videos_raw.csv"
COMMENTS_RAW_CSV: Path = RAW_DIR / "comments_raw.csv"
GENDERIZE_CACHE_JSON: Path = RAW_DIR / "genderize_cache.json"

# Processed datasets written by Phase 2 preprocessing.
COMMENTS_CLEAN_CSV: Path = PROCESSED_DIR / "comments_clean.csv"
COMMENTS_BALANCED_CSV: Path = PROCESSED_DIR / "comments_balanced.csv"

# Phase 2 filtering / balancing parameters.
MIN_COMMENT_LENGTH: int = 10          # drop cleaned comments shorter than this
MAX_GENDER_IMBALANCE_RATIO: float = 3.0   # undersample if majority:minority exceeds this

# Phase 3 feature-engineering outputs and parameters.
FEATURES_CSV: Path = PROCESSED_DIR / "features.csv"
TFIDF_VECTORIZER_PKL: Path = PROCESSED_DIR / "tfidf_vectorizer.pkl"
LDA_MODEL_PKL: Path = PROCESSED_DIR / "lda_model.pkl"

TFIDF_MAX_FEATURES: int = 5000
TFIDF_NGRAM_RANGE: tuple[int, int] = (1, 2)
N_TOPICS: int = 10
VADER_POS_THRESHOLD: float = 0.05     # vader_compound >= -> positive
VADER_NEG_THRESHOLD: float = -0.05    # vader_compound <= -> negative
PEAK_HOURS: tuple[int, ...] = (11, 12, 13, 19, 20, 21)  # is_peak_hour flag
QUESTION_WORDS: tuple[str, ...] = ("who", "what", "why", "how", "when", "where")

# Phase 4 modeling outputs and parameters.
BEST_GENDER_CLASSIFIER_PKL: Path = RESULTS_DIR / "best_gender_classifier.pkl"
FEATURE_IMPORTANCE_PLOT: Path = RESULTS_DIR / "feature_importance_by_gender.png"
ELBOW_PLOT: Path = RESULTS_DIR / "cluster_elbow.png"
CLUSTER_RADAR_PLOT: Path = RESULTS_DIR / "cluster_radar.png"
STATISTICAL_TESTS_CSV: Path = RESULTS_DIR / "statistical_tests.csv"
CLASSIFIER_RESULTS_CSV: Path = RESULTS_DIR / "gender_classifier_results.csv"
SHAP_SUMMARY_PLOT: Path = RESULTS_DIR / "shap_summary.png"
SHAP_BAR_PLOT: Path = RESULTS_DIR / "shap_bar.png"

CV_FOLDS: int = 5
TEST_SIZE: float = 0.2
RF_REGRESSOR_N_ESTIMATORS: int = 200
RF_REGRESSOR_MAX_DEPTH: int = 12
KMEANS_K_RANGE: tuple[int, ...] = (2, 3, 4, 5)

# Phase 5 result visualization outputs.
SENTIMENT_COMPARISON_PLOT: Path = RESULTS_DIR / "sentiment_comparison.png"
TOPIC_DISTRIBUTION_PLOT: Path = RESULTS_DIR / "topic_distribution_by_gender.png"
ENGAGEMENT_HEATMAP_PLOT: Path = RESULTS_DIR / "engagement_heatmap.png"
CLASSIFIER_ROC_PLOT: Path = RESULTS_DIR / "classifier_roc.png"
CLUSTER_GENDER_BREAKDOWN_PLOT: Path = RESULTS_DIR / "cluster_gender_breakdown.png"

# Ensure the directory tree exists on import so scripts can write freely.
for _dir in (RAW_DIR, PROCESSED_DIR, RESULTS_DIR, EDA_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Search configuration
# --------------------------------------------------------------------------- #
# Informative short-form topic queries. Spread across STEM, history, language,
# finance, and health to avoid single-domain bias (see "Key Design Decisions").
SEARCH_QUERIES: list[str] = [
    # STEM
    "science explained",
    "physics explained",
    "math tutorial",
    "tech explained",
    # History & language
    "history facts",
    "language learning tips",
    # Finance
    "personal finance tips",
    "investing explained",
    # Health
    "health tips",
    "nutrition facts explained",
]

# --------------------------------------------------------------------------- #
# Collection parameters
# --------------------------------------------------------------------------- #
MAX_VIDEOS_PER_QUERY: int = 500       # paginate up to this many videos per topic
MAX_RESULTS_PER_PAGE: int = 50        # YouTube API hard cap per search/list page
MAX_COMMENTS_PER_VIDEO: int = 100     # top-level comments collected per video
VIDEO_DURATION: str = "short"         # < 4 minutes (short-form definition)
SEARCH_TYPE: str = "video"
RELEVANCE_LANGUAGE: str = "en"        # bias toward English-language results
SEARCH_REGION_CODE: str = "US"

# Quota accounting (units). YouTube Data API v3 daily quota is 10,000 units.
DAILY_QUOTA: int = 10_000
SEARCH_COST: int = 100                # search.list costs 100 units per call
VIDEO_DETAILS_COST: int = 1           # videos.list costs 1 unit per call
COMMENT_THREADS_COST: int = 1         # commentThreads.list costs 1 unit per call

# Retry / backoff settings for transient API failures (429 / 503).
MAX_RETRIES: int = 3
INITIAL_BACKOFF_SECONDS: float = 2.0

# genderize.io
GENDERIZE_API_URL: str = "https://api.genderize.io"
GENDERIZE_DAILY_LIMIT: int = 1000     # free tier lookups per day
GENDERIZE_BATCH_SIZE: int = 10        # names per batched request

# Reproducibility
RANDOM_STATE: int = 42

# YouTube video category id -> human-readable name (US defaults). Used for
# labeling EDA plots; ids not listed here fall back to their numeric string.
CATEGORY_NAMES: dict[str, str] = {
    "1": "Film & Animation",
    "2": "Autos & Vehicles",
    "10": "Music",
    "15": "Pets & Animals",
    "17": "Sports",
    "19": "Travel & Events",
    "20": "Gaming",
    "22": "People & Blogs",
    "23": "Comedy",
    "24": "Entertainment",
    "25": "News & Politics",
    "26": "Howto & Style",
    "27": "Education",
    "28": "Science & Technology",
    "29": "Nonprofits & Activism",
}
