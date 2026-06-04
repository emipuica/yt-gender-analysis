# YouTube Gender Engagement Analysis

![Python](https://img.shields.io/badge/python-3.11-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/status-complete-brightgreen.svg)

**Master's project — Social Media Analytics**
*Do male and female audiences respond differently to informative short-form videos on YouTube?*

A reproducible, end-to-end data-science pipeline that collects YouTube data on informative
short-form videos (< 4 min) and analyzes whether **inferred-male** and **inferred-female**
commenters differ in sentiment, linguistic style, topic preference, and engagement behavior.
The pipeline spans data collection, NLP preprocessing, feature engineering, machine-learning
modeling, statistical testing, and a business-oriented interpretation.

> [!IMPORTANT]
> **Gender is *inferred*, not observed.** Labels are derived from commenter display names via
> `gender-guesser` and `genderize.io`. This is a research proxy, not ground truth, and uses a
> binary framing that cannot represent non-binary identities. Every result describes
> *inferred-gender groups*. See the full ethics & limitations discussion in
> [`notebooks/05_results_business.ipynb`](notebooks/05_results_business.ipynb).

---

## Key findings

From a sample of **1,276 gender-labeled comments** across **232 informative short-form videos**:

- **Small but statistically significant differences exist.** Inferred-female commenters are
  more positive (mean VADER compound **0.305 vs 0.224**, Mann-Whitney *p* = 0.0016) and use
  more exclamation marks (**0.29 vs 0.16** per comment, *p* = 0.0004). Effect sizes are small
  (Cohen's *d* ≈ 0.2).
- **Gender is *not* predictable** from comment behavior: three classifiers (Logistic
  Regression, Random Forest, LinearSVC) across four feature sets all performed near chance
  (best **AUC ≈ 0.55**).
- **Topic interest is shared**, not split (chi-square of topic × gender: *p* = 0.69).
- **Engagement is driven by reach, not wording** — `log_views`, `days_since_publish`, and
  comment/like rates dominate the per-gender engagement models for both groups.
- **Behavioral clusters cut across gender** (KMeans k = 4; three of four clusters ≈ 44–46%
  female), so natural behavior groups are organized by *how* people engage, not by gender.

**Takeaway:** differences are real but too small to justify gender-based targeting or
ranking — a conclusion that is both analytically and ethically sound.

---

## Repository structure

```
.
├── run_pipeline.py            # one-command orchestrator (phases 2–5, or 1–5 with --collect)
├── config.py                  # API keys (from .env), search queries, paths, constants
├── requirements.txt           # pinned dependencies
├── .env.example               # template for required env vars (no real keys)
├── .gitignore
├── LICENSE                    # MIT
├── data/                      # all contents gitignored (raw data + outputs are not committed)
│   ├── raw/                   # CSVs written by the collector
│   ├── processed/             # cleaned datasets, feature matrix, fitted models
│   └── results/               # metrics, plots, SHAP, statistical tests
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_preprocessing_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_ml_models.ipynb
│   └── 05_results_business.ipynb
└── src/
    ├── collector.py           # YouTube Data API v3 collection + gender inference
    ├── preprocessor.py        # text cleaning, dataset merge/filter, EDA plots
    ├── features.py            # sentiment, linguistic, TF-IDF/LDA, engagement, temporal features
    ├── models.py              # gender classifier, engagement regressor, clustering, stats, SHAP
    └── visualizer.py          # synthesized result visualizations
```

> Raw data and generated outputs are intentionally **not committed** (`data/` is gitignored):
> they contain third-party YouTube comment text and are fully regenerable from the code.

---

## Setup

Requires **Python 3.11**.

```bash
git clone https://github.com/<your-username>/youtube-gender-analysis.git
cd youtube-gender-analysis

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt

copy .env.example .env        # Windows  (cp .env.example .env on macOS/Linux)
# Edit .env and set YOUTUBE_API_KEY=your_key_here
```

### Getting a YouTube Data API v3 key

1. Go to <https://console.cloud.google.com/>.
2. Create a project → enable **YouTube Data API v3**.
3. Create credentials → **API key** → copy it into `.env` as `YOUTUBE_API_KEY`.
4. The daily quota is **10,000 units**; the collector logs estimated usage as it runs.

`genderize.io` works on its free anonymous tier (1000 lookups/day); a key is optional.

---

## Usage

### One command

```bash
python run_pipeline.py             # phases 2–5 on already-collected data (~20s)
python run_pipeline.py --collect   # phases 1–5, re-collecting from YouTube (uses API quota)
python run_pipeline.py --from features   # resume from a given phase onward
```

`run_pipeline.py` runs each phase in order, stops with a clear message if a required input
file is missing, and prints per-phase timing. Phase 1 (collection) is skipped by default
because it consumes YouTube API quota — add `--collect` to include it.

### Phase by phase

Each phase has a `src/` module (importable and runnable as a script) and a matching notebook.
Phases run in order; each reads the previous phase's output files.

| Phase | Module (script) | Notebook | Key outputs |
|------|------------------|----------|-------------|
| 1 — Collection | `python -m src.collector` | `01_data_collection.ipynb` | `videos_raw.csv`, `comments_raw.csv`, `genderize_cache.json` |
| 2 — Preprocessing & EDA | `python -m src.preprocessor` | `02_preprocessing_eda.ipynb` | `comments_clean.csv`, `comments_balanced.csv`, EDA plots |
| 3 — Feature engineering | `python -m src.features` | `03_feature_engineering.ipynb` | `features.csv`, `tfidf_vectorizer.pkl`, `lda_model.pkl` |
| 4 — ML modeling | `python -m src.models` | `04_ml_models.ipynb` | `best_gender_classifier.pkl`, results CSVs, model/SHAP plots |
| 5 — Results & business | `python -m src.visualizer` | `05_results_business.ipynb` | 5 summary plots + business/ethics writeup |

The notebooks are designed to run top-to-bottom (`Kernel → Restart & Run All`) and render all
tables and plots inline.

---

## Methodology

- **Collection** — `YouTubeCollector` searches short-form (`videoDuration=short`) informative
  videos across STEM, history, language, finance, and health queries, collects metadata and
  top-level comments, and infers a binary gender from each commenter's display name
  (`gender-guesser` → `genderize.io` fallback, with on-disk caching and quota tracking).
- **Preprocessing** — comment text is cleaned (URLs/mentions/emojis removed, hashtag words and
  sentiment punctuation kept, stopwords retained), merged with video metadata, filtered to
  confident-gender rows, and balanced when needed.
- **Features** — VADER sentiment, linguistic style (length, punctuation, capitalization,
  emoji, question detection), TF-IDF (1–2 grams) → LDA (10 topics), video engagement ratios,
  and temporal features.
- **Modeling** — (A) gender classification with 5-fold stratified CV across four feature sets,
  (B) per-gender engagement regression on `log1p(comment_likes)`, (C) KMeans behavioral
  clustering, plus Mann-Whitney U / chi-square tests and SHAP interpretability.
- **Reproducibility** — all stochastic steps use `random_state=42`; plots are saved before
  display so the pipeline runs headlessly.

---

## Limitations

This is exploratory research, not a production or decision-making system. In brief:

- Gender is an **inferred binary proxy** from names — mislabeled handles, non-binary erasure,
  and cultural name bias all apply.
- YouTube now shows **`@handles`**, so only ~16% of collected comments resolve to a confident
  gender; the analyzed sample is a small, non-random slice.
- **Commenters ≠ viewers**, effect sizes are small, and the corpus contains real-world noise
  (e.g. a crypto-spam campaign that surfaced as its own topic).

Any applied use must be validated against first-party, consented demographic data. The full
discussion is in [`notebooks/05_results_business.ipynb`](notebooks/05_results_business.ipynb).

---

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

Built for a Social Media Analytics master's course. Uses the YouTube Data API v3,
`gender-guesser`, `genderize.io`, scikit-learn, VADER, and SHAP.
