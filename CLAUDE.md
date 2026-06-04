# CLAUDE.md — YouTube Gender Engagement Analysis
## Master's Project: Gender-Based Differences in Audience Responses to Informative Short-Form Videos on YouTube

---

## Project Overview

This project collects and analyzes YouTube data to study whether male and female audiences
respond differently to informative short-form videos. The output is a reproducible,
well-documented analysis pipeline that covers data collection, NLP preprocessing, feature
engineering, ML modeling, and business-oriented interpretation.

The work fulfills a Social Media Analytics master's course requirement. The final deliverable
is a set of Jupyter notebooks, a results report, and a business framework section.

---

## Repository Structure to Create

```
youtube-gender-analysis/
├── CLAUDE.md                        ← this file
├── README.md                        ← project description + setup instructions
├── requirements.txt                 ← all pip dependencies, pinned
├── config.py                        ← API keys (loaded from .env), search queries, constants
├── .env.example                     ← template showing which env vars are needed (no real keys)
├── .gitignore                       ← exclude .env, data/raw/, __pycache__, etc.
│
├── data/
│   ├── raw/                         ← CSVs written by collection scripts (gitignored)
│   ├── processed/                   ← cleaned datasets ready for modeling
│   └── results/                     ← model outputs, evaluation metrics, plots
│
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_preprocessing_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_ml_models.ipynb
│   └── 05_results_business.ipynb
│
└── src/
    ├── collector.py                 ← YouTube API data collection functions
    ├── preprocessor.py              ← text cleaning and gender inference
    ├── features.py                  ← feature engineering pipeline
    ├── models.py                    ← ML model training and evaluation
    └── visualizer.py                ← all plotting functions
```

---

## Phase-by-Phase Implementation Instructions

### Phase 1 — Data Collection (`src/collector.py` + `notebooks/01_data_collection.ipynb`)

Build a `YouTubeCollector` class that wraps the YouTube Data API v3. The class must:

**Video search:**
- Search for informative short-form videos using a list of topic queries defined in `config.py`
  (e.g. `["science explained", "history facts", "math tutorial", "tech explained", "health tips"]`)
- Filter by `videoDuration=short` (under 4 minutes) and `type=video`
- Collect for each video: `video_id`, `title`, `description`, `channel_id`, `channel_title`,
  `publish_date`, `view_count`, `like_count`, `comment_count`, `duration`, `tags`, `category_id`
- Paginate with `nextPageToken` to collect up to 500 videos per query topic
- Respect the daily quota (10,000 units/day). Search costs 100 units; video details cost 1 unit.
  Log estimated quota usage after each batch.

**Comment collection:**
- For each video, collect up to 100 top-level comments using `commentThreads().list()`
- For each comment collect: `comment_id`, `video_id`, `author_display_name`, `author_channel_id`,
  `text_original`, `like_count`, `reply_count`, `published_at`, `updated_at`
- Skip videos with comments disabled (handle `HttpError 403`)
- Store comments in a separate CSV: `data/raw/comments_raw.csv`

**Gender inference:**
- Use the `gender-guesser` library (`pip install gender-guesser`) on `author_display_name`
- Extract the first token of the display name as the candidate first name
- Map `gender-guesser` outputs: `male` → `male`, `female` → `female`,
  `mostly_male` → `male`, `mostly_female` → `female`, `andy`/`unknown` → `unknown`
- Add a `gender_confidence` column: `high` for male/female, `low` for mostly_*, `none` for unknown
- Also attempt `genderize.io` API for names that return `unknown` from `gender-guesser`
  (free tier: 1000 lookups/day — batch them, cache results in `data/raw/genderize_cache.json`)
- Keep a `gender_method` column: `"name_guesser"`, `"genderize_api"`, or `"unknown"`

**Output files:**
- `data/raw/videos_raw.csv` — one row per video
- `data/raw/comments_raw.csv` — one row per comment with inferred gender columns

**Important implementation notes:**
- Load `API_KEY` from environment variable `YOUTUBE_API_KEY` via `python-dotenv`
- Add exponential backoff retry (max 3 attempts) on `HttpError 429` or `503`
- Print progress: `"Collected X videos, Y comments (quota used: ~Z units)"`
- All collection functions must be callable independently (not just from a notebook)

---

### Phase 2 — Preprocessing & EDA (`src/preprocessor.py` + `notebooks/02_preprocessing_eda.ipynb`)

**Text cleaning function `clean_comment(text: str) -> str`:**
- Lowercase
- Remove URLs (`https?://\S+`)
- Remove mentions (`@\w+`) and hashtags (`#\w+`) — keep the word, strip the `#`
- Remove emojis (use `emoji` library: `emoji.replace_emoji(text, replace='')`)
- Normalize whitespace
- Keep punctuation that carries sentiment (`!`, `?`)
- Do NOT strip stopwords at this stage — sentiment models need them

**Dataset merging and filtering:**
- Merge `videos_raw.csv` and `comments_raw.csv` on `video_id`
- Drop rows where `gender_confidence == "none"` (unknown gender)
- Drop comments shorter than 10 characters after cleaning
- Drop duplicate `comment_id` rows
- Report counts: total comments, male comments, female comments, unknown (dropped)

**Class balance check:**
- If male:female ratio exceeds 3:1, apply random undersampling on the majority class
  using `imbalanced-learn` (`RandomUnderSampler`) — keep a `_balanced` version of the dataset
  alongside the original; all ML in Phase 4 trains on both and reports both
- Plot the before/after distribution as a bar chart saved to `data/results/gender_balance.png`

**EDA plots — save all to `data/results/eda/`:**
1. `comment_length_by_gender.png` — violin plot of comment character length by gender
2. `engagement_by_gender.png` — side-by-side box plots of like_count and reply_count by gender
3. `publish_hour_heatmap.png` — heatmap of comment activity by hour of day × gender
4. `top_topics_wordcloud.png` — two word clouds side by side (male vs female), using `wordcloud` library
5. `video_category_dist.png` — bar chart of comment count per YouTube category_id, colored by gender

**Save processed dataset:**
- `data/processed/comments_clean.csv` — cleaned, merged, gender-labeled, with original balance
- `data/processed/comments_balanced.csv` — undersampled balanced version

---

### Phase 3 — Feature Engineering (`src/features.py` + `notebooks/03_feature_engineering.ipynb`)

Build a `FeatureEngineer` class with a `transform(df) -> pd.DataFrame` method that adds
the following columns to the dataframe. All features must be reproducible from the
cleaned comment text and video metadata alone.

**Sentiment features (per comment):**
- `vader_compound` — VADER compound score (`vaderSentiment` library)
- `vader_label` — `"positive"` / `"neutral"` / `"negative"` (thresholds: ≥0.05, ≤−0.05)
- `sentiment_strength` — `abs(vader_compound)` (how polarized, regardless of direction)
- `is_positive`, `is_negative`, `is_neutral` — binary flags

**Linguistic style features (per comment):**
- `comment_length` — character count after cleaning
- `word_count` — token count
- `avg_word_length` — mean character length per token
- `exclamation_count` — count of `!`
- `question_count` — count of `?`
- `capital_ratio` — ratio of uppercase characters to total alpha characters (before lowercasing)
- `emoji_count` — count of emojis in the original text (before cleaning)
- `has_mention` — binary: did comment mention another user (`@`)
- `is_question` — binary: does comment end with `?` or contain a question word (who/what/why/how/when/where)

**TF-IDF + LDA topic features:**
- Fit a `TfidfVectorizer(max_features=5000, ngram_range=(1,2), sublinear_tf=True)` on
  the full comment corpus
- Fit an `LDA(n_components=10, random_state=42)` on the TF-IDF matrix
- Add columns `topic_0` through `topic_9` (topic probability distribution per comment)
- Add `dominant_topic` — argmax of the topic distribution
- Save the vectorizer and LDA model to `data/processed/tfidf_vectorizer.pkl`
  and `data/processed/lda_model.pkl` using `joblib`
- Print the top 10 words per topic in the notebook

**Engagement ratio features (per video, merged onto comments):**
- `like_rate` — `like_count / max(view_count, 1)`
- `comment_rate` — `comment_count / max(view_count, 1)`
- `log_views` — `log1p(view_count)`
- `log_likes` — `log1p(like_count)`
- `video_age_days` — days since `publish_date` at collection time

**Temporal features (per comment):**
- `comment_hour` — hour of day (0–23)
- `comment_day_of_week` — 0=Monday, 6=Sunday
- `is_weekend` — binary
- `is_peak_hour` — binary: hours 11–13 or 19–21
- `days_since_publish` — days between video publish date and comment date

**Output:**
- `data/processed/features.csv` — full feature matrix with gender label and all engineered columns
- The notebook must print a summary table: feature name, dtype, mean, std, % null

---

### Phase 4 — ML Modeling (`src/models.py` + `notebooks/04_ml_models.ipynb`)

Implement three complementary ML tasks. All models trained on `features.csv`.

**Feature sets to use:**
- `TEXT_FEATURES` — TF-IDF matrix (dense representation via topic columns `topic_0`–`topic_9`)
- `ENGAGEMENT_FEATURES` — `[like_rate, comment_rate, log_views, comment_length, word_count,
  avg_word_length, exclamation_count, question_count, capital_ratio, emoji_count,
  is_question, has_mention, comment_hour, is_weekend, is_peak_hour, days_since_publish]`
- `SENTIMENT_FEATURES` — `[vader_compound, sentiment_strength, is_positive, is_negative]`
- `ALL_FEATURES` — union of the above three sets

**Task A — Gender classifier (can we predict gender from comment behavior?):**
- Models: Logistic Regression, Random Forest, LinearSVC (following the course `Text Classification` notebook pattern)
- Target: `gender` (binary: male / female)
- Train on `comments_balanced.csv` to avoid class imbalance
- Use `StratifiedKFold(n_splits=5)` cross-validation
- Report for each model + feature set combination: Accuracy, F1 (macro), AUC-ROC, confusion matrix
- Save best model to `data/results/best_gender_classifier.pkl`
- Interpretation: a classifier significantly above 50% accuracy means behavioral differences
  are detectable — this is a key result for your thesis

**Task B — Engagement predictor (predict log comment likes, separately per gender):**
- Follow the `Engagement Prediction with ML.ipynb` course notebook pattern exactly
- Model: `RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42)`
- Target: `log1p(comment_like_count)`
- Train one model on male comments only, one on female comments only
- Evaluate with RMSE, MAE, R² on held-out 20% test split
- Plot feature importances side by side (male model vs female model) — this is a key visual
  showing which features drive engagement differently by gender
- Save plot to `data/results/feature_importance_by_gender.png`

**Task C — Behavioral clustering (unsupervised, no gender label):**
- Input features: `ALL_FEATURES`
- Scale with `StandardScaler`
- Run `KMeans` with k=2,3,4,5 — plot elbow curve (inertia vs k)
- Choose best k by elbow, fit final model
- Add `cluster` column to the dataset
- Analyze cluster composition: what % of each cluster is male vs female?
- Plot cluster profiles as a radar/spider chart: mean value of 6 key features per cluster
- This tells you whether natural behavioral clusters align with gender or cut across it

**Statistical hypothesis tests:**
- For each of: `vader_compound`, `comment_length`, `exclamation_count`, `question_count`,
  `is_question`, `like_rate`
- Run `scipy.stats.mannwhitneyu` (male vs female) — non-parametric, no normality assumption
- Report: U statistic, p-value, effect size (Cohen's d), significant at α=0.05?
- Run `scipy.stats.chi2_contingency` on `dominant_topic × gender` — are topics distributed
  differently by gender?
- Save a clean results table to `data/results/statistical_tests.csv`

**Model interpretability:**
- Install and use `shap` library
- Compute SHAP values for the best gender classifier on the test set
- Plot: SHAP summary plot (beeswarm), SHAP bar chart (mean |SHAP|)
- Save to `data/results/shap_summary.png` and `data/results/shap_bar.png`

---

### Phase 5 — Results & Business Framework (`notebooks/05_results_business.ipynb`)

This notebook synthesizes findings for a non-technical reader. It must:

**Key result visualizations (save all to `data/results/`):**
1. `sentiment_comparison.png` — radar chart comparing male vs female mean values for:
   vader_compound, sentiment_strength, exclamation_count, question_count,
   comment_length (normalized), is_question
2. `topic_distribution_by_gender.png` — grouped bar chart: for each of the 10 LDA topics,
   show % of male vs female comments assigned to it as dominant topic
3. `engagement_heatmap.png` — heatmap: rows = gender, columns = video category,
   values = mean like_rate (use `seaborn.heatmap` with `annot=True`)
4. `classifier_roc.png` — ROC curves for all three classifier models on the same axes
5. `cluster_gender_breakdown.png` — stacked bar chart: for each cluster, show male/female split

**Business framework section:**
Write markdown cells (not just code) in the notebook explaining:
- **For content creators**: which video topics and posting strategies attract more engagement
  from each gender group, based on feature importance results
- **For brands**: how sentiment and linguistic style differences can inform comment monitoring
  and targeted response strategies
- **For platforms**: whether the detected gender differences are large enough to matter for
  recommendation algorithm design
Each section must reference specific numbers from your results (e.g. "Female commenters
show X% higher question rate, statistically significant at p<0.01 per Mann-Whitney U test").

**Ethics and limitations section (mandatory for thesis):**
Write a markdown cell covering:
- Gender inference via name is a proxy — not ground truth. Binary gender framing is a
  simplification. Acknowledge non-binary identities are invisible in this approach.
- `gender-guesser` accuracy varies by cultural name origin — discuss potential bias.
- YouTube comments are not representative of all viewers (comment ≠ watch).
- Self-selection: people who comment may differ systematically from passive viewers.
- Recommendation: any business application of these findings must be validated with
  first-party demographic data before acting on model outputs.

---

## Dependencies (`requirements.txt`)

```
google-api-python-client==2.126.0
google-auth==2.29.0
python-dotenv==1.0.1
gender-guesser==0.4.0
requests==2.31.0
pandas==2.2.2
numpy==1.26.4
scikit-learn==1.4.2
imbalanced-learn==0.12.2
scipy==1.13.0
vaderSentiment==3.3.2
emoji==2.11.1
wordcloud==1.9.3
matplotlib==3.8.4
seaborn==0.13.2
joblib==1.4.2
shap==0.45.0
jupyter==1.0.0
ipykernel==6.29.4
```

---

## Environment Setup

```bash
git clone <repo>
cd youtube-gender-analysis
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add: YOUTUBE_API_KEY=your_key_here
```

**Getting a YouTube Data API v3 key:**
1. Go to https://console.cloud.google.com/
2. Create a project → Enable "YouTube Data API v3"
3. Create credentials → API key → copy into `.env`
4. Daily quota is 10,000 units. The collector logs estimated usage.

---

## Coding Standards

- Every function must have a Google-style docstring: one-line summary, Args, Returns, Raises
- Use type hints on all function signatures
- No hardcoded file paths — use `pathlib.Path` and `config.py` constants
- Notebook cells must be runnable top-to-bottom with `Kernel → Restart & Run All`
- Each notebook starts with a markdown cell explaining what it does and what its inputs/outputs are
- Save every plot to `data/results/` before calling `plt.show()` — the CI/grader may be headless
- Random seeds: always pass `random_state=42` to sklearn objects for reproducibility
- Data files in `data/raw/` and `data/processed/` are gitignored; check in only the code

---

## Implementation Order

Implement in this exact order — each phase depends on the previous one's output files:

1. `config.py` + `.env.example` + `requirements.txt` + `.gitignore` + `README.md`
2. `src/collector.py` → `notebooks/01_data_collection.ipynb`
3. `src/preprocessor.py` → `notebooks/02_preprocessing_eda.ipynb`
4. `src/features.py` → `notebooks/03_feature_engineering.ipynb`
5. `src/models.py` → `notebooks/04_ml_models.ipynb`
6. `src/visualizer.py` → `notebooks/05_results_business.ipynb`

When starting each phase, first check that the required input CSV from the previous phase
exists in `data/processed/`. If it does not exist, print a clear error message with the
exact filename expected and stop — do not proceed with missing data.

---

## Key Design Decisions (do not change these)

- **Gender as binary proxy**: using `gender-guesser` + `genderize.io` on display names.
  This is a research limitation, not a product feature. Always label outputs as
  "inferred gender" not "gender".
- **Short-form = under 4 minutes**: use YouTube API `videoDuration=short` filter.
- **Informative content**: defined by search queries in `config.py` — queries should cover
  STEM, history, language, finance, and health topics to avoid single-domain bias.
- **Comment-level analysis**: the unit of analysis is the individual comment, not the video.
  Video-level aggregates are secondary metrics.
- **Balanced training**: always train classifiers on the balanced dataset but report
  evaluation metrics on the natural (unbalanced) test set to reflect real-world conditions.
- **Log-transform engagement targets**: following the course `Engagement Prediction with ML`
  notebook — engagement counts are power-law distributed, always log1p-transform before
  regression.
