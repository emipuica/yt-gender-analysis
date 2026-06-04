"""Phase 3 — Feature engineering.

Turns the cleaned, gender-labeled comments from Phase 2 into a numeric feature
matrix for modeling. The :class:`FeatureEngineer` exposes a single
``transform(df)`` method that adds sentiment, linguistic-style, TF-IDF/LDA
topic, video-engagement, and temporal features. All text-derived features are
reproducible from the comment text and video metadata alone.

Note on which text is used:
    * Most text features use the Phase 2 ``clean_text`` column.
    * ``capital_ratio`` and ``emoji_count`` are computed from ``text_original``
      (the spec requires "before lowercasing" / "before cleaning").
    * ``has_mention`` is computed from ``text_original`` (``@`` is stripped
      during cleaning).

Running this module as a script (``python -m src.features``) loads
``comments_clean.csv``, runs the pipeline, and writes ``features.csv`` plus the
fitted TF-IDF and LDA models.
"""

from __future__ import annotations

import re

import emoji
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import config

_MENTION_RE = re.compile(r"@\w+")
_WORD_RE = re.compile(r"\w+")
_QUESTION_WORD_RE = re.compile(
    r"\b(" + "|".join(config.QUESTION_WORDS) + r")\b", flags=re.IGNORECASE
)


class FeatureEngineer:
    """Add engineered features to a cleaned comment dataframe.

    The topic features require fitting a ``TfidfVectorizer`` and
    ``LatentDirichletAllocation`` on the comment corpus; ``transform`` performs
    this fit on the input dataframe (i.e. it behaves as fit-transform) and the
    fitted models are retained for saving and reuse.

    Args:
        collection_date: Reference timestamp for ``video_age_days``. Defaults to
            the current UTC time. Pass a fixed value for fully reproducible runs.
        n_topics: Number of LDA topics. Defaults to ``config.N_TOPICS``.
        max_features: TF-IDF vocabulary cap. Defaults to
            ``config.TFIDF_MAX_FEATURES``.
        random_state: Seed for the LDA model. Defaults to ``config.RANDOM_STATE``.
    """

    def __init__(
        self,
        collection_date: pd.Timestamp | None = None,
        n_topics: int = config.N_TOPICS,
        max_features: int = config.TFIDF_MAX_FEATURES,
        random_state: int = config.RANDOM_STATE,
    ) -> None:
        if collection_date is None:
            self.collection_date = pd.Timestamp.now(tz="UTC")
        else:
            ts = pd.Timestamp(collection_date)
            self.collection_date = (
                ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            )
        self.n_topics = n_topics
        self.max_features = max_features
        self.random_state = random_state

        self._analyzer = SentimentIntensityAnalyzer()
        self.vectorizer: TfidfVectorizer | None = None
        self.lda: LatentDirichletAllocation | None = None

    # ------------------------------------------------------------------ #
    # Sentiment features
    # ------------------------------------------------------------------ #
    def add_sentiment_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add VADER sentiment features computed from ``clean_text``.

        Adds ``vader_compound``, ``vader_label`` (positive/neutral/negative),
        ``sentiment_strength`` (``abs(compound)``), and the binary flags
        ``is_positive`` / ``is_negative`` / ``is_neutral``.

        Args:
            df: Dataframe containing a ``clean_text`` column.

        Returns:
            The dataframe with sentiment columns added.
        """
        text = df["clean_text"].fillna("").astype(str)
        compound = text.apply(lambda t: self._analyzer.polarity_scores(t)["compound"])
        df["vader_compound"] = compound
        df["sentiment_strength"] = compound.abs()

        pos = compound >= config.VADER_POS_THRESHOLD
        neg = compound <= config.VADER_NEG_THRESHOLD
        df["vader_label"] = np.select(
            [pos, neg], ["positive", "negative"], default="neutral"
        )
        df["is_positive"] = pos.astype(int)
        df["is_negative"] = neg.astype(int)
        df["is_neutral"] = (~pos & ~neg).astype(int)
        return df

    # ------------------------------------------------------------------ #
    # Linguistic-style features
    # ------------------------------------------------------------------ #
    def add_linguistic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add linguistic-style features from cleaned and original text.

        Adds character/word counts, average word length, exclamation/question
        counts, capital ratio (from original text), emoji count (from original
        text), ``has_mention``, and ``is_question``.

        Args:
            df: Dataframe with ``clean_text`` and (ideally) ``text_original``.

        Returns:
            The dataframe with linguistic-style columns added.
        """
        clean = df["clean_text"].fillna("").astype(str)
        original = df.get("text_original", clean).fillna("").astype(str)

        df["comment_length"] = clean.str.len()
        words = clean.apply(lambda t: _WORD_RE.findall(t))
        df["word_count"] = words.apply(len)
        df["avg_word_length"] = words.apply(
            lambda ws: float(np.mean([len(w) for w in ws])) if ws else 0.0
        )
        df["exclamation_count"] = clean.str.count("!")
        df["question_count"] = clean.str.count(r"\?")

        # capital_ratio from ORIGINAL text (before lowercasing).
        def _capital_ratio(t: str) -> float:
            alpha = [c for c in t if c.isalpha()]
            if not alpha:
                return 0.0
            return sum(c.isupper() for c in alpha) / len(alpha)

        df["capital_ratio"] = original.apply(_capital_ratio)
        # emoji_count from ORIGINAL text (before emojis were stripped).
        df["emoji_count"] = original.apply(lambda t: emoji.emoji_count(t))
        df["has_mention"] = original.apply(
            lambda t: int(bool(_MENTION_RE.search(t)))
        )

        ends_q = clean.str.rstrip().str.endswith("?")
        has_qword = clean.apply(lambda t: bool(_QUESTION_WORD_RE.search(t)))
        df["is_question"] = (ends_q | has_qword).astype(int)
        return df

    # ------------------------------------------------------------------ #
    # TF-IDF + LDA topic features
    # ------------------------------------------------------------------ #
    def add_topic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit TF-IDF + LDA on the corpus and add per-comment topic features.

        Fits ``TfidfVectorizer(max_features, ngram_range=(1,2),
        sublinear_tf=True)`` and ``LatentDirichletAllocation(n_components)`` on
        the ``clean_text`` corpus, then adds ``topic_0..topic_{n-1}`` (the topic
        probability distribution) and ``dominant_topic`` (argmax).

        Args:
            df: Dataframe with a ``clean_text`` column.

        Returns:
            The dataframe with topic columns added.
        """
        corpus = df["clean_text"].fillna("").astype(str)

        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=config.TFIDF_NGRAM_RANGE,
            sublinear_tf=True,
            stop_words="english",
        )
        tfidf = self.vectorizer.fit_transform(corpus)

        self.lda = LatentDirichletAllocation(
            n_components=self.n_topics,
            random_state=self.random_state,
            learning_method="batch",
        )
        topic_dist = self.lda.fit_transform(tfidf)

        topic_cols = [f"topic_{i}" for i in range(self.n_topics)]
        topics_df = pd.DataFrame(topic_dist, columns=topic_cols, index=df.index)
        df = pd.concat([df, topics_df], axis=1)
        df["dominant_topic"] = topic_dist.argmax(axis=1)
        return df

    def get_top_words_per_topic(self, n_words: int = 10) -> dict[int, list[str]]:
        """Return the top words for each fitted LDA topic.

        Args:
            n_words: Number of top words per topic.

        Returns:
            A dict mapping topic index -> list of top words.

        Raises:
            RuntimeError: If the models have not been fitted yet.
        """
        if self.vectorizer is None or self.lda is None:
            raise RuntimeError("Call add_topic_features/transform before this method.")
        feature_names = self.vectorizer.get_feature_names_out()
        top: dict[int, list[str]] = {}
        for idx, component in enumerate(self.lda.components_):
            top_indices = component.argsort()[: -n_words - 1 : -1]
            top[idx] = [feature_names[i] for i in top_indices]
        return top

    # ------------------------------------------------------------------ #
    # Engagement-ratio features (video-level, on each comment row)
    # ------------------------------------------------------------------ #
    def add_engagement_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add video-level engagement-ratio features onto each comment row.

        Adds ``like_rate``, ``comment_rate``, ``log_views``, ``log_likes``, and
        ``video_age_days``. ``like_count``/``comment_count``/``view_count`` here
        are the video-level statistics carried over from the merge.

        Args:
            df: Dataframe with video statistics and ``publish_date``.

        Returns:
            The dataframe with engagement-ratio columns added.
        """
        views = pd.to_numeric(df.get("view_count"), errors="coerce").fillna(0)
        likes = pd.to_numeric(df.get("like_count"), errors="coerce").fillna(0)
        comments = pd.to_numeric(df.get("comment_count"), errors="coerce").fillna(0)

        denom = views.clip(lower=1)
        df["like_rate"] = likes / denom
        df["comment_rate"] = comments / denom
        df["log_views"] = np.log1p(views)
        df["log_likes"] = np.log1p(likes)

        publish = pd.to_datetime(df.get("publish_date"), errors="coerce", utc=True)
        df["video_age_days"] = (self.collection_date - publish).dt.days
        return df

    # ------------------------------------------------------------------ #
    # Temporal features (comment-level)
    # ------------------------------------------------------------------ #
    def add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add temporal features derived from the comment timestamp.

        Adds ``comment_hour``, ``comment_day_of_week`` (0=Mon), ``is_weekend``,
        ``is_peak_hour`` (hours 11-13 or 19-21), and ``days_since_publish``
        (comment date minus video publish date).

        Args:
            df: Dataframe with ``published_at`` and ``publish_date``.

        Returns:
            The dataframe with temporal columns added.
        """
        comment_dt = pd.to_datetime(df.get("published_at"), errors="coerce", utc=True)
        publish_dt = pd.to_datetime(df.get("publish_date"), errors="coerce", utc=True)

        df["comment_hour"] = comment_dt.dt.hour
        df["comment_day_of_week"] = comment_dt.dt.dayofweek
        df["is_weekend"] = (comment_dt.dt.dayofweek >= 5).astype("Int64")
        df["is_peak_hour"] = comment_dt.dt.hour.isin(config.PEAK_HOURS).astype("Int64")
        df["days_since_publish"] = (comment_dt - publish_dt).dt.days
        return df

    # ------------------------------------------------------------------ #
    # Orchestration
    # ------------------------------------------------------------------ #
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run the full feature-engineering pipeline on a comment dataframe.

        Adds sentiment, linguistic-style, TF-IDF/LDA topic, engagement-ratio,
        and temporal features. The input is not mutated.

        Args:
            df: A cleaned, gender-labeled comment dataframe (Phase 2 output).

        Returns:
            A new dataframe with all engineered feature columns added.
        """
        df = df.copy().reset_index(drop=True)
        df = self.add_sentiment_features(df)
        df = self.add_linguistic_features(df)
        df = self.add_topic_features(df)
        df = self.add_engagement_features(df)
        df = self.add_temporal_features(df)
        return df

    def save_models(self) -> None:
        """Persist the fitted TF-IDF vectorizer and LDA model via joblib.

        Raises:
            RuntimeError: If the models have not been fitted yet.
        """
        if self.vectorizer is None or self.lda is None:
            raise RuntimeError("Nothing to save: fit the models via transform first.")
        joblib.dump(self.vectorizer, config.TFIDF_VECTORIZER_PKL)
        joblib.dump(self.lda, config.LDA_MODEL_PKL)
        print(f"Saved TF-IDF vectorizer -> {config.TFIDF_VECTORIZER_PKL}")
        print(f"Saved LDA model        -> {config.LDA_MODEL_PKL}")


def feature_summary(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Build a summary table (dtype, mean, std, % null) for the feature columns.

    Args:
        df: The feature dataframe.
        feature_cols: The columns to summarize.

    Returns:
        A dataframe indexed by feature name with ``dtype``, ``mean``, ``std``,
        and ``pct_null`` columns. Non-numeric features show NaN mean/std.
    """
    rows = []
    for col in feature_cols:
        series = df[col]
        numeric = pd.to_numeric(series, errors="coerce")
        rows.append(
            {
                "feature": col,
                "dtype": str(series.dtype),
                "mean": numeric.mean(),
                "std": numeric.std(),
                "pct_null": 100 * series.isna().mean(),
            }
        )
    return pd.DataFrame(rows).set_index("feature")


# Canonical list of engineered feature columns (used for the summary table).
ENGINEERED_FEATURES: list[str] = [
    # sentiment
    "vader_compound", "vader_label", "sentiment_strength",
    "is_positive", "is_negative", "is_neutral",
    # linguistic
    "comment_length", "word_count", "avg_word_length", "exclamation_count",
    "question_count", "capital_ratio", "emoji_count", "has_mention", "is_question",
    # topics
    *[f"topic_{i}" for i in range(config.N_TOPICS)], "dominant_topic",
    # engagement
    "like_rate", "comment_rate", "log_views", "log_likes", "video_age_days",
    # temporal
    "comment_hour", "comment_day_of_week", "is_weekend", "is_peak_hour",
    "days_since_publish",
]


def run_feature_engineering(save: bool = True) -> pd.DataFrame:
    """Load the clean comments, engineer features, and write ``features.csv``.

    Args:
        save: If True, write ``features.csv`` and the fitted models.

    Returns:
        The full feature dataframe.

    Raises:
        FileNotFoundError: If the Phase 2 clean CSV is missing.
    """
    if not config.COMMENTS_CLEAN_CSV.exists():
        raise FileNotFoundError(
            f"Required Phase 2 file not found: {config.COMMENTS_CLEAN_CSV}\n"
            "Run Phase 2 (notebooks/02_preprocessing_eda.ipynb or "
            "`python -m src.preprocessor`) first."
        )

    df = pd.read_csv(config.COMMENTS_CLEAN_CSV)
    engineer = FeatureEngineer()
    features = engineer.transform(df)

    print("Top words per LDA topic:")
    for idx, words in engineer.get_top_words_per_topic(10).items():
        print(f"  topic_{idx}: {', '.join(words)}")

    if save:
        features.to_csv(config.FEATURES_CSV, index=False, encoding="utf-8")
        engineer.save_models()
        print(f"\nSaved {len(features)} rows x {features.shape[1]} cols -> {config.FEATURES_CSV}")

    return features


if __name__ == "__main__":
    run_feature_engineering()
