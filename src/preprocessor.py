"""Phase 2 — Preprocessing & EDA.

Cleans raw comment text, merges the videos and comments datasets, filters to
confidently gender-labeled comments, optionally balances the gender classes via
random undersampling, and produces the exploratory-data-analysis plots.

The public orchestrator is :func:`run_preprocessing`. Every step is also a
standalone, independently callable function so the notebook can run the pipeline
piece by piece. Running this module as a script
(``python -m src.preprocessor``) performs the full preprocessing pass.
"""

from __future__ import annotations

import re
from pathlib import Path

import emoji
import matplotlib

matplotlib.use("Agg")  # headless-safe backend; notebooks override with %matplotlib inline
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from imblearn.under_sampling import RandomUnderSampler
from wordcloud import STOPWORDS, WordCloud

import config

# --------------------------------------------------------------------------- #
# Precompiled regexes for text cleaning
# --------------------------------------------------------------------------- #
_URL_RE = re.compile(r"https?://\S+")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_WHITESPACE_RE = re.compile(r"\s+")


# --------------------------------------------------------------------------- #
# Text cleaning
# --------------------------------------------------------------------------- #
def clean_comment(text: str) -> str:
    """Clean a single comment string for downstream NLP/sentiment analysis.

    Steps: lowercase, strip URLs, remove @mentions, strip the ``#`` from
    hashtags (keeping the word), remove emojis, and normalize whitespace.
    Sentiment-bearing punctuation (``!`` and ``?``) is preserved, and stopwords
    are intentionally **not** removed (sentiment models rely on them).

    Args:
        text: The original comment text. Non-string / missing values are
            treated as empty.

    Returns:
        The cleaned comment string (possibly empty).
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)           # drop @username mentions entirely
    text = _HASHTAG_RE.sub(r"\1", text)         # keep the hashtag word, strip the '#'
    text = emoji.replace_emoji(text, replace="")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the raw videos and comments CSVs produced by Phase 1.

    Returns:
        A ``(videos_df, comments_df)`` tuple.

    Raises:
        FileNotFoundError: If either raw CSV is missing, with a message naming
            the exact expected path.
    """
    for path in (config.VIDEOS_RAW_CSV, config.COMMENTS_RAW_CSV):
        if not path.exists():
            raise FileNotFoundError(
                f"Required Phase 1 file not found: {path}\n"
                "Run Phase 1 (notebooks/01_data_collection.ipynb or "
                "`python -m src.collector`) to generate the raw CSVs first."
            )
    videos_df = pd.read_csv(config.VIDEOS_RAW_CSV)
    comments_df = pd.read_csv(config.COMMENTS_RAW_CSV)
    return videos_df, comments_df


# --------------------------------------------------------------------------- #
# Merge & filter
# --------------------------------------------------------------------------- #
def merge_datasets(videos_df: pd.DataFrame, comments_df: pd.DataFrame) -> pd.DataFrame:
    """Merge comments with their parent video metadata on ``video_id``.

    The comment-level ``like_count`` and ``reply_count`` are renamed to
    ``comment_like_count`` / ``reply_count`` to avoid colliding with the
    video-level statistics, which keep their original names
    (``view_count``, ``like_count``, ``comment_count``).

    Args:
        videos_df: One row per video (from ``videos_raw.csv``).
        comments_df: One row per comment (from ``comments_raw.csv``).

    Returns:
        A comment-level dataframe enriched with video metadata columns.
    """
    comments = comments_df.rename(columns={"like_count": "comment_like_count"})

    video_cols = [
        "video_id", "search_query", "title", "channel_id", "channel_title",
        "publish_date", "view_count", "like_count", "comment_count",
        "duration", "tags", "category_id",
    ]
    video_cols = [c for c in video_cols if c in videos_df.columns]
    merged = comments.merge(videos_df[video_cols], on="video_id", how="left")
    return merged


def filter_comments(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean text and filter the merged comment dataframe.

    Applies :func:`clean_comment`, then drops: unknown-gender rows
    (``gender_confidence == "none"``), comments shorter than
    ``config.MIN_COMMENT_LENGTH`` characters after cleaning, and duplicate
    ``comment_id`` rows. A binary ``gender`` column is derived from
    ``inferred_gender`` for downstream modeling.

    Args:
        df: The merged comment-level dataframe.

    Returns:
        A ``(filtered_df, report)`` tuple, where ``report`` maps stage names to
        row counts (for printing a drop-by-drop summary).
    """
    report: dict[str, int] = {"initial": len(df)}

    df = df.copy()
    df["clean_text"] = df["text_original"].apply(clean_comment)

    # Drop duplicates by comment id first.
    df = df.drop_duplicates(subset="comment_id")
    report["after_dedup"] = len(df)

    # Drop unknown / no-confidence gender.
    df = df[df["gender_confidence"] != "none"]
    report["after_drop_unknown_gender"] = len(df)

    # Drop short comments (after cleaning).
    df = df[df["clean_text"].str.len() >= config.MIN_COMMENT_LENGTH]
    report["after_min_length"] = len(df)

    # Derive the binary modeling target.
    df["gender"] = df["inferred_gender"]
    df = df[df["gender"].isin(["male", "female"])]
    report["final"] = len(df)

    return df.reset_index(drop=True), report


def report_filtering(df_before: pd.DataFrame, report: dict[str, int]) -> pd.DataFrame:
    """Build a human-readable counts summary of the filtering pipeline.

    Args:
        df_before: The merged dataframe before filtering (for the gender split).
        report: The stage->count mapping returned by :func:`filter_comments`.

    Returns:
        A one-column dataframe summarizing counts at each stage plus the final
        male/female/unknown breakdown.
    """
    gender_counts = df_before.get("inferred_gender", pd.Series(dtype=str)).value_counts()
    rows = {
        "Total raw comments": report.get("initial", 0),
        "After dedup (comment_id)": report.get("after_dedup", 0),
        "After dropping unknown gender": report.get("after_drop_unknown_gender", 0),
        f"After dropping < {config.MIN_COMMENT_LENGTH} chars": report.get("after_min_length", 0),
        "Final (male+female)": report.get("final", 0),
        "  - male (raw)": int(gender_counts.get("male", 0)),
        "  - female (raw)": int(gender_counts.get("female", 0)),
        "  - unknown (dropped)": int(gender_counts.get("unknown", 0)),
    }
    return pd.DataFrame.from_dict(rows, orient="index", columns=["count"])


# --------------------------------------------------------------------------- #
# Class balance
# --------------------------------------------------------------------------- #
def balance_classes(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Undersample the majority gender if the imbalance exceeds the threshold.

    If ``majority:minority`` exceeds ``config.MAX_GENDER_IMBALANCE_RATIO``, uses
    ``imblearn.RandomUnderSampler`` (seeded with ``config.RANDOM_STATE``) to
    produce a 1:1 balanced copy. Otherwise returns a shuffled copy unchanged.

    Args:
        df: The filtered, gender-labeled comment dataframe.

    Returns:
        A ``(balanced_df, was_undersampled)`` tuple.
    """
    counts = df["gender"].value_counts()
    if len(counts) < 2 or counts.min() == 0:
        return df.copy(), False

    ratio = counts.max() / counts.min()
    if ratio <= config.MAX_GENDER_IMBALANCE_RATIO:
        # No undersampling needed; return a deterministic shuffle.
        return df.sample(frac=1.0, random_state=config.RANDOM_STATE).reset_index(drop=True), False

    rus = RandomUnderSampler(random_state=config.RANDOM_STATE)
    indices = df.index.to_numpy().reshape(-1, 1)
    resampled_idx, _ = rus.fit_resample(indices, df["gender"])
    balanced = df.loc[resampled_idx.ravel()].reset_index(drop=True)
    balanced = balanced.sample(frac=1.0, random_state=config.RANDOM_STATE).reset_index(drop=True)
    return balanced, True


# --------------------------------------------------------------------------- #
# Plotting helpers
# --------------------------------------------------------------------------- #
_GENDER_ORDER = ["female", "male"]
_GENDER_PALETTE = {"female": "#e377c2", "male": "#1f77b4"}


def _save(fig: plt.Figure, path: Path) -> None:
    """Save a figure to ``path`` (creating parent dirs) at 150 dpi.

    Args:
        fig: The matplotlib figure to save.
        path: Destination file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def plot_gender_balance(
    df_original: pd.DataFrame, df_balanced: pd.DataFrame, path: Path | None = None
) -> Path:
    """Plot gender distribution before vs after balancing.

    Args:
        df_original: The filtered dataset at its natural balance.
        df_balanced: The (possibly undersampled) balanced dataset.
        path: Output path. Defaults to ``data/results/gender_balance.png``.

    Returns:
        The path the figure was saved to.
    """
    path = path or (config.RESULTS_DIR / "gender_balance.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, data, title in (
        (axes[0], df_original, "Original (natural balance)"),
        (axes[1], df_balanced, "Balanced (undersampled)"),
    ):
        counts = data["gender"].value_counts().reindex(_GENDER_ORDER).fillna(0)
        ax.bar(counts.index, counts.values, color=[_GENDER_PALETTE[g] for g in counts.index])
        ax.set_title(title)
        ax.set_ylabel("comment count")
        for i, v in enumerate(counts.values):
            ax.text(i, v, f"{int(v):,}", ha="center", va="bottom")
    fig.suptitle("Inferred-gender class balance", fontweight="bold")
    fig.tight_layout()
    _save(fig, path)
    return path


def plot_comment_length_by_gender(df: pd.DataFrame, path: Path | None = None) -> Path:
    """Violin plot of cleaned-comment character length by gender.

    Args:
        df: The filtered dataset (must contain ``clean_text`` and ``gender``).
        path: Output path. Defaults to ``eda/comment_length_by_gender.png``.

    Returns:
        The path the figure was saved to.
    """
    path = path or (config.EDA_DIR / "comment_length_by_gender.png")
    data = df.copy()
    data["comment_length"] = data["clean_text"].str.len()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.violinplot(
        data=data, x="gender", y="comment_length", order=_GENDER_ORDER,
        hue="gender", hue_order=_GENDER_ORDER, palette=_GENDER_PALETTE,
        legend=False, cut=0, ax=ax,
    )
    ax.set_title("Comment length distribution by inferred gender")
    ax.set_xlabel("inferred gender")
    ax.set_ylabel("comment length (characters)")
    fig.tight_layout()
    _save(fig, path)
    return path


def plot_engagement_by_gender(df: pd.DataFrame, path: Path | None = None) -> Path:
    """Side-by-side box plots of comment like_count and reply_count by gender.

    Args:
        df: The filtered dataset (with ``comment_like_count`` and ``reply_count``).
        path: Output path. Defaults to ``eda/engagement_by_gender.png``.

    Returns:
        The path the figure was saved to.
    """
    path = path or (config.EDA_DIR / "engagement_by_gender.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col, label in (
        (axes[0], "comment_like_count", "comment likes"),
        (axes[1], "reply_count", "reply count"),
    ):
        sns.boxplot(
            data=df, x="gender", y=col, order=_GENDER_ORDER,
            hue="gender", hue_order=_GENDER_ORDER, palette=_GENDER_PALETTE,
            legend=False, showfliers=False, ax=ax,
        )
        ax.set_title(f"{label} by gender")
        ax.set_xlabel("inferred gender")
        ax.set_ylabel(label)
    fig.suptitle("Engagement by inferred gender (outliers hidden)", fontweight="bold")
    fig.tight_layout()
    _save(fig, path)
    return path


def plot_publish_hour_heatmap(df: pd.DataFrame, path: Path | None = None) -> Path:
    """Heatmap of comment activity by hour of day x gender.

    Args:
        df: The filtered dataset (must contain ``published_at``).
        path: Output path. Defaults to ``eda/publish_hour_heatmap.png``.

    Returns:
        The path the figure was saved to.
    """
    path = path or (config.EDA_DIR / "publish_hour_heatmap.png")
    data = df.copy()
    data["hour"] = pd.to_datetime(data["published_at"], errors="coerce", utc=True).dt.hour
    pivot = (
        data.dropna(subset=["hour"])
        .assign(hour=lambda d: d["hour"].astype(int))
        .groupby(["gender", "hour"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=_GENDER_ORDER)
        .reindex(columns=range(24), fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(13, 3.5))
    sns.heatmap(pivot, cmap="viridis", annot=False, cbar_kws={"label": "comment count"}, ax=ax)
    ax.set_title("Comment activity by hour of day (UTC) x inferred gender")
    ax.set_xlabel("hour of day (UTC)")
    ax.set_ylabel("inferred gender")
    fig.tight_layout()
    _save(fig, path)
    return path


def plot_topic_wordclouds(df: pd.DataFrame, path: Path | None = None) -> Path:
    """Two side-by-side word clouds (male vs female) of cleaned comment text.

    Args:
        df: The filtered dataset (with ``clean_text`` and ``gender``).
        path: Output path. Defaults to ``eda/top_topics_wordcloud.png``.

    Returns:
        The path the figure was saved to.
    """
    path = path or (config.EDA_DIR / "top_topics_wordcloud.png")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    stopwords = set(STOPWORDS)
    for ax, gender in zip(axes, _GENDER_ORDER):
        text = " ".join(df.loc[df["gender"] == gender, "clean_text"].dropna())
        ax.set_title(f"{gender} commenters", fontweight="bold")
        ax.axis("off")
        if text.strip():
            wc = WordCloud(
                width=700, height=500, background_color="white",
                stopwords=stopwords, collocations=False, random_state=config.RANDOM_STATE,
            ).generate(text)
            ax.imshow(wc, interpolation="bilinear")
        else:
            ax.text(0.5, 0.5, "no text", ha="center", va="center")
    fig.suptitle("Most frequent words by inferred gender", fontweight="bold")
    fig.tight_layout()
    _save(fig, path)
    return path


def plot_category_distribution(df: pd.DataFrame, path: Path | None = None) -> Path:
    """Bar chart of comment count per YouTube category, colored by gender.

    Args:
        df: The filtered dataset (must contain ``category_id`` and ``gender``).
        path: Output path. Defaults to ``eda/video_category_dist.png``.

    Returns:
        The path the figure was saved to.
    """
    path = path or (config.EDA_DIR / "video_category_dist.png")
    data = df.copy()
    data["category"] = (
        data["category_id"].astype("Int64").astype(str).map(
            lambda cid: config.CATEGORY_NAMES.get(cid, cid)
        )
    )
    counts = (
        data.groupby(["category", "gender"]).size().unstack(fill_value=0).reindex(columns=_GENDER_ORDER, fill_value=0)
    )
    counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(11, 6))
    counts.plot(kind="barh", ax=ax, color=[_GENDER_PALETTE[g] for g in counts.columns])
    ax.set_title("Comment count per video category, by inferred gender")
    ax.set_xlabel("comment count")
    ax.set_ylabel("video category")
    ax.legend(title="inferred gender")
    fig.tight_layout()
    _save(fig, path)
    return path


def generate_eda_plots(df: pd.DataFrame, df_balanced: pd.DataFrame) -> list[Path]:
    """Generate and save all Phase 2 EDA plots.

    Args:
        df: The filtered (natural-balance) dataset.
        df_balanced: The balanced dataset (for the balance comparison plot).

    Returns:
        A list of the saved figure paths.
    """
    paths = [
        plot_gender_balance(df, df_balanced),
        plot_comment_length_by_gender(df),
        plot_engagement_by_gender(df),
        plot_publish_hour_heatmap(df),
        plot_topic_wordclouds(df),
        plot_category_distribution(df),
    ]
    return paths


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_preprocessing(
    save: bool = True, make_plots: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full Phase 2 pipeline: load -> merge -> filter -> balance -> save.

    Args:
        save: If True, write ``comments_clean.csv`` and ``comments_balanced.csv``.
        make_plots: If True, generate and save all EDA plots.

    Returns:
        A ``(clean_df, balanced_df)`` tuple.
    """
    videos_df, comments_df = load_raw_data()
    merged = merge_datasets(videos_df, comments_df)
    clean_df, report = filter_comments(merged)

    print(report_filtering(merged, report).to_string())

    balanced_df, was_undersampled = balance_classes(clean_df)
    counts = clean_df["gender"].value_counts()
    ratio = (counts.max() / counts.min()) if len(counts) == 2 and counts.min() else float("nan")
    print(
        f"\nGender ratio (majority:minority) = {ratio:.2f} -> "
        f"{'undersampled to 1:1' if was_undersampled else 'within threshold, not undersampled'}"
    )
    print(f"Balanced dataset size: {len(balanced_df)} "
          f"({balanced_df['gender'].value_counts().to_dict()})")

    if save:
        clean_df.to_csv(config.COMMENTS_CLEAN_CSV, index=False, encoding="utf-8")
        balanced_df.to_csv(config.COMMENTS_BALANCED_CSV, index=False, encoding="utf-8")
        print(f"\nSaved {len(clean_df)} rows -> {config.COMMENTS_CLEAN_CSV}")
        print(f"Saved {len(balanced_df)} rows -> {config.COMMENTS_BALANCED_CSV}")

    if make_plots:
        paths = generate_eda_plots(clean_df, balanced_df)
        print("\nSaved EDA plots:")
        for p in paths:
            print(f"  {p}")

    return clean_df, balanced_df


if __name__ == "__main__":
    run_preprocessing()
