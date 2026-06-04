"""Phase 5 — Result visualizations for the business/results notebook.

Produces the five synthesized result figures that summarize the gender
differences found in earlier phases:

1. ``sentiment_comparison.png``      — male vs female sentiment/style radar.
2. ``topic_distribution_by_gender.png`` — dominant-topic share by gender.
3. ``engagement_heatmap.png``        — mean like_rate by gender x category.
4. ``classifier_roc.png``            — ROC curves for the three classifiers.
5. ``cluster_gender_breakdown.png``  — gender split within each behavioral cluster.

Each function is independently callable and saves its figure before returning
its path (headless-safe). Running this module as a script regenerates all five.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless-safe; notebooks override with %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src import models as m

_GENDER_ORDER = ["female", "male"]
_GENDER_PALETTE = {"female": "#e377c2", "male": "#1f77b4"}

# Features shown on the sentiment/style radar (label -> column).
_RADAR_FEATURES: dict[str, str] = {
    "vader_compound": "vader_compound",
    "sentiment_strength": "sentiment_strength",
    "exclamation_count": "exclamation_count",
    "question_count": "question_count",
    "comment_length": "comment_length",
    "is_question": "is_question",
}


def _save(fig: plt.Figure, path) -> "object":
    """Save a figure at 150 dpi, creating parent dirs.

    Args:
        fig: The figure to save.
        path: Destination path.

    Returns:
        The path it was saved to.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


# --------------------------------------------------------------------------- #
# 1. Sentiment/style radar
# --------------------------------------------------------------------------- #
def plot_sentiment_comparison(df: pd.DataFrame, path=None):
    """Radar chart comparing male vs female mean sentiment/style features.

    Each feature is min-max normalized across all comments so the six axes share
    a 0-1 radial scale; the per-gender mean of the normalized values is plotted.

    Args:
        df: The feature dataframe.
        path: Output path. Defaults to ``sentiment_comparison.png``.

    Returns:
        The saved figure path.
    """
    path = path or config.SENTIMENT_COMPARISON_PLOT
    cols = list(_RADAR_FEATURES.values())
    data = df[cols + ["gender"]].copy()
    for c in cols:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    # Min-max normalize each feature across the full dataset.
    norm = data[cols]
    rng = (norm.max() - norm.min()).replace(0, 1)
    data[cols] = (norm - norm.min()) / rng

    means = data.groupby("gender")[cols].mean().reindex(_GENDER_ORDER)

    labels = list(_RADAR_FEATURES.keys())
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    for gender in _GENDER_ORDER:
        vals = means.loc[gender].tolist()
        vals += vals[:1]
        ax.plot(angles, vals, label=gender, color=_GENDER_PALETTE[gender])
        ax.fill(angles, vals, alpha=0.15, color=_GENDER_PALETTE[gender])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(0.01, float(means.values.max()) * 1.15))
    ax.set_title("Sentiment & style by inferred gender\n(min-max normalized means)", pad=24)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), title="inferred gender")
    fig.tight_layout()
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# 2. Topic distribution by gender
# --------------------------------------------------------------------------- #
def plot_topic_distribution_by_gender(df: pd.DataFrame, path=None):
    """Grouped bar chart of dominant-topic share by gender.

    For each of the LDA topics, shows the percentage of male vs female comments
    whose ``dominant_topic`` is that topic (normalized within each gender).

    Args:
        df: The feature dataframe (must contain ``dominant_topic``).
        path: Output path. Defaults to ``topic_distribution_by_gender.png``.

    Returns:
        The saved figure path.
    """
    path = path or config.TOPIC_DISTRIBUTION_PLOT
    share = (
        pd.crosstab(df["dominant_topic"], df["gender"], normalize="columns") * 100
    ).reindex(columns=_GENDER_ORDER, fill_value=0)
    share = share.reindex(range(config.N_TOPICS), fill_value=0)

    x = np.arange(len(share))
    width = 0.4
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width / 2, share["female"], width, label="female", color=_GENDER_PALETTE["female"])
    ax.bar(x + width / 2, share["male"], width, label="male", color=_GENDER_PALETTE["male"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"topic_{i}" for i in share.index], rotation=45, ha="right")
    ax.set_ylabel("% of gender's comments (dominant topic)")
    ax.set_title("Dominant-topic distribution by inferred gender")
    ax.legend(title="inferred gender")
    fig.tight_layout()
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# 3. Engagement heatmap (gender x category)
# --------------------------------------------------------------------------- #
def plot_engagement_heatmap(df: pd.DataFrame, path=None):
    """Heatmap of mean like_rate by gender (rows) x video category (columns).

    Args:
        df: The feature dataframe (needs ``category_id``, ``like_rate``, ``gender``).
        path: Output path. Defaults to ``engagement_heatmap.png``.

    Returns:
        The saved figure path.
    """
    import seaborn as sns

    path = path or config.ENGAGEMENT_HEATMAP_PLOT
    data = df.copy()
    data["category"] = (
        data["category_id"].astype("Int64").astype(str).map(
            lambda cid: config.CATEGORY_NAMES.get(cid, cid)
        )
    )
    pivot = data.pivot_table(
        index="gender", columns="category", values="like_rate", aggfunc="mean"
    ).reindex(_GENDER_ORDER)
    # Order categories by overall mean like_rate (descending).
    pivot = pivot[pivot.mean(axis=0).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(max(8, 1.1 * pivot.shape[1]), 3.5))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="magma", cbar_kws={"label": "mean like_rate"}, ax=ax)
    ax.set_title("Mean like_rate by inferred gender x video category")
    ax.set_xlabel("video category")
    ax.set_ylabel("inferred gender")
    fig.tight_layout()
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# 4. Classifier ROC curves
# --------------------------------------------------------------------------- #
def plot_classifier_roc(df: pd.DataFrame, best_info: dict | None = None, path=None):
    """ROC curves for the three classifiers on the best feature set.

    Reuses the Phase 4 classification routine. If ``best_info`` is provided
    (from a prior ``models.run_gender_classification`` call), it is used
    directly to avoid recomputation.

    Args:
        df: The feature dataframe.
        best_info: Optional precomputed result from Phase 4.
        path: Output path. Defaults to ``classifier_roc.png``.

    Returns:
        The saved figure path.
    """
    path = path or config.CLASSIFIER_ROC_PLOT
    if best_info is None:
        _, best_info = m.run_gender_classification(df, save=False)
    return m.plot_classifier_roc(best_info, path=path)


# --------------------------------------------------------------------------- #
# 5. Cluster gender breakdown
# --------------------------------------------------------------------------- #
def plot_cluster_gender_breakdown(df: pd.DataFrame, clustered_df: pd.DataFrame | None = None, path=None):
    """Stacked bar chart of the male/female split within each behavioral cluster.

    Args:
        df: The feature dataframe.
        clustered_df: Optional dataframe already containing a ``cluster`` column
            (from ``models.run_clustering``). If None, clustering is run.
        path: Output path. Defaults to ``cluster_gender_breakdown.png``.

    Returns:
        The saved figure path.
    """
    path = path or config.CLUSTER_GENDER_BREAKDOWN_PLOT
    if clustered_df is None:
        clustered_df, _ = m.run_clustering(df, save=False)

    counts = (
        pd.crosstab(clustered_df["cluster"], clustered_df["gender"])
        .reindex(columns=_GENDER_ORDER, fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    bottom = np.zeros(len(counts))
    for gender in _GENDER_ORDER:
        ax.bar(counts.index.astype(str), counts[gender], bottom=bottom,
               label=gender, color=_GENDER_PALETTE[gender])
        bottom += counts[gender].to_numpy()
    ax.set_xlabel("behavioral cluster")
    ax.set_ylabel("comment count")
    ax.set_title("Inferred-gender split within each behavioral cluster")
    ax.legend(title="inferred gender")
    fig.tight_layout()
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def generate_all(df: pd.DataFrame | None = None) -> list:
    """Generate and save all five Phase 5 result figures.

    Runs the Phase 4 classification and clustering once and reuses the results
    for the ROC and cluster-breakdown plots.

    Args:
        df: The feature dataframe. Loaded from disk if None.

    Returns:
        A list of the saved figure paths.
    """
    df = m.load_features() if df is None else df
    _, best_info = m.run_gender_classification(df, save=False)
    clustered_df, _ = m.run_clustering(df, save=False)

    paths = [
        plot_sentiment_comparison(df),
        plot_topic_distribution_by_gender(df),
        plot_engagement_heatmap(df),
        plot_classifier_roc(df, best_info=best_info),
        plot_cluster_gender_breakdown(df, clustered_df=clustered_df),
    ]
    print("Saved result figures:")
    for p in paths:
        print(f"  {p}")
    return paths


if __name__ == "__main__":
    generate_all()
