"""Phase 4 — ML modeling.

Implements three complementary modeling tasks on the engineered feature matrix
(``features.csv``), plus statistical hypothesis tests and SHAP interpretability:

* **Task A** — gender classification (can comment behavior predict gender?).
* **Task B** — per-gender engagement prediction (what drives comment likes?).
* **Task C** — unsupervised behavioral clustering (do clusters align with gender?).
* **Stats** — Mann-Whitney U tests + chi-square on topic x gender.
* **SHAP** — interpret the best gender classifier.

Each task is an independently callable function. Running this module as a script
(``python -m src.models``) executes the full pipeline and writes all outputs to
``data/results/``.
"""

from __future__ import annotations

import os
import warnings

# Must be set before importing sklearn/joblib. Setting it strictly below the
# logical core count makes loky short-circuit before its physical-core probe,
# which otherwise warns + prints a traceback on Windows without `wmic` on PATH.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 4) - 1)))
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")

import matplotlib

matplotlib.use("Agg")  # headless-safe; notebooks override with %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
import joblib

import config

# --------------------------------------------------------------------------- #
# Feature sets
# --------------------------------------------------------------------------- #
TEXT_FEATURES: list[str] = [f"topic_{i}" for i in range(config.N_TOPICS)]

ENGAGEMENT_FEATURES: list[str] = [
    "like_rate", "comment_rate", "log_views", "comment_length", "word_count",
    "avg_word_length", "exclamation_count", "question_count", "capital_ratio",
    "emoji_count", "is_question", "has_mention", "comment_hour", "is_weekend",
    "is_peak_hour", "days_since_publish",
]

SENTIMENT_FEATURES: list[str] = [
    "vader_compound", "sentiment_strength", "is_positive", "is_negative",
]

ALL_FEATURES: list[str] = list(
    dict.fromkeys(TEXT_FEATURES + ENGAGEMENT_FEATURES + SENTIMENT_FEATURES)
)

FEATURE_SETS: dict[str, list[str]] = {
    "TEXT": TEXT_FEATURES,
    "ENGAGEMENT": ENGAGEMENT_FEATURES,
    "SENTIMENT": SENTIMENT_FEATURES,
    "ALL": ALL_FEATURES,
}

# Six key features used for the cluster radar profile and as headline features.
KEY_FEATURES: list[str] = [
    "vader_compound", "comment_length", "exclamation_count",
    "question_count", "is_question", "like_rate",
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load_features() -> pd.DataFrame:
    """Load the Phase 3 feature matrix.

    Returns:
        The features dataframe.

    Raises:
        FileNotFoundError: If ``features.csv`` is missing.
    """
    if not config.FEATURES_CSV.exists():
        raise FileNotFoundError(
            f"Required Phase 3 file not found: {config.FEATURES_CSV}\n"
            "Run Phase 3 (notebooks/03_feature_engineering.ipynb or "
            "`python -m src.features`) first."
        )
    return pd.read_csv(config.FEATURES_CSV)


def _X(df: pd.DataFrame, feature_set: list[str]) -> pd.DataFrame:
    """Return a numeric, NaN-free feature submatrix.

    Args:
        df: The feature dataframe.
        feature_set: Columns to select.

    Returns:
        A float dataframe with missing values filled with 0.
    """
    return df[feature_set].apply(pd.to_numeric, errors="coerce").fillna(0.0)


def balance_features(df: pd.DataFrame, label_col: str = "gender") -> pd.DataFrame:
    """Undersample the majority gender to a 1:1 balance.

    Mirrors the Phase 2 balancing but operates on the feature matrix so the
    gender classifier trains on balanced data (per the project design).

    Args:
        df: The feature dataframe with a gender label column.
        label_col: The label column name.

    Returns:
        A shuffled, class-balanced copy of ``df``.
    """
    counts = df[label_col].value_counts()
    n = int(counts.min())
    parts = [
        grp.sample(n=n, random_state=config.RANDOM_STATE)
        for _, grp in df.groupby(label_col)
    ]
    balanced = pd.concat(parts)
    return balanced.sample(frac=1.0, random_state=config.RANDOM_STATE).reset_index(drop=True)


def build_classifiers() -> dict[str, Pipeline]:
    """Build the three classifier pipelines used in Task A.

    Logistic Regression and LinearSVC are wrapped with ``StandardScaler``;
    Random Forest is used unscaled. All use ``random_state`` where applicable.

    Returns:
        A dict mapping model name -> sklearn Pipeline.
    """
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)),
        ]),
        "RandomForest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=300, random_state=config.RANDOM_STATE, n_jobs=-1)),
        ]),
        "LinearSVC": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LinearSVC(
                dual=False, max_iter=5000, random_state=config.RANDOM_STATE)),
        ]),
    }


# --------------------------------------------------------------------------- #
# Task A — Gender classifier
# --------------------------------------------------------------------------- #
def _oof_scores(model: Pipeline, X: pd.DataFrame, y: np.ndarray, skf: StratifiedKFold) -> np.ndarray:
    """Get out-of-fold positive-class scores for AUC, handling SVC.

    Args:
        model: The classifier pipeline.
        X: Feature matrix.
        y: Encoded binary labels.
        skf: The cross-validation splitter.

    Returns:
        An array of decision scores / probabilities for the positive class.
    """
    final = model.named_steps["clf"]
    if hasattr(final, "predict_proba"):
        proba = cross_val_predict(model, X, y, cv=skf, method="predict_proba", n_jobs=-1)
        return proba[:, 1]
    scores = cross_val_predict(model, X, y, cv=skf, method="decision_function", n_jobs=-1)
    return scores


def run_gender_classification(
    df: pd.DataFrame, save: bool = True
) -> tuple[pd.DataFrame, dict]:
    """Task A: classify inferred gender from comment behavior.

    Trains Logistic Regression, Random Forest, and LinearSVC across the four
    feature sets on the gender-balanced data, using 5-fold stratified
    cross-validation. Reports Accuracy, macro-F1, AUC-ROC and the confusion
    matrix (from pooled out-of-fold predictions) for each combination, then
    refits and saves the best model (by AUC-ROC).

    Args:
        df: The feature dataframe.
        save: If True, write the results CSV and the best-model pickle.

    Returns:
        A ``(results_df, best_info)`` tuple. ``best_info`` holds the best model
        name, feature set, fitted pipeline, label encoding, and OOF arrays for
        downstream ROC/SHAP plotting.
    """
    balanced = balance_features(df)
    # Encode labels: female=0, male=1 (alphabetical, deterministic).
    classes = sorted(balanced["gender"].unique())
    encode = {c: i for i, c in enumerate(classes)}
    y = balanced["gender"].map(encode).to_numpy()

    skf = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    classifiers = build_classifiers()

    rows: list[dict] = []
    detail: dict[tuple[str, str], dict] = {}
    for fs_name, fs_cols in FEATURE_SETS.items():
        X = _X(balanced, fs_cols)
        for model_name, model in classifiers.items():
            y_pred = cross_val_predict(model, X, y, cv=skf, n_jobs=-1)
            y_score = _oof_scores(model, X, y, skf)
            acc = accuracy_score(y, y_pred)
            f1 = f1_score(y, y_pred, average="macro")
            auc = roc_auc_score(y, y_score)
            cm = confusion_matrix(y, y_pred)
            rows.append({
                "feature_set": fs_name, "model": model_name,
                "accuracy": acc, "f1_macro": f1, "auc_roc": auc,
            })
            detail[(fs_name, model_name)] = {
                "confusion_matrix": cm, "y_true": y, "y_score": y_score,
            }
            print(f"  {fs_name:<11} {model_name:<19} "
                  f"acc={acc:.3f}  f1={f1:.3f}  auc={auc:.3f}")

    results_df = pd.DataFrame(rows).sort_values("auc_roc", ascending=False).reset_index(drop=True)

    best = results_df.iloc[0]
    best_fs, best_model_name = best["feature_set"], best["model"]
    best_model = build_classifiers()[best_model_name]
    X_best = _X(balanced, FEATURE_SETS[best_fs])
    best_model.fit(X_best, y)

    best_info = {
        "model_name": best_model_name,
        "feature_set": best_fs,
        "feature_cols": FEATURE_SETS[best_fs],
        "pipeline": best_model,
        "encode": encode,
        "classes": classes,
        "X": X_best,
        "y": y,
        "detail": detail,
    }

    print(f"\nBest: {best_model_name} on {best_fs} features "
          f"(AUC={best['auc_roc']:.3f}, acc={best['accuracy']:.3f})")

    if save:
        results_df.to_csv(config.CLASSIFIER_RESULTS_CSV, index=False)
        joblib.dump(
            {"pipeline": best_model, "feature_cols": FEATURE_SETS[best_fs],
             "encode": encode, "model_name": best_model_name, "feature_set": best_fs},
            config.BEST_GENDER_CLASSIFIER_PKL,
        )
        print(f"Saved results -> {config.CLASSIFIER_RESULTS_CSV}")
        print(f"Saved best model -> {config.BEST_GENDER_CLASSIFIER_PKL}")

    return results_df, best_info


def plot_classifier_roc(best_info: dict, path=None):
    """Plot ROC curves for the three models on the best feature set.

    Args:
        best_info: The dict returned by :func:`run_gender_classification`.
        path: Output path. Defaults to ``data/results/classifier_roc.png``.

    Returns:
        The saved figure path.
    """
    path = path or (config.RESULTS_DIR / "classifier_roc.png")
    best_fs = best_info["feature_set"]
    detail = best_info["detail"]
    fig, ax = plt.subplots(figsize=(7, 6))
    for model_name in build_classifiers():
        d = detail[(best_fs, model_name)]
        fpr, tpr, _ = roc_curve(d["y_true"], d["y_score"])
        auc = roc_auc_score(d["y_true"], d["y_score"])
        ax.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curves — gender classifier ({best_fs} features)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


# --------------------------------------------------------------------------- #
# Task B — Engagement predictor (per gender)
# --------------------------------------------------------------------------- #
def run_engagement_prediction(
    df: pd.DataFrame, save: bool = True
) -> tuple[pd.DataFrame, dict]:
    """Task B: predict log comment likes separately per gender.

    Trains a ``RandomForestRegressor`` (200 trees, max_depth=12) on each gender
    subset, targeting ``log1p(comment_like_count)``, evaluated on a held-out 20%
    split. Plots male vs female feature importances side by side.

    Args:
        df: The feature dataframe.
        save: If True, save the feature-importance comparison plot.

    Returns:
        A ``(metrics_df, importances)`` tuple. ``importances`` maps gender ->
        importance Series for the radar/plot.
    """
    feature_cols = ALL_FEATURES
    metrics_rows: list[dict] = []
    importances: dict[str, pd.Series] = {}

    for gender in ("female", "male"):
        sub = df[df["gender"] == gender]
        X = _X(sub, feature_cols)
        y = np.log1p(pd.to_numeric(sub["comment_like_count"], errors="coerce").fillna(0))

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
        )
        model = RandomForestRegressor(
            n_estimators=config.RF_REGRESSOR_N_ESTIMATORS,
            max_depth=config.RF_REGRESSOR_MAX_DEPTH,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
        mae = float(mean_absolute_error(y_te, pred))
        r2 = float(r2_score(y_te, pred))
        metrics_rows.append({
            "gender": gender, "n_train": len(X_tr), "n_test": len(X_te),
            "RMSE": rmse, "MAE": mae, "R2": r2,
        })
        importances[gender] = pd.Series(model.feature_importances_, index=feature_cols)
        print(f"  {gender:<7} n={len(sub):<5} RMSE={rmse:.3f} MAE={mae:.3f} R2={r2:.3f}")

    metrics_df = pd.DataFrame(metrics_rows)

    if save:
        plot_feature_importance_by_gender(importances)
    return metrics_df, importances


def plot_feature_importance_by_gender(importances: dict[str, pd.Series], path=None):
    """Plot male vs female RF feature importances side by side.

    Args:
        importances: gender -> importance Series.
        path: Output path. Defaults to ``feature_importance_by_gender.png``.

    Returns:
        The saved figure path.
    """
    path = path or config.FEATURE_IMPORTANCE_PLOT
    # Order by combined importance, show top 15.
    combined = sum(importances.values())
    top = combined.sort_values(ascending=False).head(15).index[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    for ax, gender, color in zip(axes, ("female", "male"), ("#e377c2", "#1f77b4")):
        ax.barh(top, importances[gender].reindex(top).values, color=color)
        ax.set_title(f"{gender} model")
        ax.set_xlabel("feature importance")
    fig.suptitle("Engagement-driver feature importance by inferred gender", fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


# --------------------------------------------------------------------------- #
# Task C — Behavioral clustering
# --------------------------------------------------------------------------- #
def _elbow_k(ks: list[int], inertias: list[float]) -> int:
    """Pick the elbow k via the maximum distance-to-chord heuristic.

    Args:
        ks: The k values tried.
        inertias: Corresponding inertia values.

    Returns:
        The chosen k.
    """
    x = np.array(ks, dtype=float)
    y = np.array(inertias, dtype=float)
    # Line from first to last point.
    x1, y1, x2, y2 = x[0], y[0], x[-1], y[-1]
    denom = np.hypot(x2 - x1, y2 - y1)
    if denom == 0:
        return int(ks[0])
    dist = np.abs((y2 - y1) * x - (x2 - x1) * y + x2 * y1 - y2 * x1) / denom
    return int(x[int(np.argmax(dist))])


def run_clustering(df: pd.DataFrame, save: bool = True) -> tuple[pd.DataFrame, dict]:
    """Task C: unsupervised behavioral clustering on ALL_FEATURES.

    Scales features, runs KMeans for k in ``config.KMEANS_K_RANGE``, picks the
    elbow k, fits the final model, analyzes gender composition per cluster, and
    plots the elbow curve and a radar of six key features per cluster.

    Args:
        df: The feature dataframe.
        save: If True, save the elbow and radar plots.

    Returns:
        A ``(df_with_cluster, info)`` tuple. ``info`` includes ``best_k``,
        ``inertias``, ``composition`` (gender % per cluster), and ``profiles``.
    """
    X = _X(df, ALL_FEATURES)
    Xs = StandardScaler().fit_transform(X)

    ks = list(config.KMEANS_K_RANGE)
    inertias: list[float] = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=config.RANDOM_STATE, n_init=10)
        km.fit(Xs)
        inertias.append(float(km.inertia_))

    best_k = _elbow_k(ks, inertias)
    final = KMeans(n_clusters=best_k, random_state=config.RANDOM_STATE, n_init=10)
    labels = final.fit_predict(Xs)

    out = df.copy()
    out["cluster"] = labels

    # Gender composition per cluster (% male/female).
    composition = (
        pd.crosstab(out["cluster"], out["gender"], normalize="index") * 100
    ).round(1)
    # Mean of the six key features per cluster (for radar).
    profiles = out.groupby("cluster")[KEY_FEATURES].mean()

    print(f"  Inertias: {dict(zip(ks, [round(i, 1) for i in inertias]))}")
    print(f"  Chosen k (elbow): {best_k}")
    print(f"  Cluster gender composition (%):\n{composition.to_string()}")

    info = {
        "best_k": best_k, "ks": ks, "inertias": inertias,
        "composition": composition, "profiles": profiles,
    }

    if save:
        plot_elbow(ks, inertias, best_k)
        plot_cluster_radar(profiles)
    return out, info


def plot_elbow(ks: list[int], inertias: list[float], best_k: int, path=None):
    """Plot the KMeans elbow curve (inertia vs k).

    Args:
        ks: k values.
        inertias: inertia per k.
        best_k: chosen elbow k (highlighted).
        path: Output path. Defaults to ``cluster_elbow.png``.

    Returns:
        The saved figure path.
    """
    path = path or config.ELBOW_PLOT
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ks, inertias, "o-")
    ax.axvline(best_k, color="red", linestyle="--", label=f"elbow k={best_k}")
    ax.set_xlabel("number of clusters (k)")
    ax.set_ylabel("inertia (within-cluster SSE)")
    ax.set_title("KMeans elbow curve")
    ax.set_xticks(ks)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def plot_cluster_radar(profiles: pd.DataFrame, path=None):
    """Plot a radar chart of mean key-feature values per cluster.

    Features are min-max normalized across clusters so they share a 0-1 radial
    scale.

    Args:
        profiles: cluster x KEY_FEATURES mean dataframe.
        path: Output path. Defaults to ``cluster_radar.png``.

    Returns:
        The saved figure path.
    """
    path = path or config.CLUSTER_RADAR_PLOT
    norm = profiles.copy()
    rng = norm.max() - norm.min()
    norm = (norm - norm.min()) / rng.replace(0, 1)

    labels = list(profiles.columns)
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    for cluster_id, row in norm.iterrows():
        values = row.tolist() + row.tolist()[:1]
        ax.plot(angles, values, label=f"cluster {cluster_id}")
        ax.fill(angles, values, alpha=0.1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_title("Cluster profiles (min-max normalized key features)", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


# --------------------------------------------------------------------------- #
# Statistical hypothesis tests
# --------------------------------------------------------------------------- #
def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Cohen's d effect size between two samples.

    Args:
        a: First sample.
        b: Second sample.

    Returns:
        Cohen's d (pooled-SD standardized mean difference); 0.0 if undefined.
    """
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    va, vb = a.var(ddof=1), b.var(ddof=1)
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    if pooled == 0:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)


def run_statistical_tests(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """Run Mann-Whitney U tests (per feature) and a chi-square on topic x gender.

    For each of vader_compound, comment_length, exclamation_count,
    question_count, is_question, and like_rate, compares male vs female with the
    non-parametric Mann-Whitney U test and reports U, p-value, Cohen's d, group
    means, and significance at alpha=0.05. Also runs a chi-square test of
    ``dominant_topic`` x gender.

    Args:
        df: The feature dataframe.
        save: If True, write the results CSV.

    Returns:
        The results dataframe.
    """
    features = ["vader_compound", "comment_length", "exclamation_count",
                "question_count", "is_question", "like_rate"]
    male = df[df["gender"] == "male"]
    female = df[df["gender"] == "female"]

    rows: list[dict] = []
    for feat in features:
        m = pd.to_numeric(male[feat], errors="coerce").dropna().to_numpy()
        f = pd.to_numeric(female[feat], errors="coerce").dropna().to_numpy()
        u, p = stats.mannwhitneyu(m, f, alternative="two-sided")
        rows.append({
            "test": "mannwhitneyu",
            "feature": feat,
            "male_mean": float(np.mean(m)),
            "female_mean": float(np.mean(f)),
            "U_statistic": float(u),
            "p_value": float(p),
            "cohens_d": _cohens_d(m, f),
            "significant_0.05": bool(p < 0.05),
        })

    # Chi-square: dominant_topic x gender.
    contingency = pd.crosstab(df["dominant_topic"], df["gender"])
    chi2, p_chi, dof, _ = stats.chi2_contingency(contingency)
    rows.append({
        "test": "chi2_contingency",
        "feature": "dominant_topic_x_gender",
        "male_mean": np.nan, "female_mean": np.nan,
        "U_statistic": float(chi2),
        "p_value": float(p_chi),
        "cohens_d": np.nan,
        "significant_0.05": bool(p_chi < 0.05),
    })

    results = pd.DataFrame(rows)
    print(results.to_string(index=False))

    if save:
        results.to_csv(config.STATISTICAL_TESTS_CSV, index=False)
        print(f"\nSaved -> {config.STATISTICAL_TESTS_CSV}")
    return results


# --------------------------------------------------------------------------- #
# SHAP interpretability
# --------------------------------------------------------------------------- #
def run_shap(best_info: dict, save: bool = True, max_samples: int = 300) -> None:
    """Compute and plot SHAP values for the best gender classifier.

    Uses ``TreeExplainer`` for tree models and ``LinearExplainer`` for linear
    models (operating on the scaled feature space when the pipeline scales).
    Saves a beeswarm summary plot and a mean-|SHAP| bar chart.

    Args:
        best_info: The dict returned by :func:`run_gender_classification`.
        save: If True, save the two SHAP plots.
        max_samples: Cap on rows explained (for speed).
    """
    pipeline = best_info["pipeline"]
    feature_cols = best_info["feature_cols"]
    X = best_info["X"]

    if len(X) > max_samples:
        X = X.sample(n=max_samples, random_state=config.RANDOM_STATE)

    final = pipeline.named_steps["clf"]
    # Apply the pipeline's scaler (if any) so SHAP sees the model's input space.
    if "scaler" in pipeline.named_steps:
        X_model = pd.DataFrame(
            pipeline.named_steps["scaler"].transform(X), columns=feature_cols, index=X.index
        )
    else:
        X_model = X

    if isinstance(final, (RandomForestClassifier,)):
        explainer = shap.TreeExplainer(final)
        shap_values = explainer.shap_values(X_model)
        # Binary RF returns a list [class0, class1]; take positive class.
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        elif shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]
    else:
        explainer = shap.LinearExplainer(final, X_model)
        shap_values = explainer.shap_values(X_model)

    if save:
        plt.figure()
        shap.summary_plot(shap_values, X_model, feature_names=feature_cols, show=False)
        plt.tight_layout()
        plt.savefig(config.SHAP_SUMMARY_PLOT, dpi=150, bbox_inches="tight")
        plt.close()

        plt.figure()
        shap.summary_plot(shap_values, X_model, feature_names=feature_cols,
                          plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(config.SHAP_BAR_PLOT, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved SHAP plots -> {config.SHAP_SUMMARY_PLOT}, {config.SHAP_BAR_PLOT}")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_all() -> None:
    """Run every Phase 4 task end to end and write all outputs."""
    df = load_features()
    print("Loaded features:", df.shape)

    print("\n=== Task A — Gender classification ===")
    results_df, best_info = run_gender_classification(df)
    plot_classifier_roc(best_info)

    print("\n=== Task B — Engagement prediction (per gender) ===")
    run_engagement_prediction(df)

    print("\n=== Task C — Behavioral clustering ===")
    run_clustering(df)

    print("\n=== Statistical hypothesis tests ===")
    run_statistical_tests(df)

    print("\n=== SHAP interpretability ===")
    run_shap(best_info)

    print("\n=== Phase 4 complete ===")


if __name__ == "__main__":
    run_all()
