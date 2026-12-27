"""Evaluation harness for the CIPS win-probability model.

Rebuilds the modelling dataset from the raw CSVs, scores the shipped pipeline and
a set of candidate classifiers on a held-out test set, and writes a full metrics
report (JSON + Markdown + charts) to ``backend/reports/``.

The target (``winner``) is binary -- did the chasing team go on to win -- so the
model is a *classifier*. Six metrics are reported: accuracy, precision, recall,
F1, ROC-AUC and log loss. Because the product surfaces a win *probability* rather
than a yes/no call, log loss (and the reliability curve that goes with it) matters
at least as much as accuracy.

Two split strategies are supported:

``group`` (default)
    Split by ``match_id`` with :class:`StratifiedGroupKFold`-style grouping, so no
    match contributes rows to both train and test. This is the honest number.

``random``
    Row-level random split, which is what the original training code did. Balls
    from the same match land on both sides of the split and leak the outcome, so
    these scores are optimistic. Reported for comparison.

Run from the ``backend`` directory::

    python -m app.services.evaluate
    python -m app.services.evaluate --split random
    python -m app.services.evaluate --cv 5
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import random
import sys
import time
import warnings
from typing import Any

import numpy as np  # type: ignore
import pandas as pd  # type: ignore

# Relative imports work however this module is imported (`backend.app.services.
# evaluate`, `app.services.evaluate`, ...). The fallback covers direct execution as
# a script, where there is no parent package to resolve them against.
try:
    from . import preprocessing as pp
    from .data_collection import load_data
except ImportError:  # pragma: no cover - `python app/services/evaluate.py`
    sys.path.insert(
        0,
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    )
    from app.services import preprocessing as pp  # type: ignore[no-redef]
    from app.services.data_collection import load_data  # type: ignore[no-redef]

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_PATH = os.path.join(BASE_DIR, "app", "ml_model", "pipe.pkl")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

SHIPPED_MODEL_NOTE = "Trained on the full dataset; test rows were seen in training."

CATEGORICAL = ["batting_team", "bowling_team", "city"]
FEATURES = [
    "batting_team",
    "bowling_team",
    "city",
    "runs_left",
    "balls_left",
    "wickets",
    "total_runs_x",
    "crr",
    "rrr",
]

TEAMS = [
    "Sunrisers Hyderabad",
    "Mumbai Indians",
    "Royal Challengers Bangalore",
    "Kolkata Knight Riders",
    "Kings XI Punjab",
    "Chennai Super Kings",
    "Rajasthan Royals",
    "Delhi Capitals",
]

CITIES = {
    "Royal Challengers Bangalore": "Bengaluru",
    "Chennai Super Kings": "Chennai",
    "Kings XI Punjab": "Mumbai",
    "Kolkata Knight Riders": "Kolkata",
    "Delhi Capitals": "Delhi",
    "Rajasthan Royals": "Jaipur",
    "Mumbai Indians": "Mumbai",
    "Sunrisers Hyderabad": "Hyderabad",
}


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def build_dataset(
    deliveries_path: str | None = None,
    matches_path: str | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Rebuild the modelling table from the raw CSVs.

    Reuses the project's own preprocessing functions so the evaluation sees
    exactly the features the training code produces. ``match_id`` is kept so the
    rows can be split by match.
    """
    deliveries_path = deliveries_path or os.path.join(DATA_DIR, "deliveries.csv")
    matches_path = matches_path or os.path.join(DATA_DIR, "matches.csv")

    random.seed(seed)  # pp.handle_missing_city picks a home city at random
    np.random.seed(seed)

    logger.info("Building dataset from raw CSVs")
    delivery_data, match_data = load_data(deliveries_path, matches_path)

    total_score = pp.calculate_inning_runs(delivery_data.copy())
    match_runs = pp.merge_total_runs_with_match(match_data.copy(), total_score)
    df = pp.filter_teams(match_runs, TEAMS)
    df = pp.standardize_team_names(df)
    df = pp.filter_dl_applied(df)
    df = pp.select_relevant_match_columns(df)
    df = pp.merge_match_delivery(df, delivery_data.copy())
    df = pp.filter_second_innings(df)
    df = pp.calculate_cumulative_runs(df)
    df = pp.calculate_runs_left(df)
    df = pp.calculate_balls_left(df)
    df = pp.handle_player_dismissals(df)
    df = pp.calculate_wickets_left(df)
    df = pp.calculate_current_run_rate(df)
    df = pp.calculate_required_run_rate(df)
    df = pp.reset_dataframe_index(df)
    df = pp.create_winner_column(df)
    df = pp.select_final_columns(df)
    df = pp.shuffle_dataframe(df)
    df = pp.standardize_final_team_names(df)
    df = pp.handle_missing_city(df, CITIES)
    df = pp.drop_na_values(df)
    df = pp.remove_zero_balls_left(df)

    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    logger.info("Dataset ready: %d rows, %d matches", len(df), df["match_id"].nunique())
    return df


def split_dataset(
    df: pd.DataFrame, strategy: str = "group", test_size: float = 0.2, seed: int = 42
):
    """Split into train/test. ``group`` keeps whole matches on one side."""
    from sklearn.model_selection import (  # type: ignore
        GroupShuffleSplit,
        train_test_split,
    )

    X = df[FEATURES]
    y = df["winner"].astype(int)
    groups = df["match_id"]

    if strategy == "group":
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(X, y, groups))
        return (
            X.iloc[train_idx],
            X.iloc[test_idx],
            y.iloc[train_idx],
            y.iloc[test_idx],
            groups.iloc[train_idx],
            df.iloc[test_idx],
        )
    if strategy == "random":
        idx = np.arange(len(df))
        train_idx, test_idx = train_test_split(
            idx, test_size=test_size, random_state=seed, stratify=y
        )
        return (
            X.iloc[train_idx],
            X.iloc[test_idx],
            y.iloc[train_idx],
            y.iloc[test_idx],
            groups.iloc[train_idx],
            df.iloc[test_idx],
        )
    raise ValueError(f"unknown split strategy: {strategy!r}")


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def make_pipeline(model):
    """Wrap an estimator in the project's one-hot + estimator pipeline."""
    from sklearn.compose import ColumnTransformer  # type: ignore
    from sklearn.pipeline import Pipeline  # type: ignore
    from sklearn.preprocessing import OneHotEncoder  # type: ignore

    encoder = ColumnTransformer(
        transformers=[
            (
                "col_tnf",
                OneHotEncoder(
                    sparse_output=False, drop="first", handle_unknown="ignore"
                ),
                CATEGORICAL,
            )
        ],
        remainder="passthrough",
    )
    return Pipeline([("step1", encoder), ("step2", model)])


def candidate_models(seed: int = 42) -> dict[str, Any]:
    """The classifiers compared in the leaderboard."""
    from sklearn.ensemble import (  # type: ignore
        GradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.linear_model import LogisticRegression  # type: ignore
    from sklearn.tree import DecisionTreeClassifier  # type: ignore

    models: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(solver="liblinear", max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=seed,
            max_samples=0.5,
            max_features=0.75,
            max_depth=15,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.1, max_depth=5, random_state=seed
        ),
    }
    try:
        from xgboost import XGBClassifier  # type: ignore

        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            learning_rate=0.1,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        )
    except ImportError:  # pragma: no cover
        logger.warning("xgboost not installed - skipping XGBoost candidate")
    return models


def load_shipped_model(path: str = MODEL_PATH):
    """Load ``pipe.pkl``. Returns ``None`` if it cannot be unpickled."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with open(path, "rb") as fh:
                return pickle.load(fh)
    except Exception as exc:  # pragma: no cover - env dependent
        logger.warning("Could not load shipped model at %s: %s", path, exc)
        return None


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def classification_metrics(y_true, y_pred, y_proba=None) -> dict[str, Any]:
    """The six reported metrics for a binary target, plus the confusion matrix.

    Accuracy / precision / recall / F1 score the hard 0-1 decision; ROC-AUC scores
    the ranking independently of the 0.5 threshold; log loss scores the predicted
    *probability* itself, which is what the product actually shows the user.
    """
    from sklearn.metrics import (  # type: ignore
        accuracy_score,
        confusion_matrix,
        f1_score,
        log_loss,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None:
        y_proba = np.clip(np.asarray(y_proba, dtype=float), 1e-15, 1 - 1e-15)
        out["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        out["log_loss"] = float(log_loss(y_true, y_proba))
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    out["support"] = int(y_true.size)
    out["positive_rate"] = float(y_true.mean())
    return out


def _proba(estimator, X) -> np.ndarray | None:
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X))[:, 1]
    if hasattr(estimator, "decision_function"):  # pragma: no cover
        from scipy.special import expit  # type: ignore

        return expit(estimator.decision_function(X))
    return None


def score_estimator(estimator, X_test, y_test) -> dict[str, Any]:
    proba = _proba(estimator, X_test)
    pred = estimator.predict(X_test)
    return classification_metrics(y_test, pred, proba)


def baseline_metrics(X_test, y_test) -> dict[str, dict[str, Any]]:
    """Two reference points every real model must beat."""
    y = np.asarray(y_test).astype(int)
    prior = float(y.mean())

    majority = np.full(y.shape, int(prior >= 0.5))
    results = {
        "Baseline - majority class": classification_metrics(
            y, majority, np.full(y.shape, prior)
        )
    }

    # Cricket rule of thumb: the chase is on track while required rate <= current rate.
    on_track = (X_test["rrr"].to_numpy() <= X_test["crr"].to_numpy()).astype(int)
    results["Baseline - run-rate rule"] = classification_metrics(y, on_track)
    return results


def metrics_by_phase(y_true, y_proba, balls_left) -> list[dict[str, Any]]:
    """Accuracy and log loss bucketed by how much of the chase is left."""
    from sklearn.metrics import accuracy_score, log_loss  # type: ignore

    y_true = np.asarray(y_true).astype(int)
    y_proba = np.clip(np.asarray(y_proba, dtype=float), 1e-15, 1 - 1e-15)
    overs_left = np.asarray(balls_left, dtype=float) / 6.0

    bands = [
        ("16-20 overs left", 15, 20),
        ("11-15 overs left", 10, 15),
        ("6-10 overs left", 5, 10),
        ("1-5 overs left", 0, 5),
    ]
    rows = []
    for label, lo, hi in bands:
        mask = (overs_left > lo) & (overs_left <= hi)
        if mask.sum() < 20:
            continue
        rows.append(
            {
                "phase": label,
                "support": int(mask.sum()),
                "accuracy": float(accuracy_score(y_true[mask], y_proba[mask] >= 0.5)),
                "log_loss": float(log_loss(y_true[mask], y_proba[mask], labels=[0, 1])),
            }
        )
    return rows


def serving_metrics(estimator, X_sample, n_runs: int = 200, seed: int = 42):
    """Single-row inference latency and pickled model size.

    The API scores one delivery per request, so the realistic benchmark is a
    one-row ``predict_proba`` call, not a batch.
    """
    rng = np.random.default_rng(seed)
    n_runs = min(n_runs, len(X_sample))
    rows = [
        X_sample.iloc[[i]] for i in rng.choice(len(X_sample), n_runs, replace=False)
    ]

    for row in rows[:10]:  # warm up caches / lazy imports
        estimator.predict_proba(row)

    timings = []
    for row in rows:
        started = time.perf_counter()
        estimator.predict_proba(row)
        timings.append((time.perf_counter() - started) * 1000.0)

    timings_arr = np.array(timings)
    return {
        "latency_p50_ms": float(np.percentile(timings_arr, 50)),
        "latency_p95_ms": float(np.percentile(timings_arr, 95)),
        "latency_mean_ms": float(timings_arr.mean()),
        "model_size_mb": float(len(pickle.dumps(estimator)) / (1024 * 1024)),
        "n_runs": int(n_runs),
    }


def cross_validate(model_name, model, X, y, groups, n_splits=5, seed=42):
    """Match-grouped stratified CV; returns mean/std for the headline metrics."""
    from sklearn.model_selection import StratifiedGroupKFold  # type: ignore

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for fold, (tr, te) in enumerate(cv.split(X, y, groups), start=1):
        pipe = make_pipeline(model)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        scores = score_estimator(pipe, X.iloc[te], y.iloc[te])
        folds.append(scores)
        logger.info(
            "  %s fold %d/%d: accuracy=%.4f roc_auc=%.4f",
            model_name,
            fold,
            n_splits,
            scores["accuracy"],
            scores.get("roc_auc", float("nan")),
        )

    summary = {}
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"):
        vals = [f[key] for f in folds if key in f]
        if vals:
            summary[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return {"n_splits": n_splits, "folds": folds, "summary": summary}


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
BLUE_RAMP = [
    "#cde2fb",
    "#9ec5f4",
    "#6da7ec",
    "#3987e5",
    "#256abf",
    "#184f95",
    "#0d366b",
]


def _style_axes(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=1, alpha=1)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(
            title, color=INK, fontsize=12, fontweight="600", pad=12, loc="left"
        )
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2, fontsize=10, labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2, fontsize=10, labelpad=8)


def _save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    import matplotlib.pyplot as plt  # type: ignore

    plt.close(fig)
    logger.info("Wrote %s", path)


def plot_roc(curves: dict[str, tuple], out_path: str):
    """ROC curve, one line per model."""
    import matplotlib.pyplot as plt  # type: ignore

    fig, ax = plt.subplots(figsize=(6.4, 5.0), facecolor=SURFACE)
    _style_axes(
        ax,
        "ROC - chasing team win prediction",
        "False positive rate",
        "True positive rate",
    )
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1.5, linestyle=(0, (4, 4)), zorder=1)
    for i, (name, (fpr, tpr, auc)) in enumerate(curves.items()):
        ax.plot(
            fpr,
            tpr,
            color=SERIES[i % len(SERIES)],
            linewidth=2,
            label=f"{name}  (AUC {auc:.3f})",
            zorder=2 + i,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.005)
    legend = ax.legend(
        loc="lower right", frameon=False, fontsize=9, labelcolor=INK_2, handlelength=1.6
    )
    legend.set_zorder(20)
    _save(fig, out_path)


def plot_calibration(curves: dict[str, tuple], out_path: str, n_bins: int = 10):
    """Reliability diagram - does a stated 70% actually win 70% of the time?"""
    import matplotlib.pyplot as plt  # type: ignore
    from sklearn.calibration import calibration_curve  # type: ignore

    fig, ax = plt.subplots(figsize=(6.4, 5.0), facecolor=SURFACE)
    _style_axes(
        ax,
        "Calibration - stated vs observed win rate",
        "Predicted win probability",
        "Observed win rate",
    )
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1.5, linestyle=(0, (4, 4)), zorder=1)
    for i, (name, (y_true, y_proba)) in enumerate(curves.items()):
        obs, pred = calibration_curve(
            y_true, y_proba, n_bins=n_bins, strategy="quantile"
        )
        ax.plot(
            pred,
            obs,
            color=SERIES[i % len(SERIES)],
            linewidth=2,
            marker="o",
            markersize=8,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            label=name,
            zorder=2 + i,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    if len(curves) > 1:
        ax.legend(
            loc="upper left",
            frameon=False,
            fontsize=9,
            labelcolor=INK_2,
            handlelength=1.6,
        )
    _save(fig, out_path)


def plot_confusion(cm, out_path: str, title: str):
    """Row-normalised confusion matrix on a single-hue sequential ramp."""
    import matplotlib.pyplot as plt  # type: ignore
    from matplotlib.colors import LinearSegmentedColormap  # type: ignore

    cm = np.asarray(cm, dtype=float)
    norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    cmap = LinearSegmentedColormap.from_list("cips_blue", BLUE_RAMP)

    fig, ax = plt.subplots(figsize=(5.6, 4.8), facecolor=SURFACE)
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    labels = ["Bowling team wins", "Batting team wins"]
    ax.set_xticks([0, 1], labels, color=MUTED, fontsize=9)
    ax.set_yticks([0, 1], labels, color=MUTED, fontsize=9, rotation=90, va="center")
    ax.set_title(title, color=INK, fontsize=12, fontweight="600", pad=12, loc="left")
    ax.set_xlabel("Predicted", color=INK_2, fontsize=10, labelpad=8)
    ax.set_ylabel("Actual", color=INK_2, fontsize=10, labelpad=8)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{norm[i, j]:.1%}\n{int(cm[i, j]):,}",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="600",
                color="#ffffff" if norm[i, j] > 0.45 else INK,
            )
    _save(fig, out_path)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
LEADERBOARD_COLS = [
    ("accuracy", "Accuracy"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1", "F1"),
    ("roc_auc", "ROC-AUC"),
    ("log_loss", "Log loss"),
]


def _fmt(value) -> str:
    return "-" if value is None else f"{value:.4f}"


def _md_dataset(report: dict[str, Any]) -> list[str]:
    meta = report["dataset"]
    return [
        "# Model evaluation - CIPS win probability",
        "",
        f"_Generated {report['generated_at']} - "
        f"split: **{report['split']['strategy']}**, "
        f"test size {report['split']['test_size']:.0%}, seed {report['split']['seed']}._",
        "",
        "## Dataset",
        "",
        f"- Rows (ball-by-ball, 2nd innings): **{meta['rows']:,}**",
        f"- Matches: **{meta['matches']:,}**",
        f"- Train / test rows: **{meta['train_rows']:,}** / **{meta['test_rows']:,}**",
        f"- Train / test matches: **{meta['train_matches']:,}** / "
        f"**{meta['test_matches']:,}**",
        f"- Chasing team won: **{meta['positive_rate']:.1%}** of rows",
        "",
    ]


def _md_leaderboard(report: dict[str, Any]) -> list[str]:
    lines = [
        "## Leaderboard",
        "",
        "| Model | " + " | ".join(label for _, label in LEADERBOARD_COLS) + " |",
        "|---" * (len(LEADERBOARD_COLS) + 1) + "|",
    ]
    for name, m in report["models"].items():
        cells = [_fmt(m.get(key)) for key, _ in LEADERBOARD_COLS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Lower is better for log loss; higher is better for the other five.",
        "",
    ]
    return lines


def _md_cross_validation(report: dict[str, Any]) -> list[str]:
    cv_all = report.get("cross_validation")
    if not cv_all:
        return []
    keys = list(next(iter(cv_all.values()))["summary"].keys())
    lines = [
        "## Cross-validation (match-grouped, stratified)",
        "",
        "| Model | " + " | ".join(k.replace("_", " ") for k in keys) + " |",
        "|---" * (len(keys) + 1) + "|",
    ]
    for name, cv in cv_all.items():
        cells = [
            f"{cv['summary'][k]['mean']:.4f} ± {cv['summary'][k]['std']:.4f}"
            for k in keys
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def _md_by_phase(report: dict[str, Any]) -> list[str]:
    rows = report.get("by_phase")
    if not rows:
        return []
    lines = [
        "## Best model by stage of the chase",
        "",
        f"Model: **{report['best_model']}**",
        "",
        "| Phase | Rows | Accuracy | Log loss |",
        "|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['phase']} | {row['support']:,} | "
            f"{row['accuracy']:.4f} | {row['log_loss']:.4f} |"
        )
    lines.append("")
    return lines


def _md_serving(report: dict[str, Any]) -> list[str]:
    s = report.get("serving")
    if not s:
        return []
    size_mb = s["model_size_mb"]
    size = f"{size_mb:.2f} MB" if size_mb >= 1 else f"{size_mb * 1024:.0f} KB"
    return [
        "## Serving cost (best model)",
        "",
        f"Single-row `predict_proba`, as the API calls it, over {s['n_runs']} runs.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Latency p50 | {s['latency_p50_ms']:.2f} ms |",
        f"| Latency p95 | {s['latency_p95_ms']:.2f} ms |",
        f"| Model size (pickled) | {size} |",
        "",
    ]


def _md_shipped(report: dict[str, Any]) -> list[str]:
    shipped = report.get("shipped_model")
    if not shipped:
        return []
    lines = [
        "## Shipped model (`app/ml_model/pipe.pkl`)",
        "",
        "> Trained on the full dataset, so these rows were seen during training.",
        "> Treat as a sanity check on the artefact, not a generalisation estimate.",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for key, label in LEADERBOARD_COLS:
        if key in shipped:
            lines.append(f"| {label} | {shipped[key]:.4f} |")
    lines.append("")
    return lines


def _md_charts(report: dict[str, Any]) -> list[str]:
    charts = report.get("charts") or {}
    if not charts:
        return []
    lines = ["## Charts", ""]
    for name, path in charts.items():
        lines += [f"![{name}]({path})", ""]
    return lines


def markdown_report(report: dict[str, Any]) -> str:
    """Render the report dict as the Markdown written to ``evaluation.md``."""
    lines: list[str] = []
    for section in (
        _md_dataset,
        _md_leaderboard,
        _md_cross_validation,
        _md_by_phase,
        _md_serving,
        _md_shipped,
        _md_charts,
    ):
        lines += section(report)
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def _fit_and_score(
    name, model, X_train, X_test, y_train, y_test, roc_curves, calib_curves
):
    """Fit one candidate, score it, and record its ROC/calibration curves."""
    from sklearn.metrics import roc_auc_score, roc_curve  # type: ignore

    logger.info("Training %s", name)
    started = time.perf_counter()
    pipe = make_pipeline(model)
    pipe.fit(X_train, y_train)
    elapsed = time.perf_counter() - started

    metrics = score_estimator(pipe, X_test, y_test)
    metrics["fit_seconds"] = round(elapsed, 2)

    proba = _proba(pipe, X_test)
    if proba is not None:
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_curves[name] = (fpr, tpr, roc_auc_score(y_test, proba))
        calib_curves[name] = (np.asarray(y_test), proba)

    logger.info(
        "  %s: accuracy=%.4f roc_auc=%.4f log_loss=%.4f (%.1fs)",
        name,
        metrics["accuracy"],
        metrics.get("roc_auc", float("nan")),
        metrics.get("log_loss", float("nan")),
        elapsed,
    )
    return metrics, pipe


def _write_charts(report, roc_curves, calib_curves, best_name, out_dir) -> None:
    """Render the three charts, skipping silently if matplotlib is unavailable."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        logger.warning("matplotlib not installed - skipping charts")
        return

    charts: dict[str, str] = {}
    if roc_curves:
        plot_roc(roc_curves, os.path.join(out_dir, "roc_curve.png"))
        charts["ROC curve"] = "roc_curve.png"
    if calib_curves:
        top = dict(list(calib_curves.items())[:3])
        plot_calibration(top, os.path.join(out_dir, "calibration.png"))
        charts["Calibration"] = "calibration.png"
    if best_name:
        plot_confusion(
            report["models"][best_name]["confusion_matrix"],
            os.path.join(out_dir, "confusion_matrix.png"),
            f"Confusion matrix - {best_name}",
        )
        charts["Confusion matrix"] = "confusion_matrix.png"
    report["charts"] = charts


def _score_shipped_model(report, X_test, y_test, roc_curves) -> None:
    """Score ``pipe.pkl`` if it can be unpickled in this environment."""
    from sklearn.metrics import roc_auc_score, roc_curve  # type: ignore

    shipped = load_shipped_model()
    if shipped is None:
        return
    try:
        metrics = score_estimator(shipped, X_test, y_test)
        metrics["note"] = SHIPPED_MODEL_NOTE
        report["shipped_model"] = metrics
        proba = _proba(shipped, X_test)
        if proba is not None:
            fpr, tpr, _ = roc_curve(y_test, proba)
            roc_curves["Shipped pipe.pkl"] = (fpr, tpr, roc_auc_score(y_test, proba))
    except Exception as exc:  # pragma: no cover - env dependent
        logger.warning("Shipped model could not be scored: %s", exc)


def run(
    split: str = "group",
    test_size: float = 0.2,
    seed: int = 42,
    cv: int = 0,
    out_dir: str = REPORT_DIR,
    skip_charts: bool = False,
) -> dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    df = build_dataset(seed=seed)
    X_train, X_test, y_train, y_test, groups_train, test_rows = split_dataset(
        df, strategy=split, test_size=test_size, seed=seed
    )

    report: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "split": {"strategy": split, "test_size": test_size, "seed": seed},
        "dataset": {
            "rows": int(len(df)),
            "matches": int(df["match_id"].nunique()),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_matches": int(groups_train.nunique()),
            "test_matches": int(test_rows["match_id"].nunique()),
            "positive_rate": float(df["winner"].mean()),
            "features": FEATURES,
        },
        "models": {},
    }

    report["models"].update(baseline_metrics(X_test, y_test))

    roc_curves: dict[str, tuple] = {}
    calib_curves: dict[str, tuple] = {}
    fitted: dict[str, Any] = {}

    for name, model in candidate_models(seed).items():
        metrics, pipe = _fit_and_score(
            name, model, X_train, X_test, y_train, y_test, roc_curves, calib_curves
        )
        report["models"][name] = metrics
        fitted[name] = pipe

    ranked = [
        (name, m)
        for name, m in report["models"].items()
        if not name.startswith("Baseline") and "roc_auc" in m
    ]
    best_name = max(ranked, key=lambda kv: kv[1]["roc_auc"])[0] if ranked else None
    report["best_model"] = best_name

    if best_name:
        best_proba = _proba(fitted[best_name], X_test)
        report["by_phase"] = metrics_by_phase(
            y_test, best_proba, test_rows["balls_left"]
        )
        report["serving"] = serving_metrics(fitted[best_name], X_test, seed=seed)
        logger.info(
            "  %s serving: p50=%.2fms p95=%.2fms size=%.2fMB",
            best_name,
            report["serving"]["latency_p50_ms"],
            report["serving"]["latency_p95_ms"],
            report["serving"]["model_size_mb"],
        )

    _score_shipped_model(report, X_test, y_test, roc_curves)

    if cv:
        report["cross_validation"] = {}
        for name, model in candidate_models(seed).items():
            logger.info("Cross-validating %s (%d folds)", name, cv)
            report["cross_validation"][name] = cross_validate(
                name, model, X_train, y_train, groups_train, n_splits=cv, seed=seed
            )

    if not skip_charts:
        _write_charts(report, roc_curves, calib_curves, best_name, out_dir)

    json_path = os.path.join(out_dir, "metrics.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    logger.info("Wrote %s", json_path)

    md_path = os.path.join(out_dir, "evaluation.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(markdown_report(report))
    logger.info("Wrote %s", md_path)

    return report


def main(argv: list[str] | None = None) -> int:  # pragma: no cover
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        choices=["group", "random"],
        default="group",
        help="group = split by match (no leakage); random = row-level split",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cv", type=int, default=0, help="match-grouped CV folds (0 = skip)"
    )
    parser.add_argument("--out", default=REPORT_DIR)
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    report = run(
        split=args.split,
        test_size=args.test_size,
        seed=args.seed,
        cv=args.cv,
        out_dir=args.out,
        skip_charts=args.no_charts,
    )
    print()
    print(markdown_report(report))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
