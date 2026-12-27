"""Tests for the evaluation harness (backend/app/services/evaluate.py)."""

import json
import os

import numpy as np
import pandas as pd
import pytest
from backend.app.services import evaluate as ev


@pytest.fixture
def toy_df():
    """A small, separable dataset shaped like the real feature table."""
    rng = np.random.default_rng(0)
    n = 400
    runs_left = rng.integers(1, 120, n)
    balls_left = rng.integers(6, 120, n)
    rrr = runs_left * 6 / balls_left
    crr = rng.uniform(4, 12, n)
    return pd.DataFrame(
        {
            "match_id": np.repeat(np.arange(n // 10), 10),
            "batting_team": rng.choice(["Mumbai Indians", "Delhi Capitals"], n),
            "bowling_team": rng.choice(["Chennai Super Kings", "Rajasthan Royals"], n),
            "city": rng.choice(["Mumbai", "Delhi"], n),
            "runs_left": runs_left,
            "balls_left": balls_left,
            "wickets": rng.integers(1, 11, n),
            "total_runs_x": rng.integers(120, 220, n),
            "crr": crr,
            "rrr": rrr,
            "winner": (rrr < crr).astype(int),
        }
    )


# --- metrics ---------------------------------------------------------------


def test_classification_metrics_reports_exactly_the_six():
    y = np.array([0, 1, 0, 1])
    m = ev.classification_metrics(y, y, np.array([0.01, 0.99, 0.02, 0.98]))
    assert set(m) == {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "log_loss",
        "confusion_matrix",
        "support",
        "positive_rate",
    }
    assert m["accuracy"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["log_loss"] < 0.05
    assert m["confusion_matrix"] == [[2, 0], [0, 2]]
    assert m["support"] == 4
    assert m["positive_rate"] == 0.5


def test_classification_metrics_without_probabilities():
    y = np.array([0, 1, 1, 0])
    m = ev.classification_metrics(y, np.array([0, 1, 0, 0]))
    assert "roc_auc" not in m
    assert "log_loss" not in m
    assert m["accuracy"] == 0.75


def test_classification_metrics_clips_extreme_probabilities():
    """log_loss must stay finite even for a confidently wrong 0.0/1.0."""
    y = np.array([0, 1])
    m = ev.classification_metrics(y, np.array([1, 0]), np.array([1.0, 0.0]))
    assert np.isfinite(m["log_loss"])


def test_metrics_by_phase_buckets_and_skips_thin_bands():
    y = np.array([1] * 100)
    proba = np.full(100, 0.9)
    # 110 balls -> 18.3 overs left; 50 balls -> 8.3 overs left.
    balls_left = np.concatenate([np.full(50, 110.0), np.full(50, 50.0)])
    rows = ev.metrics_by_phase(y, proba, balls_left)
    phases = [r["phase"] for r in rows]
    assert phases == ["16-20 overs left", "6-10 overs left"]
    assert "1-5 overs left" not in phases  # no rows land there
    assert all(r["accuracy"] == 1.0 for r in rows)
    assert all(np.isfinite(r["log_loss"]) for r in rows)


def test_baseline_metrics_present(toy_df):
    X = toy_df[ev.FEATURES]
    y = toy_df["winner"]
    base = ev.baseline_metrics(X, y)
    assert set(base) == {"Baseline - majority class", "Baseline - run-rate rule"}
    # The run-rate rule reconstructs the toy label exactly.
    assert base["Baseline - run-rate rule"]["accuracy"] == 1.0


# --- splitting -------------------------------------------------------------


def test_group_split_keeps_matches_disjoint(toy_df):
    X_tr, X_te, y_tr, y_te, g_tr, rows_te = ev.split_dataset(toy_df, strategy="group")
    assert set(g_tr) & set(rows_te["match_id"]) == set()
    assert len(X_tr) + len(X_te) == len(toy_df)
    assert list(X_tr.columns) == ev.FEATURES


def test_random_split_sizes(toy_df):
    X_tr, X_te, *_ = ev.split_dataset(toy_df, strategy="random", test_size=0.25)
    assert len(X_te) == pytest.approx(len(toy_df) * 0.25, abs=2)


def test_split_rejects_unknown_strategy(toy_df):
    with pytest.raises(ValueError, match="unknown split strategy"):
        ev.split_dataset(toy_df, strategy="nope")


# --- pipeline --------------------------------------------------------------


def test_pipeline_fits_and_scores(toy_df):
    from sklearn.linear_model import LogisticRegression

    X_tr, X_te, y_tr, y_te, _, _ = ev.split_dataset(toy_df, strategy="group")
    pipe = ev.make_pipeline(LogisticRegression(solver="liblinear"))
    pipe.fit(X_tr, y_tr)
    scores = ev.score_estimator(pipe, X_te, y_te)
    assert 0.0 <= scores["accuracy"] <= 1.0
    assert 0.0 <= scores["roc_auc"] <= 1.0


def test_pipeline_tolerates_unseen_category(toy_df):
    """handle_unknown='ignore' keeps inference alive for a new city/team."""
    from sklearn.linear_model import LogisticRegression

    pipe = ev.make_pipeline(LogisticRegression(solver="liblinear"))
    pipe.fit(toy_df[ev.FEATURES], toy_df["winner"])
    unseen = toy_df[ev.FEATURES].head(1).copy()
    unseen.loc[:, "city"] = "Atlantis"
    assert pipe.predict(unseen).shape == (1,)


def test_candidate_models_are_classifiers():
    models = ev.candidate_models()
    assert "Logistic Regression" in models
    assert "Random Forest" in models
    for model in models.values():
        assert hasattr(model, "predict_proba")


def test_load_shipped_model_missing_file_returns_none():
    assert ev.load_shipped_model("does/not/exist.pkl") is None


def test_serving_metrics(toy_df):
    from sklearn.linear_model import LogisticRegression

    X = toy_df[ev.FEATURES]
    pipe = ev.make_pipeline(LogisticRegression(solver="liblinear"))
    pipe.fit(X, toy_df["winner"])

    s = ev.serving_metrics(pipe, X, n_runs=25)
    assert s["n_runs"] == 25
    assert s["latency_p50_ms"] > 0
    assert s["latency_p95_ms"] >= s["latency_p50_ms"]
    assert s["model_size_mb"] > 0


def test_serving_metrics_caps_runs_at_sample_size(toy_df):
    """n_runs larger than the sample must not blow up on replace=False sampling."""
    from sklearn.linear_model import LogisticRegression

    X = toy_df[ev.FEATURES].head(12)
    pipe = ev.make_pipeline(LogisticRegression(solver="liblinear"))
    pipe.fit(toy_df[ev.FEATURES], toy_df["winner"])
    assert ev.serving_metrics(pipe, X, n_runs=500)["n_runs"] == 12


# --- report ----------------------------------------------------------------


def test_markdown_report_renders_sections():
    report = {
        "generated_at": "2026-01-01 00:00:00",
        "split": {"strategy": "group", "test_size": 0.2, "seed": 42},
        "dataset": {
            "rows": 100,
            "matches": 10,
            "train_rows": 80,
            "test_rows": 20,
            "train_matches": 8,
            "test_matches": 2,
            "positive_rate": 0.5,
            "features": ev.FEATURES,
        },
        "models": {"Logistic Regression": {"accuracy": 0.8, "roc_auc": 0.85}},
        "best_model": "Logistic Regression",
        "by_phase": [
            {
                "phase": "1-5 overs left",
                "support": 10,
                "accuracy": 0.9,
                "log_loss": 0.28,
            }
        ],
        "charts": {"ROC curve": "roc_curve.png"},
    }
    md = ev.markdown_report(report)
    assert "# Model evaluation" in md
    assert "Logistic Regression" in md
    assert "0.8000" in md
    assert "1-5 overs left" in md
    assert "![ROC curve](roc_curve.png)" in md


def test_markdown_report_handles_missing_metric():
    """A model without ROC-AUC renders a dash, not a crash."""
    report = {
        "generated_at": "2026-01-01 00:00:00",
        "split": {"strategy": "group", "test_size": 0.2, "seed": 42},
        "dataset": {
            "rows": 1,
            "matches": 1,
            "train_rows": 1,
            "test_rows": 1,
            "train_matches": 1,
            "test_matches": 1,
            "positive_rate": 0.5,
            "features": ev.FEATURES,
        },
        "models": {"Baseline - run-rate rule": {"accuracy": 0.6}},
    }
    assert "| - |" in ev.markdown_report(report)


def test_run_writes_report(tmp_path, monkeypatch, toy_df):
    """End-to-end run against the toy dataset, charts off."""
    monkeypatch.setattr(ev, "build_dataset", lambda **kwargs: toy_df)
    monkeypatch.setattr(
        ev,
        "candidate_models",
        lambda seed=42: {
            "Logistic Regression": __import__(
                "sklearn.linear_model", fromlist=["LogisticRegression"]
            ).LogisticRegression(solver="liblinear")
        },
    )
    monkeypatch.setattr(ev, "load_shipped_model", lambda *a, **k: None)

    report = ev.run(out_dir=str(tmp_path), skip_charts=True)

    assert report["best_model"] == "Logistic Regression"
    assert os.path.exists(tmp_path / "metrics.json")
    assert os.path.exists(tmp_path / "evaluation.md")
    saved = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert saved["dataset"]["rows"] == len(toy_df)
    assert "Baseline - majority class" in saved["models"]
