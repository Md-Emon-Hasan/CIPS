"""Training + evaluation for the CIPS win-probability model.

The target (``winner``) is binary -- did the chasing team go on to win -- so this
is a **classification** problem and the reported metrics are classification
metrics: accuracy, precision, recall, F1, ROC-AUC and log loss.

The metric definitions and the one-hot pipeline live in :mod:`evaluate` so that
training and the evaluation report can never drift apart.

Run from the ``backend`` directory::

    python -m app.services.model_evaluation            # train + save the champion
    python -m app.services.model_evaluation --all      # train every candidate
"""

from __future__ import annotations

import argparse
import logging
import os
import pickle
import sys
from typing import Any

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(module)s - %(message)s"
)

# Relative import works however this module is imported; the fallback covers
# direct execution as a script, where there is no parent package.
try:
    from .evaluate import REPORT_DIR, classification_metrics, make_pipeline
except ImportError:  # pragma: no cover - `python app/services/model_evaluation.py`
    sys.path.insert(
        0,
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    )
    from app.services.evaluate import (  # type: ignore[no-redef]
        REPORT_DIR,
        classification_metrics,
        make_pipeline,
    )

#: The six metrics reported everywhere in this project, in display order.
METRIC_LABELS = [
    ("accuracy", "Accuracy"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1", "F1 Score"),
    ("roc_auc", "ROC-AUC"),
    ("log_loss", "Log Loss"),
]


def evaluate_model(model_name, model, X_test, y_test) -> dict[str, Any]:
    """Evaluate a fitted classifier on the test set and print the metrics.

    Returns the metric dict (see :func:`evaluate.classification_metrics`).
    """
    try:
        logging.info(f"Evaluating {model_name} model.")
        y_pred = model.predict(X_test)

        y_proba = None
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]

        metrics = classification_metrics(y_test, y_pred, y_proba)

        print(f"----- {model_name} Model Evaluation Metrics -----")
        for key, label in METRIC_LABELS:
            if key in metrics:
                print(f"{label}: {metrics[key]:.4f}")
        print(f"Confusion Matrix: {metrics['confusion_matrix']}")

        logging.info(f"{model_name} model evaluation completed.")
        return metrics
    except Exception as e:
        logging.error(f"Error evaluating {model_name} model: {e}")
        raise


def train_and_evaluate(
    model_name, model, X_train, X_test, y_train, y_test, save_path=None
) -> Any:
    """Train the classifier inside the one-hot pipeline, evaluate, optionally save."""
    try:
        logging.info(f"Training {model_name} model.")
        pipe = make_pipeline(model)
        pipe.fit(X_train, y_train)
        logging.info(f"{model_name} model trained successfully.")

        evaluate_model(model_name, pipe, X_test, y_test)

        if save_path:
            try:
                logging.info(f"Saving {model_name} model to: {save_path}")
                os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
                pickle.dump(pipe, open(save_path, "wb"))
                logging.info(f"{model_name} model saved successfully.")
            except Exception as e:
                logging.error(f"Error saving {model_name} model: {e}")

        return pipe
    except Exception as e:
        logging.error(f"Error training and evaluating {model_name} model: {e}")
        raise


def main(argv: list[str] | None = None) -> int:  # pragma: no cover
    from .evaluate import MODEL_PATH, build_dataset, candidate_models, split_dataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all",
        action="store_true",
        help="train every candidate, not just the champion",
    )
    parser.add_argument(
        "--split",
        choices=["group", "random"],
        default="group",
        help="group = split by match (no leakage); random = row-level split",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save-path",
        default=MODEL_PATH,
        help="where to write the trained pipeline (default: app/ml_model/pipe.pkl)",
    )
    args = parser.parse_args(argv)

    df = build_dataset(seed=args.seed)
    X_train, X_test, y_train, y_test, _, _ = split_dataset(
        df, strategy=args.split, seed=args.seed
    )

    models = candidate_models(args.seed)
    if not args.all:
        # Logistic Regression is the champion on the match-grouped split; see
        # `python -m app.services.evaluate` and reports/evaluation.md.
        models = {"Logistic Regression": models["Logistic Regression"]}

    for name, model in models.items():
        save_path = args.save_path if len(models) == 1 else None
        train_and_evaluate(
            name, model, X_train, X_test, y_train, y_test, save_path=save_path
        )

    print(
        f"\nFull comparison report: python -m app.services.evaluate  ->  {REPORT_DIR}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
