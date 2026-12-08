"""Reusable baseline model training and validation-only comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.naive_bayes import BernoulliNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.features.build_features import FeatureSplits, build_feature_splits


@dataclass(frozen=True)
class TrainingComparisonResult:
    """Trained models and their train/validation comparison (test set untouched)."""

    splits: FeatureSplits
    models: dict[str, BaseEstimator]
    comparison_df: pd.DataFrame
    selected_model_name: str
    selected_model: BaseEstimator
    selection_rationale: str


def build_candidate_models(random_state: int = 42) -> dict[str, BaseEstimator]:
    """Instantiate the 6 required classical scikit-learn classifiers."""
    # CalibratedClassifierCV with cv=3 avoids 5-fold warnings when min train class count is 3
    calibrated_svc = CalibratedClassifierCV(
        estimator=SVC(kernel="linear", C=1.0, random_state=random_state),
        cv=3,
        method="sigmoid",
    )
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Support Vector Machine": calibrated_svc,
        "Naive Bayes": BernoulliNB(alpha=1.0),
    }


def compute_multiclass_brier(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    classes: list[str],
) -> float:
    """Compute multi-class Brier score (mean squared error of predicted probabilities)."""
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    one_hot = np.zeros_like(y_proba, dtype=np.float64)
    for row_idx, label in enumerate(y_true):
        one_hot[row_idx, class_to_idx[str(label)]] = 1.0
    return float(np.mean(np.sum((y_proba - one_hot) ** 2, axis=1)))


def evaluate_predictions(
    estimator: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    classes: list[str],
) -> dict[str, float]:
    """Compute classification and probability-calibration metrics on a given split."""
    y_pred = estimator.predict(X)
    y_proba = estimator.predict_proba(X)

    acc = float(accuracy_score(y, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y, y_pred, labels=classes, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y, y_pred, labels=classes, average="weighted", zero_division=0
    )
    _, per_class_recall, _, _ = precision_recall_fscore_support(
        y, y_pred, labels=classes, average=None, zero_division=0
    )

    ll = float(log_loss(y, y_proba, labels=classes))
    brier = compute_multiclass_brier(y, y_proba, classes)

    return {
        "accuracy": acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "min_class_recall": float(np.min(per_class_recall)),
        "log_loss": ll,
        "brier_score": brier,
    }


def select_best_validation_model(comparison_df: pd.DataFrame) -> tuple[str, str]:
    """Select the candidate model using validation metrics only (never accuracy alone).

    Ranking priority:
    1. Highest validation macro_f1 (treats all 41 disease classes equally)
    2. Highest validation min_class_recall (guards against weak-recall classes)
    3. Lowest validation log_loss (better probability calibration)
    4. Lowest overfitting gap (train_accuracy - val_accuracy)
    """
    ranked = comparison_df.sort_values(
        by=["val_macro_f1", "val_min_class_recall", "val_log_loss", "overfit_gap"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)

    best_row = ranked.iloc[0]
    best_name = str(best_row["model"])
    rationale = (
        f"Selected '{best_name}' based on validation macro F1={best_row['val_macro_f1']:.4f}, "
        f"min class recall={best_row['val_min_class_recall']:.4f}, "
        f"log_loss={best_row['val_log_loss']:.4f}, "
        f"and train-val gap={best_row['overfit_gap']:.4f} (test set untouched)."
    )
    return best_name, rationale


def train_and_compare_on_validation(
    splits: FeatureSplits | None = None,
) -> TrainingComparisonResult:
    """Train all 6 baseline models on train split and compare on validation split only."""
    data = splits or build_feature_splits()
    seed = int(data.metadata["random_state"])
    candidates = build_candidate_models(random_state=seed)

    rows: list[dict[str, Any]] = []
    fitted_models: dict[str, BaseEstimator] = {}

    for name, estimator in candidates.items():
        estimator.fit(data.X_train, data.y_train)
        fitted_models[name] = estimator

        train_metrics = evaluate_predictions(estimator, data.X_train, data.y_train, data.classes)
        val_metrics = evaluate_predictions(estimator, data.X_val, data.y_val, data.classes)

        rows.append(
            {
                "model": name,
                "train_accuracy": train_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_precision": val_metrics["macro_precision"],
                "val_macro_recall": val_metrics["macro_recall"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_weighted_precision": val_metrics["weighted_precision"],
                "val_weighted_recall": val_metrics["weighted_recall"],
                "val_weighted_f1": val_metrics["weighted_f1"],
                "val_min_class_recall": val_metrics["min_class_recall"],
                "val_log_loss": val_metrics["log_loss"],
                "val_brier_score": val_metrics["brier_score"],
                "overfit_gap": train_metrics["accuracy"] - val_metrics["accuracy"],
            }
        )

    comparison_df = pd.DataFrame(rows).sort_values(
        by=["val_macro_f1", "val_log_loss"], ascending=[False, True]
    ).reset_index(drop=True)

    best_name, rationale = select_best_validation_model(comparison_df)

    return TrainingComparisonResult(
        splits=data,
        models=fitted_models,
        comparison_df=comparison_df,
        selected_model_name=best_name,
        selected_model=fitted_models[best_name],
        selection_rationale=rationale,
    )


if __name__ == "__main__":
    result = train_and_compare_on_validation()
    cols = [
        "model",
        "train_accuracy",
        "val_accuracy",
        "val_macro_f1",
        "val_min_class_recall",
        "val_log_loss",
        "val_brier_score",
    ]
    print(result.comparison_df[cols].to_string(index=False))
    print("\n" + result.selection_rationale)
