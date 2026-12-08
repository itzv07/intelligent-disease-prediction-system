"""Unit tests for Phase 5 baseline model training and validation selection."""

from __future__ import annotations

import pandas as pd

from src.models.train import (
    build_candidate_models,
    select_best_validation_model,
    train_and_compare_on_validation,
)


def test_build_candidate_models_contains_all_six_algorithms() -> None:
    models = build_candidate_models(random_state=42)
    expected = {
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Extra Trees",
        "Support Vector Machine",
        "Naive Bayes",
    }
    assert set(models.keys()) == expected


def test_select_best_validation_model_does_not_rely_solely_on_accuracy() -> None:
    mock_df = pd.DataFrame(
        [
            {
                "model": "HighAccOverfit",
                "val_accuracy": 0.95,
                "val_macro_f1": 0.80,
                "val_min_class_recall": 0.0,
                "val_log_loss": 0.90,
                "overfit_gap": 0.05,
            },
            {
                "model": "BalancedCalibrated",
                "val_accuracy": 0.93,
                "val_macro_f1": 0.92,
                "val_min_class_recall": 0.80,
                "val_log_loss": 0.25,
                "overfit_gap": 0.02,
            },
        ]
    )
    selected_name, rationale = select_best_validation_model(mock_df)
    assert selected_name == "BalancedCalibrated"
    assert "validation macro F1=0.9200" in rationale


def test_train_and_compare_on_validation_executes_cleanly() -> None:
    result = train_and_compare_on_validation()
    assert len(result.models) == 6
    assert len(result.comparison_df) == 6
    assert result.selected_model_name in result.models

    required_cols = {
        "model",
        "train_accuracy",
        "val_accuracy",
        "val_macro_precision",
        "val_macro_recall",
        "val_macro_f1",
        "val_min_class_recall",
        "val_log_loss",
        "val_brier_score",
        "overfit_gap",
    }
    assert required_cols.issubset(set(result.comparison_df.columns))
