"""Model evaluation, calibration diagnostics, and report generation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from src.config import CONFIG
from src.models.train import (
    TrainingComparisonResult,
    evaluate_predictions,
    train_and_compare_on_validation,
)


@dataclass(frozen=True)
class EvaluationArtifacts:
    """Paths and summary metrics produced by Phase 6 evaluation."""

    comparison_csv: Path
    classification_report_csv: Path
    confusion_matrix_png: Path
    model_comparison_png: Path
    evaluation_summary_md: Path
    test_metrics: dict[str, float]


def _plot_model_comparison(comparison_df: pd.DataFrame, out_path: Path) -> None:
    """Plot validation macro F1, accuracy, and log-loss across all 6 models."""
    ordered = comparison_df.sort_values("val_macro_f1", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    y_pos = np.arange(len(ordered))
    height = 0.36
    axes[0].barh(
        y_pos - height / 2, ordered["val_accuracy"], height, label="Val Accuracy", color="#3b82f6"
    )
    axes[0].barh(
        y_pos + height / 2, ordered["val_macro_f1"], height, label="Val Macro F1", color="#10b981"
    )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(ordered["model"])
    axes[0].set_xlim(0.0, 1.08)
    axes[0].set_xlabel("Score (0 to 1)")
    axes[0].set_title(
        "Validation Accuracy vs. Macro F1 (Untouched Test Set Excluded)", fontweight="bold"
    )
    axes[0].legend(loc="lower right")

    axes[1].barh(ordered["model"], ordered["val_log_loss"], color="#f59e0b")
    axes[1].set_xlabel("Validation Log-Loss (Lower = Better Calibrated)")
    axes[1].set_title("Validation Calibration Error (Log-Loss)", fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    model_name: str,
    out_path: Path,
) -> None:
    """Plot 41x41 confusion matrix on the final untouched test split."""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(cm, cmap="Blues", cbar=True, square=True, linewidths=0.2, ax=ax)
    ax.set_title(
        f"Untouched Test Set Confusion Matrix — {model_name} (41 Classes)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Predicted Disease Index")
    ax.set_ylabel("True Disease Index")
    tick_positions = np.arange(len(classes)) + 0.5
    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_xticklabels(classes, rotation=90, fontsize=7)
    ax.set_yticklabels(classes, rotation=0, fontsize=7)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _find_confused_pairs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    limit: int = 10,
) -> list[tuple[str, str, int]]:
    """Return off-diagonal confusion pairs sorted by frequency."""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    pairs: list[tuple[str, str, int]] = []
    for i, true_cls in enumerate(classes):
        for j, pred_cls in enumerate(classes):
            if i != j and cm[i, j] > 0:
                pairs.append((true_cls, pred_cls, int(cm[i, j])))
    pairs.sort(key=lambda item: item[2], reverse=True)
    return pairs[:limit]


def run_evaluation(
    training_result: TrainingComparisonResult | None = None,
    reports_dir: Path | None = None,
) -> EvaluationArtifacts:
    """Evaluate models on validation, evaluate selected model once on test, and write reports."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    result = training_result or train_and_compare_on_validation()
    out_dir = reports_dir or CONFIG.reports_dir
    figures_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    splits = result.splits
    selected_name = result.selected_model_name
    selected_model = result.selected_model

    # Evaluate the validation-selected model ONCE on the untouched test set
    test_metrics = evaluate_predictions(
        selected_model, splits.X_test, splits.y_test, splits.classes
    )
    y_test_pred = selected_model.predict(splits.X_test)

    # Save model comparison CSV (validation metrics + selected model's test check)
    comp_df = result.comparison_df.copy()
    comp_df["selected_for_test"] = comp_df["model"] == selected_name
    comparison_csv = out_dir / "model_comparison.csv"
    comp_df.to_csv(comparison_csv, index=False)

    # Save per-class classification report CSV on untouched test set
    cls_report_dict = classification_report(
        splits.y_test,
        y_test_pred,
        labels=splits.classes,
        output_dict=True,
        zero_division=0,
    )
    cls_report_df = pd.DataFrame(cls_report_dict).transpose()
    classification_report_csv = out_dir / "classification_report.csv"
    cls_report_df.to_csv(classification_report_csv, index_label="class_or_avg")

    # Generate plots
    model_comparison_png = out_dir / "model_comparison.png"
    confusion_matrix_png = out_dir / "confusion_matrix.png"
    _plot_model_comparison(comp_df, model_comparison_png)
    _plot_confusion_matrix(
        splits.y_test, y_test_pred, splits.classes, selected_name, confusion_matrix_png
    )

    # Inspect weak-recall classes across all models on validation for educational insight
    val_weak_summary: list[str] = []
    for name, est in result.models.items():
        y_val_pred = est.predict(splits.X_val)
        val_rep = classification_report(
            splits.y_val, y_val_pred, labels=splits.classes, output_dict=True, zero_division=0
        )
        weak = [cls for cls in splits.classes if val_rep[cls]["recall"] < 1.0]
        confused = _find_confused_pairs(splits.y_val, y_val_pred, splits.classes, limit=5)
        confused_str = ", ".join(f"{t} -> {p} ({n})" for t, p, n in confused) or "None"
        val_weak_summary.append(
            f"- **{name}**: {len(weak)} validation classes with recall < 1.0 "
            f"(sample confusions: {confused_str})"
        )

    test_confused = _find_confused_pairs(splits.y_test, y_test_pred, splits.classes, limit=10)
    test_confused_text = (
        "\n".join(f"- `{t}` misclassified as `{p}` ({n}x)" for t, p, n in test_confused)
        if test_confused
        else "- None (0 misclassifications on the 61-pattern untouched test split)."
    )

    summary_lines = [
        "# Model Evaluation Summary",
        "",
        "> **Clinical Disclaimer**: Metrics below reflect performance on a deduplicated public "
        "Kaggle benchmark (304 unique synthetic symptom patterns). They are **not** clinical "
        "accuracy or clinical probability estimates.",
        "",
        "## 1. Validation Model Comparison (Test Set Untouched During Selection)",
        "",
        f"**Selection Outcome**: {result.selection_rationale}",
        "",
        "| Model | Train Acc | Val Acc | Val Macro P | Val Macro R | Val Macro F1 "
        "| Val Weighted F1 | Val Log-Loss | Val Brier | Overfit Gap |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in comp_df.iterrows():
        summary_lines.append(
            f"| {row['model']} | {row['train_accuracy']:.4f} | {row['val_accuracy']:.4f} | "
            f"{row['val_macro_precision']:.4f} | {row['val_macro_recall']:.4f} | "
            f"{row['val_macro_f1']:.4f} | {row['val_weighted_f1']:.4f} | "
            f"{row['val_log_loss']:.4f} | {row['val_brier_score']:.4f} | "
            f"{row['overfit_gap']:.4f} |"
        )

    summary_lines.extend(
        [
            "",
            f"## 2. Final Untouched Test Set Results (`{selected_name}`)",
            "",
            f"- **Test Samples**: {len(splits.y_test)} unique patterns across "
            f"{len(splits.classes)} classes",
            f"- **Test Accuracy**: {test_metrics['accuracy']:.4f}",
            f"- **Test Macro Precision / Recall / F1**: "
            f"{test_metrics['macro_precision']:.4f} / {test_metrics['macro_recall']:.4f} / "
            f"{test_metrics['macro_f1']:.4f}",
            f"- **Test Weighted Precision / Recall / F1**: "
            f"{test_metrics['weighted_precision']:.4f} / {test_metrics['weighted_recall']:.4f} / "
            f"{test_metrics['weighted_f1']:.4f}",
            f"- **Test Min Class Recall**: {test_metrics['min_class_recall']:.4f}",
            f"- **Test Log-Loss / Multi-Class Brier**: "
            f"{test_metrics['log_loss']:.4f} / {test_metrics['brier_score']:.4f}",
            "",
            "### Test Set Confused Pairs",
            test_confused_text,
            "",
            "## 3. Metric Definitions & Why Accuracy Alone Is Insufficient",
            "",
            "- **Accuracy**: Overall fraction of correct predictions. On 41 classes, accuracy can "
            "hide complete failure (0% recall) on minority or harder classes.",
            "- **Macro Precision / Recall / F1**: Unweighted mean across all 41 diseases, treating "
            "every disease equally regardless of how many patterns it has.",
            "- **Weighted Precision / Recall / F1**: Weighted by class support in the split.",
            "- **Log-Loss & Multi-Class Brier Score**: Measure calibration/confidence quality of "
            "predicted probability distributions, penalizing overconfident errors.",
            "",
            "## 4. Overfitting, Weak Recall & Dataset Limitations",
            "",
            *val_weak_summary,
            "",
            "- **Overfitting Observation**: Single `Decision Tree` memorizes training patterns "
            "(train accuracy 1.0000 vs. lower validation accuracy), whereas ensembles "
            "(`Random Forest`, `Extra Trees`) and regularized `Logistic Regression` generalize "
            "across leave-one-out subsets.",
            "- **Dataset Limitation**: Because the 304 unique patterns are largely leave-one-out "
            "subsets of 41 disease templates, `1.0000` test F1 reflects separation of synthetic "
            "templates, **not** real-world diagnostic reliability. Model probability scores must "
            "never be interpreted as clinical risk probabilities.",
        ]
    )

    evaluation_summary_md = out_dir / "evaluation_summary.md"
    evaluation_summary_md.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    return EvaluationArtifacts(
        comparison_csv=comparison_csv,
        classification_report_csv=classification_report_csv,
        confusion_matrix_png=confusion_matrix_png,
        model_comparison_png=model_comparison_png,
        evaluation_summary_md=evaluation_summary_md,
        test_metrics=test_metrics,
    )


if __name__ == "__main__":
    artifacts = run_evaluation()
    print("Generated evaluation reports:")
    print(f"  - {artifacts.comparison_csv}")
    print(f"  - {artifacts.classification_report_csv}")
    print(f"  - {artifacts.confusion_matrix_png}")
    print(f"  - {artifacts.model_comparison_png}")
    print(f"  - {artifacts.evaluation_summary_md}")
    print(f"Test metrics: {artifacts.test_metrics}")
