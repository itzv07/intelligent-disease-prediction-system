"""Unit tests for Phase 6 model evaluation and report generation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.models.evaluate import run_evaluation


def test_run_evaluation_generates_all_required_reports(tmp_path: Path) -> None:
    artifacts = run_evaluation(reports_dir=tmp_path)

    assert artifacts.comparison_csv.exists()
    assert artifacts.classification_report_csv.exists()
    assert artifacts.confusion_matrix_png.exists()
    assert artifacts.model_comparison_png.exists()
    assert artifacts.evaluation_summary_md.exists()

    comp_df = pd.read_csv(artifacts.comparison_csv)
    assert len(comp_df) == 6
    assert int(comp_df["selected_for_test"].sum()) == 1

    cls_df = pd.read_csv(artifacts.classification_report_csv)
    assert len(cls_df) >= 41
    assert 0.0 <= artifacts.test_metrics["accuracy"] <= 1.0
    assert 0.0 <= artifacts.test_metrics["macro_f1"] <= 1.0
