"""Versioned model artifact persistence with SHA-256 integrity verification."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.base import BaseEstimator

from src.config import CONFIG
from src.data.inspect_dataset import compute_sha256
from src.explainability.shap_explainer import ModelExplainer, save_global_shap_plot
from src.features.symptom_encoder import SymptomEncoder
from src.models.evaluate import run_evaluation
from src.models.train import train_and_compare_on_validation

DEFAULT_ARTIFACT_FILENAME = "disease_classifier_v1.joblib"
DEFAULT_MANIFEST_FILENAME = "model_manifest.json"


@dataclass(frozen=True)
class ModelArtifactBundle:
    """Complete verified pipeline artifact loaded from disk."""

    model_version: str
    model_name: str
    estimator: BaseEstimator
    encoder: SymptomEncoder
    class_labels: list[str]
    symptom_vocabulary: list[str]
    config: dict[str, Any]
    dataset_fingerprint: str
    trained_at_utc: str
    evaluation_metrics: dict[str, Any]
    package_versions: dict[str, str]
    global_shap_importance: list[dict[str, float | str]]


def _collect_package_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "shap": shap.__version__,
        "joblib": joblib.__version__,
    }


def save_model_artifact(
    bundle: ModelArtifactBundle,
    models_dir: Path | None = None,
    artifact_filename: str = DEFAULT_ARTIFACT_FILENAME,
    manifest_filename: str = DEFAULT_MANIFEST_FILENAME,
) -> tuple[Path, Path]:
    """Serialize complete model bundle with Joblib and write a SHA-256 manifest."""
    target_dir = models_dir or CONFIG.models_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    artifact_path = target_dir / artifact_filename
    manifest_path = target_dir / manifest_filename

    payload: dict[str, Any] = {
        "model_version": bundle.model_version,
        "model_name": bundle.model_name,
        "estimator": bundle.estimator,
        "encoder": bundle.encoder,
        "class_labels": bundle.class_labels,
        "symptom_vocabulary": bundle.symptom_vocabulary,
        "config": bundle.config,
        "dataset_fingerprint": bundle.dataset_fingerprint,
        "trained_at_utc": bundle.trained_at_utc,
        "evaluation_metrics": bundle.evaluation_metrics,
        "package_versions": bundle.package_versions,
        "global_shap_importance": bundle.global_shap_importance,
    }
    joblib.dump(payload, artifact_path, compress=3)
    artifact_sha256 = compute_sha256(artifact_path)

    manifest: dict[str, Any] = {
        "artifact_filename": artifact_filename,
        "artifact_sha256": artifact_sha256,
        "model_version": bundle.model_version,
        "model_name": bundle.model_name,
        "n_classes": len(bundle.class_labels),
        "vocabulary_size": len(bundle.symptom_vocabulary),
        "dataset_fingerprint": bundle.dataset_fingerprint,
        "trained_at_utc": bundle.trained_at_utc,
        "evaluation_metrics": bundle.evaluation_metrics,
        "package_versions": bundle.package_versions,
        "config": bundle.config,
        "global_shap_importance": bundle.global_shap_importance,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return artifact_path, manifest_path


def load_model_artifact(
    models_dir: Path | None = None,
    artifact_filename: str = DEFAULT_ARTIFACT_FILENAME,
    manifest_filename: str = DEFAULT_MANIFEST_FILENAME,
) -> ModelArtifactBundle:
    """Verify SHA-256 manifest before loading a serialized Joblib model bundle."""
    target_dir = models_dir or CONFIG.models_dir
    artifact_path = target_dir / artifact_filename
    manifest_path = target_dir / manifest_filename

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Refusing to load unverified model artifact: missing manifest at {manifest_path}."
        )
    if not artifact_path.exists():
        raise FileNotFoundError(f"Model artifact not found at {artifact_path}.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_sha = manifest.get("artifact_sha256")
    if not expected_sha:
        raise ValueError("Manifest is missing required 'artifact_sha256' checksum.")

    actual_sha = compute_sha256(artifact_path)
    if actual_sha != expected_sha:
        raise ValueError(
            "Model artifact integrity check failed: SHA-256 mismatch. "
            "Refusing to deserialize potentially tampered file."
        )

    raw = joblib.load(artifact_path)
    required_keys = {
        "model_version",
        "model_name",
        "estimator",
        "encoder",
        "class_labels",
        "symptom_vocabulary",
        "config",
        "dataset_fingerprint",
        "trained_at_utc",
        "evaluation_metrics",
        "package_versions",
        "global_shap_importance",
    }
    missing_keys = required_keys - set(raw.keys())
    if missing_keys:
        raise ValueError(f"Loaded artifact missing required keys: {sorted(missing_keys)}")

    encoder: SymptomEncoder = raw["encoder"]
    if not encoder.is_fitted:
        raise ValueError("Loaded SymptomEncoder is not fitted.")

    return ModelArtifactBundle(
        model_version=str(raw["model_version"]),
        model_name=str(raw["model_name"]),
        estimator=raw["estimator"],
        encoder=encoder,
        class_labels=list(raw["class_labels"]),
        symptom_vocabulary=list(raw["symptom_vocabulary"]),
        config=dict(raw["config"]),
        dataset_fingerprint=str(raw["dataset_fingerprint"]),
        trained_at_utc=str(raw["trained_at_utc"]),
        evaluation_metrics=dict(raw["evaluation_metrics"]),
        package_versions=dict(raw["package_versions"]),
        global_shap_importance=list(raw["global_shap_importance"]),
    )


def build_and_save_release_artifact(
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> tuple[Path, Path, ModelArtifactBundle]:
    """Train, evaluate, compute SHAP global importance, and save verified artifact."""
    train_res = train_and_compare_on_validation()
    eval_res = run_evaluation(training_result=train_res, reports_dir=reports_dir)
    splits = train_res.splits

    explainer = ModelExplainer(
        estimator=train_res.selected_model,
        feature_names=splits.encoder.vocabulary_,
        class_names=splits.classes,
    )
    global_shap = explainer.global_importance(splits.X_val, top_k=20)
    fig_dir = (reports_dir or CONFIG.reports_dir) / "figures"
    save_global_shap_plot(global_shap, fig_dir / "07_shap_global_importance.png")

    val_row = train_res.comparison_df[
        train_res.comparison_df["model"] == train_res.selected_model_name
    ].iloc[0]

    bundle = ModelArtifactBundle(
        model_version="1.0.0",
        model_name=train_res.selected_model_name,
        estimator=train_res.selected_model,
        encoder=splits.encoder,
        class_labels=splits.classes,
        symptom_vocabulary=splits.encoder.vocabulary_,
        config={
            "random_state": splits.metadata["random_state"],
            "split_strategy": splits.metadata["split_strategy"],
            "split_sizes": splits.metadata["split_sizes"],
            "min_known_symptoms": 2,
            "abstention_max_proba_threshold": 0.15,
        },
        dataset_fingerprint=str(splits.metadata["dataset_sha256"]),
        trained_at_utc=datetime.now(timezone.utc).isoformat(),
        evaluation_metrics={
            "validation": {
                "accuracy": float(val_row["val_accuracy"]),
                "macro_f1": float(val_row["val_macro_f1"]),
                "min_class_recall": float(val_row["val_min_class_recall"]),
                "log_loss": float(val_row["val_log_loss"]),
                "brier_score": float(val_row["val_brier_score"]),
            },
            "test": eval_res.test_metrics,
        },
        package_versions=_collect_package_versions(),
        global_shap_importance=global_shap,
    )
    artifact_path, manifest_path = save_model_artifact(bundle, models_dir=models_dir)
    return artifact_path, manifest_path, bundle


if __name__ == "__main__":
    art_path, man_path, saved_bundle = build_and_save_release_artifact()
    print(f"Saved verified artifact: {art_path}")
    print(f"Saved manifest: {man_path}")
    print(f"Top 5 global SHAP features: {saved_bundle.global_shap_importance[:5]}")
