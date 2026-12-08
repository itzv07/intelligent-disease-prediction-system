"""Unit tests for Phase 7 SHAP explainability and verified model artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.explainability.shap_explainer import EXPLAINABILITY_DISCLAIMER, ModelExplainer
from src.features.symptom_encoder import SymptomEncoder
from src.models.artifacts import (
    ModelArtifactBundle,
    load_model_artifact,
    save_model_artifact,
)


def _make_dummy_bundle() -> ModelArtifactBundle:
    encoder = SymptomEncoder().fit([["itching", "skin_rash"], ["fever", "cough"]])
    X = encoder.transform([["itching", "skin_rash"], ["fever", "cough"]])
    y = np.array(["Fungal infection", "Common Cold"])
    clf = RandomForestClassifier(n_estimators=10, random_state=42).fit(X, y)
    explainer = ModelExplainer(clf, encoder.vocabulary_, ["Common Cold", "Fungal infection"])
    global_imp = explainer.global_importance(X, top_k=4)
    return ModelArtifactBundle(
        model_version="0.0.1-test",
        model_name="Random Forest",
        estimator=clf,
        encoder=encoder,
        class_labels=["Common Cold", "Fungal infection"],
        symptom_vocabulary=encoder.vocabulary_,
        config={"random_state": 42},
        dataset_fingerprint="abc123",
        trained_at_utc="2026-01-01T00:00:00+00:00",
        evaluation_metrics={"validation": {"accuracy": 1.0}},
        package_versions={"python": "3.11"},
        global_shap_importance=global_imp,
    )


def test_shap_explainer_returns_attributions_with_disclaimer() -> None:
    bundle = _make_dummy_bundle()
    explainer = ModelExplainer(
        bundle.estimator, bundle.symptom_vocabulary, bundle.class_labels
    )
    x_row = bundle.encoder.transform([["itching", "skin_rash"]])[0]
    exp = explainer.explain_prediction(x_row, target_class="Fungal infection", top_k=4)

    assert exp["target_class"] == "Fungal infection"
    assert len(exp["contributions"]) > 0
    assert exp["disclaimer"] == EXPLAINABILITY_DISCLAIMER
    assert "do not represent medical causation" in exp["disclaimer"]


def test_save_and_load_model_artifact_verifies_sha256(tmp_path: Path) -> None:
    bundle = _make_dummy_bundle()
    art_path, man_path = save_model_artifact(bundle, models_dir=tmp_path)
    assert art_path.exists()
    assert man_path.exists()

    loaded = load_model_artifact(models_dir=tmp_path)
    assert loaded.model_version == "0.0.1-test"
    assert loaded.symptom_vocabulary == bundle.symptom_vocabulary
    assert loaded.encoder.is_fitted

    # Tamper with artifact bytes -> must fail SHA-256 verification
    art_path.write_bytes(art_path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_model_artifact(models_dir=tmp_path)


def test_load_model_artifact_rejects_missing_manifest(tmp_path: Path) -> None:
    bundle = _make_dummy_bundle()
    _, man_path = save_model_artifact(bundle, models_dir=tmp_path)
    man_path.unlink()

    with pytest.raises(FileNotFoundError, match="missing manifest"):
        load_model_artifact(models_dir=tmp_path)


def test_manifest_json_contains_required_metadata(tmp_path: Path) -> None:
    bundle = _make_dummy_bundle()
    _, man_path = save_model_artifact(bundle, models_dir=tmp_path)
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    assert manifest["model_name"] == "Random Forest"
    assert manifest["n_classes"] == 2
    assert manifest["vocabulary_size"] == 4
    assert len(manifest["artifact_sha256"]) == 64
