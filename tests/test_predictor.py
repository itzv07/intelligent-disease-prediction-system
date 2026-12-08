"""Unit tests for Phase 8 PredictionEngine and safety guardrails."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.inference.predictor import (
    ABSTENTION_MESSAGE,
    EMERGENCY_GUIDANCE,
    PredictionEngine,
)
from src.models.artifacts import load_model_artifact


@pytest.fixture(scope="module")
def engine() -> PredictionEngine:
    return PredictionEngine.from_models_dir()


def test_empty_input_abstains(engine: PredictionEngine) -> None:
    res = engine.predict(["", "   "])
    assert res.status == "abstained"
    assert res.message == ABSTENTION_MESSAGE
    assert res.candidates == []
    assert res.explanation is None


def test_unknown_only_symptoms_abstain_and_report_unknowns(engine: PredictionEngine) -> None:
    res = engine.predict(["totally_unknown_symptom", "another_fake_one"])
    assert res.status == "abstained"
    assert res.message == ABSTENTION_MESSAGE
    assert res.known_symptoms == []
    assert res.unknown_symptoms == ["totally_unknown_symptom", "another_fake_one"]
    assert res.candidates == []


def test_single_symptom_abstains_due_to_insufficient_evidence(engine: PredictionEngine) -> None:
    res = engine.predict(["itching"])
    assert res.status == "abstained"
    assert res.message == ABSTENTION_MESSAGE
    assert res.known_symptoms == ["itching"]
    assert res.candidates == []


def test_emergency_symptom_suppresses_prediction(engine: PredictionEngine) -> None:
    res = engine.predict([" Chest_Pain ", "sweating", "vomiting"])
    assert res.status == "emergency_notice"
    assert res.message == EMERGENCY_GUIDANCE
    assert res.emergency_symptoms_detected == ["chest_pain"]
    assert res.candidates == []
    assert res.explanation is None


def test_valid_non_emergency_symptoms_return_experimental_candidates_and_shap(
    engine: PredictionEngine,
) -> None:
    res = engine.predict(
        ["itching", " skin_rash ", "nodal_skin_eruptions", "unknown_extra"],
        top_k=3,
    )
    assert res.status == "experimental_result"
    assert res.known_symptoms == ["itching", "skin_rash", "nodal_skin_eruptions"]
    assert res.unknown_symptoms == ["unknown_extra"]
    assert len(res.candidates) == 3
    assert res.candidates[0].disease_label == "Fungal infection"
    assert res.explanation is not None
    assert "do not represent medical causation" in res.explanation["disclaimer"]
    assert res.model_version == "1.0.0"


def test_low_confidence_score_triggers_abstention() -> None:
    bundle = load_model_artifact()
    strict_config = dict(bundle.config)
    strict_config["abstention_max_proba_threshold"] = 0.99
    strict_bundle = replace(bundle, config=strict_config)
    strict_engine = PredictionEngine(strict_bundle)

    res = strict_engine.predict(["fatigue", "headache"])
    assert res.status == "abstained"
    assert res.message == ABSTENTION_MESSAGE
    assert res.candidates == []
