"""Safe prediction engine with normalization, emergency guardrail, and abstention."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from src.config import CONFIG
from src.explainability.shap_explainer import EXPLAINABILITY_DISCLAIMER, ModelExplainer
from src.features.symptom_encoder import normalize_symptom_list
from src.models.artifacts import ModelArtifactBundle, load_model_artifact

EDUCATIONAL_DISCLAIMER = (
    "EDUCATIONAL RESEARCH PROTOTYPE ONLY: These outputs are experimental machine learning "
    "scores from a non-clinical public benchmark. They do not diagnose, confirm, rule out, "
    "or treat any disease."
)

EMERGENCY_GUIDANCE = (
    "One or more selected symptoms may indicate a serious or urgent medical situation. "
    "This educational tool will not classify or reassure you. Please seek immediate "
    "professional or emergency medical help right away."
)

ABSTENTION_MESSAGE = "unable to provide a reliable model result"

PredictionStatus = Literal["experimental_result", "abstained", "emergency_notice"]


@dataclass(frozen=True)
class CandidateOutput:
    """Single experimental candidate class output."""

    disease_label: str
    experimental_score: float


@dataclass(frozen=True)
class PredictionResult:
    """Structured inference response returned by PredictionEngine."""

    status: PredictionStatus
    message: str
    disclaimer: str
    normalized_symptoms: list[str]
    known_symptoms: list[str]
    unknown_symptoms: list[str]
    emergency_symptoms_detected: list[str]
    candidates: list[CandidateOutput]
    uncertainty_note: str
    explanation: dict[str, Any] | None
    model_version: str
    model_name: str
    dataset_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize PredictionResult to a plain JSON-compatible dictionary."""
        return asdict(self)


class PredictionEngine:
    """Loads a verified model bundle and executes guarded, explainable inference."""

    def __init__(
        self,
        bundle: ModelArtifactBundle,
        emergency_symptoms: frozenset[str] | None = None,
    ) -> None:
        self.bundle = bundle
        self.emergency_symptoms = (
            CONFIG.emergency_red_flag_symptoms
            if emergency_symptoms is None
            else emergency_symptoms
        )
        self.min_known_symptoms = int(bundle.config.get("min_known_symptoms", 2))
        self.abstention_threshold = float(
            bundle.config.get("abstention_max_proba_threshold", 0.15)
        )
        self._explainer = ModelExplainer(
            estimator=bundle.estimator,
            feature_names=bundle.symptom_vocabulary,
            class_names=bundle.class_labels,
        )

    @classmethod
    def from_models_dir(cls, models_dir: Path | None = None) -> PredictionEngine:
        """Load and SHA-256-verify the model bundle from disk."""
        bundle = load_model_artifact(models_dir=models_dir)
        return cls(bundle=bundle)

    def list_vocabulary(self) -> list[str]:
        """Return the sorted list of canonical symptom tokens supported by the model."""
        return list(self.bundle.symptom_vocabulary)

    def predict(self, raw_symptoms: Sequence[str], top_k: int = 5) -> PredictionResult:
        """Validate, normalize, check guardrails, and run experimental inference."""
        normalized = normalize_symptom_list(raw_symptoms)

        if not normalized:
            return PredictionResult(
                status="abstained",
                message=ABSTENTION_MESSAGE,
                disclaimer=EDUCATIONAL_DISCLAIMER,
                normalized_symptoms=[],
                known_symptoms=[],
                unknown_symptoms=[],
                emergency_symptoms_detected=[],
                candidates=[],
                uncertainty_note="No valid symptoms were provided.",
                explanation=None,
                model_version=self.bundle.model_version,
                model_name=self.bundle.model_name,
                dataset_fingerprint=self.bundle.dataset_fingerprint,
            )

        # 1. Emergency red-flag guardrail BEFORE any classification
        emergency_hits = [s for s in normalized if s in self.emergency_symptoms]
        if emergency_hits:
            return PredictionResult(
                status="emergency_notice",
                message=EMERGENCY_GUIDANCE,
                disclaimer=EDUCATIONAL_DISCLAIMER,
                normalized_symptoms=normalized,
                known_symptoms=[],
                unknown_symptoms=[],
                emergency_symptoms_detected=emergency_hits,
                candidates=[],
                uncertainty_note="Model inference suppressed due to emergency red-flag symptoms.",
                explanation=None,
                model_version=self.bundle.model_version,
                model_name=self.bundle.model_name,
                dataset_fingerprint=self.bundle.dataset_fingerprint,
            )

        # 2. Encode known symptoms & report unknown tokens
        X_vec, known_rows, unknown_rows = self.bundle.encoder.transform_with_report([normalized])
        known = known_rows[0]
        unknown = unknown_rows[0]

        if len(known) < self.min_known_symptoms:
            return PredictionResult(
                status="abstained",
                message=ABSTENTION_MESSAGE,
                disclaimer=EDUCATIONAL_DISCLAIMER,
                normalized_symptoms=normalized,
                known_symptoms=known,
                unknown_symptoms=unknown,
                emergency_symptoms_detected=[],
                candidates=[],
                uncertainty_note=(
                    f"Only {len(known)} recognized symptom(s) provided; at least "
                    f"{self.min_known_symptoms} recognized symptoms are required because "
                    "training records contain 3 to 17 symptoms."
                ),
                explanation=None,
                model_version=self.bundle.model_version,
                model_name=self.bundle.model_name,
                dataset_fingerprint=self.bundle.dataset_fingerprint,
            )

        # 3. Run experimental model inference
        proba = self.bundle.estimator.predict_proba(X_vec)[0]
        order = proba.argsort()[::-1][: max(1, top_k)]
        top_score = float(proba[order[0]])
        top_label = self.bundle.class_labels[int(order[0])]

        if top_score < self.abstention_threshold:
            return PredictionResult(
                status="abstained",
                message=ABSTENTION_MESSAGE,
                disclaimer=EDUCATIONAL_DISCLAIMER,
                normalized_symptoms=normalized,
                known_symptoms=known,
                unknown_symptoms=unknown,
                emergency_symptoms_detected=[],
                candidates=[],
                uncertainty_note=(
                    f"Top experimental score ({top_score:.3f}) is below the "
                    f"abstention threshold ({self.abstention_threshold:.2f})."
                ),
                explanation=None,
                model_version=self.bundle.model_version,
                model_name=self.bundle.model_name,
                dataset_fingerprint=self.bundle.dataset_fingerprint,
            )

        candidates = [
            CandidateOutput(
                disease_label=self.bundle.class_labels[int(idx)],
                experimental_score=round(float(proba[int(idx)]), 4),
            )
            for idx in order
        ]
        explanation = self._explainer.explain_prediction(
            X_vec[0], target_class=top_label, top_k=8
        )
        explanation["disclaimer"] = EXPLAINABILITY_DISCLAIMER

        return PredictionResult(
            status="experimental_result",
            message="Experimental model ranking generated for educational research only.",
            disclaimer=EDUCATIONAL_DISCLAIMER,
            normalized_symptoms=normalized,
            known_symptoms=known,
            unknown_symptoms=unknown,
            emergency_symptoms_detected=[],
            candidates=candidates,
            uncertainty_note=(
                "Experimental scores reflect pattern similarity on a synthetic benchmark, "
                "not clinical probabilities or a medical diagnosis."
            ),
            explanation=explanation,
            model_version=self.bundle.model_version,
            model_name=self.bundle.model_name,
            dataset_fingerprint=self.bundle.dataset_fingerprint,
        )
