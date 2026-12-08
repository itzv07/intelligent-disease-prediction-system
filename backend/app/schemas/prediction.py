"""Pydantic contracts for symptom lookup, prediction, model info, and errors."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool
    model_version: str | None = None
    app_env: str
    disclaimer: str


class SymptomItem(BaseModel):
    """Single canonical symptom entry for UI selection."""

    id: str
    label: str
    is_emergency_red_flag: bool


class SymptomsResponse(BaseModel):
    """Supported model symptom vocabulary response."""

    total: int
    symptoms: list[SymptomItem]
    disclaimer: str


class PredictRequest(BaseModel):
    """Prediction request payload."""

    symptoms: list[str] = Field(
        ...,
        min_length=1,
        max_length=30,
        description="List of selected symptom identifiers (1 to 30 items).",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of experimental candidate classes to return.",
    )


class CandidateOutputSchema(BaseModel):
    """Experimental candidate class output."""

    disease_label: str
    experimental_score: float


class FeatureContributionSchema(BaseModel):
    """Per-prediction SHAP feature contribution."""

    symptom: str
    is_present: bool
    shap_value: float


class ExplanationSchema(BaseModel):
    """Technical model-behavior explanation (not medical causation)."""

    target_class: str
    contributions: list[FeatureContributionSchema]
    disclaimer: str


class PredictResponse(BaseModel):
    """Guarded experimental prediction response."""

    status: Literal["experimental_result", "abstained", "emergency_notice"]
    message: str
    disclaimer: str
    normalized_symptoms: list[str]
    known_symptoms: list[str]
    unknown_symptoms: list[str]
    emergency_symptoms_detected: list[str]
    candidates: list[CandidateOutputSchema]
    uncertainty_note: str
    explanation: ExplanationSchema | None = None
    model_version: str
    model_name: str
    dataset_fingerprint: str


class ModelInfoResponse(BaseModel):
    """Non-sensitive model provenance, metrics, and global SHAP importance."""

    model_version: str
    model_name: str
    n_classes: int
    vocabulary_size: int
    dataset_fingerprint: str
    trained_at_utc: str
    evaluation_metrics: dict[str, Any]
    package_versions: dict[str, str]
    global_shap_importance: list[dict[str, float | str]]
    limitations_notice: str
    disclaimer: str


class ErrorResponse(BaseModel):
    """Structured API error response."""

    code: str
    detail: str
    disclaimer: str
