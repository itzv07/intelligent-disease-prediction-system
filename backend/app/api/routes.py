"""Versioned REST API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.app.core.config import get_settings
from backend.app.schemas.prediction import (
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    SymptomsResponse,
)
from backend.app.services.prediction_service import PredictionService
from src.inference.predictor import EDUCATIONAL_DISCLAIMER

router = APIRouter()


def _get_service(request: Request) -> PredictionService:
    service: PredictionService = request.app.state.prediction_service
    return service


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(request: Request) -> HealthResponse:
    """Return service health and loaded model status."""
    settings = get_settings()
    service: PredictionService | None = getattr(request.app.state, "prediction_service", None)
    return HealthResponse(
        status="ok" if service is not None else "degraded",
        model_loaded=service is not None,
        model_version=service.engine.bundle.model_version if service is not None else None,
        app_env=settings.app_env,
        disclaimer=EDUCATIONAL_DISCLAIMER,
    )


@router.get("/api/v1/symptoms", response_model=SymptomsResponse, tags=["Prediction"])
def get_symptoms(request: Request) -> SymptomsResponse:
    """Return the supported symptom vocabulary and red-flag indicators."""
    return _get_service(request).list_symptoms()


@router.post("/api/v1/predict", response_model=PredictResponse, tags=["Prediction"])
def predict_symptoms(payload: PredictRequest, request: Request) -> PredictResponse:
    """Run guarded experimental classification on user-selected symptoms."""
    return _get_service(request).predict(symptoms=payload.symptoms, top_k=payload.top_k)


@router.get("/api/v1/model-info", response_model=ModelInfoResponse, tags=["Metadata"])
def get_model_info(request: Request) -> ModelInfoResponse:
    """Return non-sensitive model provenance, benchmark metrics, and global SHAP."""
    return _get_service(request).get_model_info()
