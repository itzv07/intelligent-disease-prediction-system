"""Service layer bridging PredictionEngine, model metadata, and SQLite."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.db.models import ModelRunMetadata
from backend.app.schemas.prediction import (
    ModelInfoResponse,
    PredictResponse,
    SymptomItem,
    SymptomsResponse,
)
from src.config import CONFIG
from src.inference.predictor import EDUCATIONAL_DISCLAIMER, PredictionEngine


def format_symptom_label(symptom_id: str) -> str:
    """Convert canonical snake_case symptom token into a human-readable label."""
    return symptom_id.replace("_", " ").title()


class PredictionService:
    """Manages verified PredictionEngine lifecycle and non-sensitive metadata."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self._engine = PredictionEngine.from_models_dir(models_dir=models_dir)

    @property
    def engine(self) -> PredictionEngine:
        """Return loaded PredictionEngine."""
        return self._engine

    def sync_metadata_to_db(self, db: Session) -> None:
        """Persist non-sensitive model run metadata if not already recorded."""
        bundle = self._engine.bundle
        existing = db.execute(
            select(ModelRunMetadata).where(
                ModelRunMetadata.model_version == bundle.model_version,
                ModelRunMetadata.dataset_fingerprint == bundle.dataset_fingerprint,
                ModelRunMetadata.trained_at_utc == bundle.trained_at_utc,
            )
        ).scalar_one_or_none()
        if existing is not None:
            return

        val_m = bundle.evaluation_metrics.get("validation", {})
        test_m = bundle.evaluation_metrics.get("test", {})
        record = ModelRunMetadata(
            model_version=bundle.model_version,
            model_name=bundle.model_name,
            dataset_fingerprint=bundle.dataset_fingerprint,
            trained_at_utc=bundle.trained_at_utc,
            n_classes=len(bundle.class_labels),
            vocabulary_size=len(bundle.symptom_vocabulary),
            val_accuracy=float(val_m.get("accuracy", 0.0)),
            val_macro_f1=float(val_m.get("macro_f1", 0.0)),
            test_accuracy=float(test_m.get("accuracy", 0.0)),
            test_macro_f1=float(test_m.get("macro_f1", 0.0)),
        )
        db.add(record)
        db.commit()

    def list_symptoms(self) -> SymptomsResponse:
        """Return all supported canonical symptoms for the assessment UI."""
        items = [
            SymptomItem(
                id=sym,
                label=format_symptom_label(sym),
                is_emergency_red_flag=sym in CONFIG.emergency_red_flag_symptoms,
            )
            for sym in self._engine.list_vocabulary()
        ]
        return SymptomsResponse(
            total=len(items),
            symptoms=items,
            disclaimer=EDUCATIONAL_DISCLAIMER,
        )

    def predict(self, symptoms: list[str], top_k: int = 5) -> PredictResponse:
        """Run guarded inference without logging or storing raw symptom inputs."""
        result = self._engine.predict(raw_symptoms=symptoms, top_k=top_k)
        return PredictResponse(**result.to_dict())

    def get_model_info(self) -> ModelInfoResponse:
        """Return non-sensitive model provenance, metrics, and global SHAP importance."""
        bundle = self._engine.bundle
        return ModelInfoResponse(
            model_version=bundle.model_version,
            model_name=bundle.model_name,
            n_classes=len(bundle.class_labels),
            vocabulary_size=len(bundle.symptom_vocabulary),
            dataset_fingerprint=bundle.dataset_fingerprint,
            trained_at_utc=bundle.trained_at_utc,
            evaluation_metrics=bundle.evaluation_metrics,
            package_versions=bundle.package_versions,
            global_shap_importance=bundle.global_shap_importance,
            limitations_notice=(
                "Trained on a deduplicated public Kaggle benchmark (304 unique synthetic "
                "symptom patterns across 41 classes). High benchmark scores reflect "
                "template separation, not clinical validity."
            ),
            disclaimer=EDUCATIONAL_DISCLAIMER,
        )
