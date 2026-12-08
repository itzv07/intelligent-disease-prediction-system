"""Centralized project configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(env_var: str, default_relative: str) -> Path:
    raw = os.getenv(env_var, default_relative)
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def resolve_raw_data_dir() -> Path:
    """Resolve the raw dataset directory, supporting Data/ or data/raw/."""
    configured = _resolve_path("DATA_RAW_DIR", "Data")
    if configured.exists():
        return configured
    fallback = PROJECT_ROOT / "data" / "raw"
    if fallback.exists():
        return fallback
    return configured


@dataclass(frozen=True)
class ProjectConfig:
    """Immutable configuration container for paths, seeds, and safety settings."""

    project_root: Path = PROJECT_ROOT
    raw_data_dir: Path = resolve_raw_data_dir()
    processed_data_dir: Path = _resolve_path("PROCESSED_DATA_DIR", "data/processed")
    models_dir: Path = _resolve_path("MODELS_DIR", "models")
    reports_dir: Path = _resolve_path("REPORTS_DIR", "reports")
    figures_dir: Path = _resolve_path("REPORTS_DIR", "reports") / "figures"
    random_state: int = int(os.getenv("RANDOM_STATE", "42"))
    target_column: str = os.getenv("TARGET_COLUMN", "Disease")

    # Static, transparently documented non-clinical red-flag vocabulary.
    # If any of these symptoms appear in an inference request, the predictor
    # withholds classification output and instructs immediate emergency care.
    emergency_red_flag_symptoms: frozenset[str] = frozenset(
        {
            "chest_pain",
            "breathlessness",
            "coma",
            "acute_liver_failure",
            "stomach_bleeding",
            "weakness_of_one_body_side",
            "slurred_speech",
            "altered_sensorium",
            "blood_in_sputum",
        }
    )


CONFIG = ProjectConfig()
