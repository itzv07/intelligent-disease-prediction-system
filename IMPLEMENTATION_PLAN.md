# Implementation Plan — Intelligent Disease Prediction System

This document defines the 14-phase execution sequence, deliverables, and verification criteria for building the application from scratch.

## Phase Sequence Overview

| Phase | Name | Key Deliverables | Status |
| :---: | :--- | :--- | :--- |
| **1** | Workspace & Dataset Inspection | Read-only CSV audit, architecture & plan approval | **Completed** |
| **2** | Architecture & Documentation | `PROJECT_SPEC.md`, `ARCHITECTURE.md`, `IMPLEMENTATION_PLAN.md`, `DATA_DICTIONARY.md`, `MODEL_CARD.md`, `README.md`, `TASKS.md`, `.gitignore`, `requirements.txt`, `.env.example` | **In Progress** |
| **3** | Exploratory Data Analysis | `src/config.py`, `src/data/inspect_dataset.py`, `notebooks/01_exploratory_data_analysis.ipynb`, 6 charts in `reports/figures/`, `reports/dataset_inspection.md` | Pending |
| **4** | Data Preprocessing & Splitting | `src/data/load_dataset.py`, `validate_dataset.py`, `src/features/symptom_encoder.py`, `build_features.py`, unit tests | Pending |
| **5** | Baseline Model Training | `src/models/train.py` (6 scikit-learn classifiers, pattern-grouped split, validation-only comparison) | Pending |
| **6** | Model Evaluation & Calibration | `src/models/evaluate.py`, `reports/model_comparison.csv`, `classification_report.csv`, `confusion_matrix.png`, `model_comparison.png`, `evaluation_summary.md` | Pending |
| **7** | Explainability & Model Artifacts | `src/explainability/shap_explainer.py`, `src/models/artifacts.py`, verified `.joblib` bundle in `models/` | Pending |
| **8** | Prediction Engine & Guardrails | `src/inference/predictor.py` (normalization, unknown/empty handling, emergency guardrail, abstention) | Pending |
| **9** | FastAPI Backend & SQLite Metadata | `backend/app/*` (`/health`, `/api/v1/symptoms`, `/api/v1/predict`, `/api/v1/model-info`), SQLAlchemy metadata models | Pending |
| **10** | React + TypeScript Frontend | `frontend/*` (6 responsive pages, searchable symptom selector, Recharts, disclaimers) | Pending |
| **11** | Full-Stack Integration | Live API integration, error/loading/emergency/abstention UI flows | Pending |
| **12** | Automated Testing & Static Analysis | `pytest`, `httpx`, `vitest`, React Testing Library, `ruff`, `mypy` | Pending |
| **13** | Docker & Deployment Hardening | `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml`, `.dockerignore`, security checklist | Pending |
| **14** | Final Review & Documentation | Final `README.md` updates, end-to-end verification, interview walkthrough | Pending |

## Key Design Decisions Recorded from Phase 1

1. **Leak-Free Splitting Strategy**: Because `Data/dataset.csv` has 4,920 rows built from only 304 unique symptom patterns (repeated 6–90x each), Phase 4/5 will group by canonical symptom pattern (deduplicated stratified 60% train / 20% validation / 20% untouched test) so zero identical patterns appear across splits.
2. **Configurable Raw Data Directory**: `Data/` remains unmodified; `DATA_RAW_DIR=Data` is configurable via `.env`.
3. **Medical Safety Exclusions**: `Data/symptom_precaution.csv` contains unvalidated treatment/medication advice and will not be served by the backend or frontend.
4. **Static Non-Clinical Red-Flag Guardrail**: Emergency symptoms present in the dataset vocabulary (`chest_pain`, `breathlessness`, `coma`, `acute_liver_failure`, `stomach_bleeding`, `weakness_of_one_body_side`, `slurred_speech`, `altered_sensorium`, `blood_in_sputum`) trigger an immediate emergency-care notice and suppress classification output.
