# Project Tasks Tracker

## Phase 1 — Inspect Workspace and Dataset
- [x] Inspect workspace directory and toolchain availability
- [x] Inspect all 4 CSV files in `Data/` (shapes, columns, nulls, duplicates, vocabulary, cross-file consistency)
- [x] Identify leakage risk (4,616/4,920 duplicate rows; 304 unique patterns) and medical safety risk in `symptom_precaution.csv`
- [x] Produce Phase 1 implementation plan and obtain user approval

## Phase 2 — Create Architecture and Documentation
- [x] Create `PROJECT_SPEC.md`
- [x] Create `ARCHITECTURE.md`
- [x] Create `IMPLEMENTATION_PLAN.md`
- [x] Create `DATA_DICTIONARY.md`
- [x] Create `MODEL_CARD.md`
- [x] Create `README.md`
- [x] Create `TASKS.md`
- [x] Create `.gitignore`, `requirements.txt`, `.env.example`
- [x] Verify Phase 2 documentation & environment readiness

## Phase 3 — Exploratory Data Analysis
- [x] Create `src/config.py` and `src/data/inspect_dataset.py`
- [x] Create `notebooks/01_exploratory_data_analysis.ipynb`
- [x] Generate 6 EDA charts in `reports/figures/` and `reports/dataset_inspection.md`

## Phase 4 — Data Preprocessing
- [x] Implement `src/data/load_dataset.py` and `src/data/validate_dataset.py`
- [x] Implement `src/features/symptom_encoder.py` and `src/features/build_features.py`
- [x] Add unit tests for normalization, encoding, and leak-free splitting

## Phase 5 — Baseline Model Training
- [x] Implement `src/models/train.py` for 6 scikit-learn classifiers
- [x] Train and compare models on validation set only

## Phase 6 — Model Evaluation & Calibration
- [x] Implement `src/models/evaluate.py`
- [x] Generate `reports/model_comparison.csv`, `classification_report.csv`, `confusion_matrix.png`, `model_comparison.png`, `evaluation_summary.md`

## Phase 7 — Explainability & Model Artifacts
- [x] Implement `src/explainability/shap_explainer.py`
- [x] Implement `src/models/artifacts.py` (Joblib bundle + SHA-256 manifest)

## Phase 8 — Prediction Engine
- [x] Implement `src/inference/predictor.py` (validation, emergency guardrail, abstention, candidate outputs)

## Phase 9 — FastAPI Backend
- [x] Implement `backend/app/*` endpoints (`/health`, `/api/v1/symptoms`, `/api/v1/predict`, `/api/v1/model-info`)
- [x] Add SQLite + SQLAlchemy metadata storage

## Phase 10 — React Frontend
- [x] Scaffold Vite + React + TypeScript + Tailwind CSS app in `frontend/`
- [x] Build 6 pages with disclaimer, searchable symptom selector, and Recharts visualizations

## Phase 11 — Integration
- [x] Connect frontend API client to FastAPI backend and verify all user flows

## Phase 12 — Automated Tests & Static Checks
- [x] Run full Pytest + HTTPX suite, Vitest + React Testing Library suite, Ruff, and MyPy

## Phase 13 — Dockerization
- [x] Create `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml`, `.dockerignore`

## Phase 14 — Final Review & Documentation
- [x] Finalize `README.md`, `MODEL_CARD.md`, and interview walkthrough
