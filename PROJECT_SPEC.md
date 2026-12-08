# Project Specification — Intelligent Disease Prediction System

> **Medical Safety & Educational Disclaimer**
> This project is an **educational and machine learning research prototype**. It is **not** a medical device, clinical decision support tool, or diagnostic system. Public Kaggle benchmark datasets are **not clinically validated**. The application must never diagnose, confirm, rule out, or treat any disease, never prescribe medications or dosages, and never collect or store personal patient health data.

---

## 1. Project Objective

Build a reproducible, end-to-end machine learning research application that accepts user-selected symptoms, validates and canonicalizes them into binary model features, runs classical scikit-learn classification models trained on a public symptom-disease dataset, compares algorithms using honest leak-free validation, explains model behavior with SHAP, and serves experimental results via a FastAPI backend and React + TypeScript frontend.

## 2. Target Audience & Learning Goals

- Designed for a beginner-to-intermediate AI/ML engineer to understand, explain, and defend in a technical interview:
  - Data quality auditing & cross-file consistency checks
  - Why duplicate rows (`4,616 / 4,920` in `Data/dataset.csv`) cause catastrophic train/test leakage if split naively
  - Fitting preprocessing (`MultiLabelBinarizer`) strictly on training splits
  - Multi-class evaluation beyond accuracy (macro/weighted precision, recall, F1, confusion matrices, probability calibration)
  - Explaining model feature attribution (SHAP) vs. clinical causation
  - Safe ML inference (input validation, out-of-distribution/low-evidence abstention, emergency symptom guardrails)
  - Full-stack ML serving (FastAPI + Pydantic + SQLite metadata + React + TypeScript + Docker)

## 3. Functional Requirements

1. **Dataset Management (`src/data/`)**:
   - Keep raw CSVs in `Data/` completely unmodified.
   - Configurable data loader supporting `DATA_RAW_DIR` (`Data` default, `data/raw` fallback).
   - Automated dataset inspection report (`reports/dataset_inspection.md`).
2. **Exploratory Data Analysis (`notebooks/01_exploratory_data_analysis.ipynb`)**:
   - Inspect dimensions, nulls, exact duplicates, unique symptom patterns, class balance, symptom frequency, and cross-file mismatches.
   - Export 6 figures to `reports/figures/`.
3. **Preprocessing (`src/features/`)**:
   - Canonicalize symptom strings (strip whitespace, lowercase, normalize internal spaces/underscores).
   - Deduplicate exact patterns / perform pattern-grouped stratified splitting so no identical symptom pattern spans train, validation, and test sets.
   - Fit `MultiLabelBinarizer` **only** on the training split.
4. **Model Training & Comparison (`src/models/`)**:
   - Train 6 classical scikit-learn models: `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `ExtraTreesClassifier`, `SVC`, `BernoulliNB`.
   - Select candidate model on **validation** metrics only (macro F1, worst-class recall, calibration/log-loss, overfitting gap), never on test results.
   - Generate evaluation reports and plots in `reports/`.
5. **Explainability & Artifacts (`src/explainability/`, `src/models/artifacts.py`)**:
   - Global and local SHAP explanations framed strictly as model behavior.
   - Bundle complete pipeline (encoder, vocabulary, estimator, labels, config, dataset SHA-256 fingerprint, timestamp, metrics, package versions) with Joblib + SHA-256 integrity manifest under `models/`.
6. **Prediction Engine (`src/inference/predictor.py`)**:
   - Input validation, normalization, unknown-symptom reporting, empty/insufficient-input handling.
   - Emergency red-flag symptom guardrail: withholds model predictions and instructs immediate emergency care.
   - Validation-calibrated abstention when evidence is insufficient (`"unable to provide a reliable model result"`).
7. **FastAPI Backend (`backend/app/`)**:
   - Endpoints: `GET /health`, `GET /api/v1/symptoms`, `POST /api/v1/predict`, `GET /api/v1/model-info`.
   - SQLite + SQLAlchemy for **model run and evaluation metadata only** (zero patient histories or logged symptom inputs).
   - Restricted CORS (`http://localhost:5173`), no debug mode in production, no internal paths exposed.
8. **React Frontend (`frontend/`)**:
   - 6 pages: Landing, Symptom Assessment, Review Selected Symptoms, Experimental Prediction Results, Model Information, About & Limitations.
   - Searchable symptom selection, chips, keyboard accessibility, responsive layout, visible educational disclaimer.

## 4. Non-Functional & Safety Requirements

- **Zero Clinical Claims**: Never state a disease is confirmed, diagnosed, or ruled out.
- **No Medication / Treatment Advice**: Exclude `Data/symptom_precaution.csv` from API/UI responses because it contains unvalidated medication/treatment recommendations (`"use antibiotics"`, `"acetaminophen"`, `"take radioactive iodine treatment"`, etc.).
- **Privacy by Design**: Do not collect PII or store user-entered symptoms in SQLite or server logs.
- **Reproducibility**: Fixed random seeds (`RANDOM_STATE=42`), dataset SHA-256 fingerprinting, pinned `requirements.txt`.

## 5. Non-Goals

- Real-world clinical diagnosis, triage, or patient care.
- Deep learning architectures (unjustified for a 304-pattern, 131-binary-feature tabular dataset).
- Scraping external medical websites or generating synthetic patient records presented as real clinical data.
