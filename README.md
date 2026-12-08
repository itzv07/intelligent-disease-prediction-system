# Intelligent Disease Prediction System (Educational ML Research Prototype)

> **Important Medical Safety Disclaimer**
> This application is strictly an **educational and machine learning research prototype**. It is **not** a medical device and **cannot** diagnose, confirm, rule out, or treat any disease. Public Kaggle benchmark data is **not clinically validated**. Never prescribe medications or use this system for real patient care. If emergency symptoms are entered, the system suppresses model output and instructs seeking immediate professional emergency medical help.

---

## Project Overview

An end-to-end machine learning engineering project built to demonstrate reproducible data auditing, leak-free preprocessing, classical multi-class classification, SHAP explainability, safety-first inference guardrails, FastAPI serving, and a responsive React + TypeScript frontend.

## Key Features

- **Automated Dataset Auditing**: Inspects all 4 Kaggle CSVs without modifying raw files and generates [reports/dataset_inspection.md](reports/dataset_inspection.md).
- **Leak-Free Pattern-Grouped Splitting**: Detects **4,616 exact duplicate rows out of 4,920 (93.82%)** and splits on the **304 unique `(Disease, symptom_pattern)` pairs** (`182 train / 61 val / 61 test`) with `SymptomEncoder` (`MultiLabelBinarizer`) fitted strictly on the training split.
- **6 Classical ML Models**: Trains and compares Logistic Regression, Decision Tree, Random Forest, Extra Trees, Support Vector Machine, and Bernoulli Naive Bayes on validation metrics (`macro_f1`, `min_class_recall`, `log_loss`, `brier_score`), leaving the test split untouched until final evaluation.
- **SHAP Explainability**: Computes global feature importance and per-prediction feature contributions framed strictly as mathematical model behavior, never medical causation.
- **Verified Model Artifacts**: Bundles preprocessing, vocabulary, estimator, labels, dataset SHA-256 fingerprint, metrics, and package versions via Joblib with SHA-256 manifest verification before loading.
- **Safety & Privacy Guardrails**: Normalizes inputs, reports unknown symptoms, abstains on sparse/low-evidence inputs (`"unable to provide a reliable model result"`), withholds predictions on emergency red-flag symptoms, and stores zero patient health data (SQLite stores only model run metadata).

## Architecture

```mermaid
flowchart LR
    RAW["Data/*.csv (Read-Only)"] --> PREP["Leak-Free Split & MultiLabelBinarizer (Train Only)"]
    PREP --> TRAIN["6 Scikit-Learn Models -> Validation Selection"]
    TRAIN --> ART["models/*.joblib + SHA-256 Manifest + SHAP"]
    ART --> API["FastAPI (/health, /api/v1/symptoms, /predict, /model-info)"]
    API --> UI["React + TypeScript + Tailwind UI (6 Pages)"]
    TRAIN --> DB[(SQLite: ModelRunMetadata ONLY)]
```

See [ARCHITECTURE.md](ARCHITECTURE.md), [PROJECT_SPEC.md](PROJECT_SPEC.md), [DATA_DICTIONARY.md](DATA_DICTIONARY.md), and [MODEL_CARD.md](MODEL_CARD.md) for full details.

## Tech Stack

- **ML & Data**: Python 3.11+, Pandas, NumPy, Scikit-learn, SHAP, Matplotlib, Seaborn, Plotly, Joblib
- **Backend**: FastAPI, Pydantic, Uvicorn, SQLite, SQLAlchemy
- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS v4, Recharts, Lucide React
- **Testing & Ops**: Pytest, HTTPX, Vitest, React Testing Library, Ruff, MyPy, Docker, Docker Compose

## Dataset Source & Limitations

- **Source**: Kaggle — *Disease Symptom Description Dataset* (`Data/dataset.csv`, `Data/Symptom-severity.csv`, `Data/symptom_Description.csv`, `Data/symptom_precaution.csv`).
- **Critical Limitations**:
  - `Data/dataset.csv` has 4,920 rows across 41 diseases (120/class), but 93.82% are exact duplicates of 304 synthetic leave-one-out symptom patterns.
  - High benchmark scores reflect template separation on synthetic data, **not** real-world clinical diagnostic accuracy.
  - `Data/symptom_precaution.csv` contains unvalidated medication/treatment directives and is excluded from API/UI outputs.

## Installation & Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Place the unmodified Kaggle CSVs in `Data/` (or configure `DATA_RAW_DIR` in `.env`).

## Model Training & Evaluation

```powershell
# 1. Automated dataset inspection report
.\.venv\Scripts\python.exe -m src.data.inspect_dataset

# 2. Train & compare 6 models on validation split only
.\.venv\Scripts\python.exe -m src.models.train

# 3. Generate evaluation reports & plots in reports/
.\.venv\Scripts\python.exe -m src.models.evaluate

# 4. Build SHA-256 verified Joblib bundle & global SHAP plot
.\.venv\Scripts\python.exe -m src.models.artifacts
```

Observed Phase 6 results (`Random Forest` selected on validation):
- **Validation**: Accuracy `1.0000`, Macro F1 `1.0000`, Log-Loss `0.3001`, Brier `0.0916`
- **Untouched Test (61 patterns)**: Accuracy `1.0000`, Macro F1 `1.0000`, Log-Loss `0.2593`, Brier `0.0729`

## Running Locally (Backend & Frontend)

```powershell
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000)
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React Frontend (http://localhost:5173)
Set-Location frontend
npm install
npm run dev
```

### Example API Request

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/predict" `
  -ContentType "application/json" `
  -Body '{"symptoms": ["itching", "skin_rash", "nodal_skin_eruptions"], "top_k": 3}'
```

## Docker Usage

```powershell
docker compose up --build
```

## Testing & Code Quality

```powershell
# Python unit & API integration tests + linting + type checking
.\.venv\Scripts\pytest.exe
.\.venv\Scripts\ruff.exe check src backend tests
.\.venv\Scripts\mypy.exe src backend

# Frontend tests & production build
Set-Location frontend
npm test
npm run build
```

## Future Improvements

- Evaluate on clinically curated, non-synthetic multi-symptom benchmarks with real-world noise and missingness.
- Explore calibrated probability bands and formal out-of-distribution detectors on larger multi-center datasets.
- Add CI/CD GitHub Actions workflows for automated `pytest`, `ruff`, `mypy`, and `vitest` checks.
