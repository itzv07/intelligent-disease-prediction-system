# System Architecture — Intelligent Disease Prediction System

## 1. High-Level Architecture

The system is cleanly separated into two boundaries:
1. **Offline Research & Training Pipeline (`src/`, `notebooks/`, `models/`, `reports/`)**: Inspects raw data, performs leak-free pattern-grouped splitting, trains and compares 6 scikit-learn classifiers, computes SHAP explanations, and exports a verified Joblib pipeline bundle + SQLite metadata record.
2. **Online Serving Stack (`backend/`, `frontend/`)**: Loads the verified model artifact at startup, enforces safety guardrails (input validation, emergency red-flag check, abstention), serves experimental predictions via FastAPI, and renders an educational React + TypeScript UI.

```mermaid
flowchart LR
    subgraph Offline["Offline ML Research & Training Pipeline"]
        RAW["Data/*.csv (Read-Only)"] --> LOAD["load_dataset.py & validate_dataset.py"]
        LOAD --> SPLIT["Pattern-Grouped Stratified Split (Train / Val / Test)"]
        SPLIT --> ENC["symptom_encoder.py (MultiLabelBinarizer fit on Train ONLY)"]
        ENC --> TRAIN["train.py (6 Scikit-Learn Models)"]
        TRAIN --> EVAL["evaluate.py (Val Selection + Untouched Test Eval)"]
        EVAL --> SHAP["shap_explainer.py (Global & Local Attribution)"]
        TRAIN --> ART["artifacts.py -> models/*.joblib + SHA-256"]
        EVAL --> DB[(SQLite: ModelRun & Eval Metadata ONLY)]
    end

    subgraph Online["Online Web Application (Stateless Inference)"]
        UI["React + TS + Vite + Tailwind (6 Pages)"] -->|HTTPS/JSON| API["FastAPI (/health, /symptoms, /predict, /model-info)"]
        API --> GUARD["Safety Guardrail: Schema + Emergency Check + Abstention"]
        GUARD -->|Valid & Non-Emergency| PRED["predictor.py (Joblib Bundle + SHAP)"]
        API -->|Read Metadata| DB
    end
```

## 2. Online Request Data Flow (`POST /api/v1/predict`)

```mermaid
sequenceDiagram
    participant User
    participant ReactUI as React Frontend
    participant FastAPI as FastAPI Router
    participant Guard as Safety & Input Guardrail
    participant Predictor as Inference Engine
    participant SHAP as SHAP Explainer

    User->>ReactUI: Selects symptoms & clicks Analyze
    ReactUI->>FastAPI: POST /api/v1/predict {symptoms: [...]}
    FastAPI->>Guard: Validate Pydantic schema (non-empty list, max length)
    Guard->>Guard: Canonicalize strings & detect unknown symptoms
    alt Contains Emergency Red-Flag Symptom
        Guard-->>FastAPI: status = "emergency_notice" (NO classification)
        FastAPI-->>ReactUI: Immediate emergency-care instruction
    else Insufficient Known Symptoms or Low Confidence (Abstention)
        Guard->>Predictor: Transform & score
        Predictor-->>FastAPI: status = "abstained" ("unable to provide a reliable model result")
        FastAPI-->>ReactUI: Abstention notice + uncertainty explanation
    else Valid Non-Emergency Prediction
        Predictor->>SHAP: Compute per-prediction feature contributions
        Predictor-->>FastAPI: status = "experimental_result", candidates, scores, shap_values
        FastAPI-->>ReactUI: Experimental results + disclaimer + technical explanation
    end
```

## 3. Technology Stack Rationale

| Layer | Technology | Why It Is Used |
| :--- | :--- | :--- |
| **ML & Data** | Python 3.11, Pandas, NumPy, Scikit-learn, Joblib | Standard, reproducible tabular ML ecosystem; classical models are interpretable and appropriate for 304 unique binary patterns. |
| **Explainability** | SHAP | Quantifies global and per-prediction feature contributions without claiming clinical causality. |
| **Visualization** | Matplotlib, Seaborn, Plotly | Publication-quality static EDA/evaluation charts (`reports/figures/`) and interactive notebook exploration. |
| **Backend API** | FastAPI, Pydantic, Uvicorn | Fast async-ready Python API with automatic OpenAPI docs and strict request/response schema validation. |
| **Metadata DB** | SQLite + SQLAlchemy | Lightweight embedded storage strictly for offline model run metadata and evaluation metrics (no patient PII). |
| **Frontend** | React, TypeScript, Vite, Tailwind CSS, Recharts, Lucide React | Type-safe component architecture, fast dev/build tooling, responsive utility styling, accessible UI icons and charts. |
| **Quality & Ops** | Pytest, HTTPX, Vitest, React Testing Library, Ruff, MyPy, Docker | Automated unit/integration testing, linting, static typing, and reproducible containerization. |

## 4. Security, Privacy & Safety Boundaries

- **No Symptom Logging**: FastAPI middleware scrubs request bodies from access/error logs; symptom selections are processed in-memory only and never persisted to SQLite.
- **No Internal Path Exposure**: `/api/v1/model-info` exposes model version, dataset fingerprint, vocabulary size, and benchmark metrics—never local filesystem paths.
- **Artifact Integrity**: `artifacts.py` writes a SHA-256 checksum manifest alongside each `.joblib` bundle and verifies the checksum before `joblib.load()` executes.
- **CORS Restriction**: Allowed origins default exclusively to the local Vite frontend (`http://localhost:5173`).
