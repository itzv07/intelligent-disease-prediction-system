# Model Card — Symptom-to-Disease Research Classifier

> **Status**: Populated with actual Phase 6 execution results (`RandomForestClassifier` selected on validation). Benchmark metrics reflect synthetic Kaggle templates, **not** clinical accuracy.

---

## 1. Model Overview

- **Model Purpose**: Educational and machine learning research prototype demonstrating multi-class tabular classification (41 classes) from binary symptom presence vectors.
- **Intended Users**: ML students, engineers, and technical interviewers reviewing end-to-end ML system design.
- **Out-of-Scope / Prohibited Uses**: Clinical diagnosis, medical triage, patient care, ruling out conditions, or prescribing treatments.

## 2. Training Data & Known Dataset Limitations

- **Source**: Public Kaggle *Disease Symptom Description Dataset* (`Data/dataset.csv`).
- **Observed Structure**:
  - 4,920 total rows across 41 diseases (120 rows per disease), **but 4,616 rows (93.82%) are exact duplicates**, leaving only **304 unique symptom patterns** (5–10 patterns per disease).
  - Patterns appear synthetically derived from per-disease symptom templates and leave-one-out subsets.
  - **Consequence**: High benchmark scores on this dataset reflect separation of synthetic templates, **not** real-world clinical generalization.
- **Splitting Protocol**: Pattern-grouped / deduplicated stratified split (Train / Validation / Untouched Test) so no identical symptom pattern spans multiple splits.

## 3. Candidate Models Evaluated (Phase 5–6)

1. `LogisticRegression`
2. `DecisionTreeClassifier`
3. `RandomForestClassifier`
4. `ExtraTreesClassifier`
5. `SVC` (with probability calibration)
6. `BernoulliNB`

Selection is based exclusively on **validation** performance (macro F1, worst-class recall, log-loss / Brier calibration, train-val generalization gap). The untouched test set is evaluated **once** after model selection.

## 4. Evaluation Metrics (Observed Phase 6 Execution — `Random Forest`)

| Metric | Validation Score | Untouched Test Score | Notes |
| :--- | :--- | :--- | :--- |
| Accuracy | 1.0000 | 1.0000 | Insufficient alone; reported alongside macro/per-class metrics |
| Macro Precision / Recall / F1 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | Equal weight across all 41 classes |
| Weighted Precision / Recall / F1 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | Weighted by class support |
| Calibration (Log-loss / Brier) | 0.3001 / 0.0916 | 0.2593 / 0.0729 | Model scores are experimental rankings, **not** clinical probabilities |

## 5. Explainability & Guardrails

- **SHAP Explanations**: Global and per-prediction SHAP values describe *which binary features shifted the classifier's output*, **not** biological or medical causation.
- **Abstention & Emergency Guardrails**:
  - Inputs with emergency red-flag symptoms suppress classification and instruct immediate emergency medical care.
  - Empty, unknown-only, or low-evidence inputs return `"unable to provide a reliable model result"`.
