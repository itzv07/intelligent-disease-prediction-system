# Data Dictionary — Intelligent Disease Prediction System

All statistics below were observed directly from the unmodified CSV files in `Data/` during Phase 1 inspection.

---

## 1. `Data/dataset.csv`

- **Dimensions**: 4,920 rows × 18 columns (632,202 bytes)
- **Exact Duplicate Rows**: 4,616 (leaving **304 unique symptom-pattern rows**)
- **Conflicting Patterns** (same symptom set mapped to >1 disease): 0

| Column | Raw Type | Nulls | Description & Observed Anomalies |
| :--- | :--- | ---: | :--- |
| `Disease` | `str` | 0 | Target label (41 unique classes, 120 raw rows each; 5–10 unique patterns each). Contains trailing spaces on `'Diabetes '` and `'Hypertension '`, and raw dataset typos such as `'Osteoarthristis'`, `'Peptic ulcer diseae'`, `'Dimorphic hemmorhoids(piles)'`, `'(vertigo) Paroymsal  Positional Vertigo'`, and `'hepatitis A'`. |
| `Symptom_1` .. `Symptom_3` | `str` | 0 | Primary positional symptom slots (always populated). |
| `Symptom_4` .. `Symptom_17` | `str` | 348 to 4,848 | Additional positional symptom slots; `NaN` indicates no further symptoms recorded for that row (3 to 17 symptoms per row, mean 7.45, median 6.0). |

### Symptom String Anomalies in `dataset.csv`
- **131 unique stripped symptoms** (no duplicate symptoms within a single row).
- **130 of 131** raw symptom strings begin with a leading space (only `'itching'` does not).
- **3 symptoms** have internal spaces: `'dischromic _patches'`, `'foul_smell_of urine'`, `'spotting_ urination'`.
- Retained source typos: `'cold_hands_and_feets'`, `'swollen_extremeties'`, `'scurring'`, `'toxic_look_(typhos)'`.

---

## 2. `Data/Symptom-severity.csv`

- **Dimensions**: 133 rows × 2 columns (2,332 bytes), 0 nulls, 0 exact duplicate rows.

| Column | Raw Type | Nulls | Description & Observed Anomalies |
| :--- | :--- | ---: | :--- |
| `Symptom` | `str` | 0 | Symptom identifier. Contains **132 unique values** because `'fluid_overload'` appears twice (rows 47 and 119). Also contains a leaked target header `'prognosis'` (row 134) and `'foul_smell_ofurine'` (vs `'foul_smell_of urine'` in `dataset.csv`). |
| `weight` | `int64` | 0 | Unvalidated integer weight from `1` to `7`. Conflicting values for `'fluid_overload'` (`6` and `4`). **Not used as a clinical feature** in baseline models. |

---

## 3. `Data/symptom_Description.csv`

- **Dimensions**: 41 rows × 2 columns (11,025 bytes), 0 nulls, 0 exact duplicate rows.

| Column | Raw Type | Nulls | Description & Observed Anomalies |
| :--- | :--- | ---: | :--- |
| `Disease` | `str` | 0 | Disease name. Differs from `dataset.csv` on `'Diabetes'` / `'Hypertension'` (no trailing space) and spelling `'Dimorphic hemorrhoids(piles)'` (vs `'Dimorphic hemmorhoids(piles)'`). |
| `Description` | `str` | 0 | Short encyclopedia-style summary text. |

---

## 4. `Data/symptom_precaution.csv` (Excluded from UI/API)

- **Dimensions**: 41 rows × 5 columns (3,488 bytes), 0 exact duplicate rows.

| Column | Raw Type | Nulls | Description & Safety Note |
| :--- | :--- | ---: | :--- |
| `Disease` | `str` | 0 | Disease name (matches `dataset.csv` raw strings including trailing spaces and `'Dimorphic hemmorhoids(piles)'`). |
| `Precaution_1` .. `Precaution_4` | `str` | `Precaution_3`: 1 (`Allergy`), `Precaution_4`: 1 (`Heart attack`) | **Safety Audit**: Contains unvalidated medication/treatment directives (e.g., `"use antibiotics"`, `"acetaminophen"`, `"chew or swallow asprin"`, `"take radioactive iodine treatment"`). Excluded from application outputs to enforce medical safety rules. |

---

## 5. Canonical Normalization Policy

1. **Symptoms**: `.strip().lower()`, collapse `" _"` / `"_ "` to `"_"`, replace internal spaces with `"_"`.
2. **Targets**: `.strip()` with consistent canonical mapping across auxiliary CSVs when inspected.
3. **Engineered Features (Phase 4)**: Binary multi-hot vector (`0`/`1`) over the training-split symptom vocabulary using `MultiLabelBinarizer`.
