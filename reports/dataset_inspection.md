# Automated Dataset Inspection Report

> **Source Directory**: `Data/` (raw files remain unmodified)
> **Disclaimer**: Public Kaggle benchmark data is not clinically validated.

## 1. File Inventory & Integrity

| File | Rows | Columns | Size (bytes) | Total Nulls | Exact Duplicate Rows | SHA-256 (prefix) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `dataset.csv` | 4,920 | 18 | 632,202 | 46,992 | 4,616 | `ebbd391c4ba4...` |
| `Symptom-severity.csv` | 133 | 2 | 2,332 | 0 | 0 | `cb5a84b5ebde...` |
| `symptom_Description.csv` | 41 | 2 | 11,025 | 0 | 0 | `e0581662e815...` |
| `symptom_precaution.csv` | 41 | 5 | 3,488 | 2 | 0 | `493712947082...` |

## 2. Target & Feature Structure (`dataset.csv`)

- **Target Column**: `Disease` (41 unique classes; 120 raw rows per class = 4,920 total rows).
- **Symptom Columns**: `Symptom_1` to `Symptom_17` (17 positional slots).
- **Symptoms per Record**: min=3, max=17, mean=7.45.
- **Symptom Vocabulary**: 131 raw strings -> 131 stripped -> 131 canonical tokens.
- **Leading Whitespace Anomaly**: 130 of 131 raw strings have leading spaces.

## 3. Duplication, Leakage & Conflict Audit

- **Exact Duplicate Rows**: 4,616 of 4,920 (93.82%).
- **Unique `(Disease, symptom_set)` Patterns**: 304 (min 5, max 10 per disease).
- **Conflicting Patterns (same symptom set -> >1 disease)**: 0.
- **Leakage Implication**: Naive row-level splitting leaks identical patterns between train and test splits. Pattern-grouped / deduplicated splitting is mandatory for honest evaluation.

## 4. Cross-File Consistency & Safety Audit

- **Disease Label Mismatch (`dataset.csv` vs `symptom_Description.csv`)**: ['Dimorphic hemmorhoids(piles)'] vs ['Dimorphic hemorrhoids(piles)'].
- **Duplicate Symptoms in `Symptom-severity.csv`**: ['fluid_overload'] (conflicting weights).
- **Leaked Header Token in `Symptom-severity.csv`**: True.
- **Safety Exclusion**: `symptom_precaution.csv` contains unvalidated medication/treatment directives and is excluded from API/UI outputs.

## 5. Top 10 Most Frequent & 10 Least Frequent Symptoms (Raw Rows)

| Rank | Most Frequent Symptom | Row Count | Least Frequent Symptom | Row Count |
| ---: | :--- | ---: | :--- | ---: |
| 1 | `fatigue` | 1,932 | `foul_smell_of_urine` | 102 |
| 2 | `vomiting` | 1,914 | `blackheads` | 108 |
| 3 | `high_fever` | 1,362 | `dehydration` | 108 |
| 4 | `loss_of_appetite` | 1,152 | `dischromic_patches` | 108 |
| 5 | `nausea` | 1,146 | `extra_marital_contacts` | 108 |
| 6 | `headache` | 1,134 | `muscle_wasting` | 108 |
| 7 | `abdominal_pain` | 1,032 | `nodal_skin_eruptions` | 108 |
| 8 | `yellowish_skin` | 912 | `patches_in_throat` | 108 |
| 9 | `yellowing_of_eyes` | 816 | `pus_filled_pimples` | 108 |
| 10 | `chills` | 798 | `scurring` | 108 |
