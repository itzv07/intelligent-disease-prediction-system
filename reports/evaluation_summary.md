# Model Evaluation Summary

> **Clinical Disclaimer**: Metrics below reflect performance on a deduplicated public Kaggle benchmark (304 unique synthetic symptom patterns). They are **not** clinical accuracy or clinical probability estimates.

## 1. Validation Model Comparison (Test Set Untouched During Selection)

**Selection Outcome**: Selected 'Random Forest' based on validation macro F1=1.0000, min class recall=1.0000, log_loss=0.3001, and train-val gap=0.0000 (test set untouched).

| Model | Train Acc | Val Acc | Val Macro P | Val Macro R | Val Macro F1 | Val Weighted F1 | Val Log-Loss | Val Brier | Overfit Gap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3001 | 0.0916 | 0.0000 |
| Extra Trees | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3158 | 0.1115 | 0.0000 |
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.4054 | 0.1295 | 0.0000 |
| Naive Bayes | 0.9451 | 0.9180 | 0.8435 | 0.8780 | 0.8512 | 0.9000 | 0.2921 | 0.1223 | 0.0270 |
| Support Vector Machine | 0.7473 | 0.7213 | 0.6260 | 0.7195 | 0.6520 | 0.6470 | 1.8543 | 0.7315 | 0.0259 |
| Decision Tree | 1.0000 | 0.6885 | 0.5919 | 0.6220 | 0.5849 | 0.6686 | 11.2267 | 0.6230 | 0.3115 |

## 2. Final Untouched Test Set Results (`Random Forest`)

- **Test Samples**: 61 unique patterns across 41 classes
- **Test Accuracy**: 1.0000
- **Test Macro Precision / Recall / F1**: 1.0000 / 1.0000 / 1.0000
- **Test Weighted Precision / Recall / F1**: 1.0000 / 1.0000 / 1.0000
- **Test Min Class Recall**: 1.0000
- **Test Log-Loss / Multi-Class Brier**: 0.2593 / 0.0729

### Test Set Confused Pairs
- None (0 misclassifications on the 61-pattern untouched test split).

## 3. Metric Definitions & Why Accuracy Alone Is Insufficient

- **Accuracy**: Overall fraction of correct predictions. On 41 classes, accuracy can hide complete failure (0% recall) on minority or harder classes.
- **Macro Precision / Recall / F1**: Unweighted mean across all 41 diseases, treating every disease equally regardless of how many patterns it has.
- **Weighted Precision / Recall / F1**: Weighted by class support in the split.
- **Log-Loss & Multi-Class Brier Score**: Measure calibration/confidence quality of predicted probability distributions, penalizing overconfident errors.

## 4. Overfitting, Weak Recall & Dataset Limitations

- **Logistic Regression**: 0 validation classes with recall < 1.0 (sample confusions: None)
- **Decision Tree**: 18 validation classes with recall < 1.0 (sample confusions: (vertigo) Paroymsal  Positional Vertigo -> Hypertension (1), AIDS -> Gastroenteritis (1), Allergy -> Gastroenteritis (1), Arthritis -> Gastroenteritis (1), Bronchial Asthma -> Impetigo (1))
- **Random Forest**: 0 validation classes with recall < 1.0 (sample confusions: None)
- **Extra Trees**: 0 validation classes with recall < 1.0 (sample confusions: None)
- **Support Vector Machine**: 13 validation classes with recall < 1.0 (sample confusions: Bronchial Asthma -> Pneumonia (2), Hepatitis D -> Hepatitis E (2), Malaria -> Typhoid (2), Chicken pox -> Dengue (1), Chronic cholestasis -> Hepatitis B (1))
- **Naive Bayes**: 5 validation classes with recall < 1.0 (sample confusions: Acne -> Psoriasis (1), Fungal infection -> Psoriasis (1), Gastroenteritis -> (vertigo) Paroymsal  Positional Vertigo (1), Heart attack -> (vertigo) Paroymsal  Positional Vertigo (1), Paralysis (brain hemorrhage) -> (vertigo) Paroymsal  Positional Vertigo (1))

- **Overfitting Observation**: Single `Decision Tree` memorizes training patterns (train accuracy 1.0000 vs. lower validation accuracy), whereas ensembles (`Random Forest`, `Extra Trees`) and regularized `Logistic Regression` generalize across leave-one-out subsets.
- **Dataset Limitation**: Because the 304 unique patterns are largely leave-one-out subsets of 41 disease templates, `1.0000` test F1 reflects separation of synthetic templates, **not** real-world diagnostic reliability. Model probability scores must never be interpreted as clinical risk probabilities.
