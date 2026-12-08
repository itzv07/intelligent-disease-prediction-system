"""Dataset schema, conflict, and quality validation checks."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.data.load_dataset import extract_canonical_records


@dataclass(frozen=True)
class ValidationReport:
    """Structured validation outcome for a loaded symptom-disease dataset."""

    total_rows: int
    unique_patterns: int
    exact_duplicate_rows: int
    conflicting_patterns: int
    n_classes: int
    n_symptoms: int
    empty_target_rows: int
    empty_symptom_rows: int
    warnings: list[str]

    @property
    def is_valid(self) -> bool:
        """Return True when no fatal structural errors exist."""
        return self.empty_target_rows == 0 and self.empty_symptom_rows == 0


def validate_dataset(
    df: pd.DataFrame,
    target_column: str,
    symptom_columns: list[str],
    fail_on_conflict: bool = False,
) -> ValidationReport:
    """Validate dataset integrity, empty rows, duplicates, and label conflicts."""
    if df.empty:
        raise ValueError("Loaded dataset is empty.")

    records = extract_canonical_records(df, target_column, symptom_columns)
    empty_target_rows = int((records["disease"] == "").sum())
    empty_symptom_rows = int((records["n_symptoms"] == 0).sum())
    exact_duplicate_rows = int(df.duplicated().sum())

    unique_pairs = records.drop_duplicates(subset=["disease", "pattern_key"])
    diseases_per_pattern = records.groupby("pattern_key")["disease"].nunique()
    conflicting_patterns = int((diseases_per_pattern > 1).sum())

    vocab = {sym for syms in records["symptoms"] for sym in syms}
    warnings: list[str] = []

    if exact_duplicate_rows > 0:
        warnings.append(
            f"Found {exact_duplicate_rows} exact duplicate rows out of {len(df)} "
            f"({len(unique_pairs)} unique patterns)."
        )
    if conflicting_patterns > 0:
        msg = (
            f"Found {conflicting_patterns} symptom patterns mapped to multiple diseases."
        )
        if fail_on_conflict:
            raise ValueError(msg)
        warnings.append(msg)

    raw_labels = df[target_column].dropna().astype(str).unique()
    whitespace_labels = [lbl for lbl in raw_labels if lbl != lbl.strip()]
    if whitespace_labels:
        warnings.append(
            f"Detected trailing/leading whitespace in {len(whitespace_labels)} target labels."
        )

    report = ValidationReport(
        total_rows=int(len(df)),
        unique_patterns=int(len(unique_pairs)),
        exact_duplicate_rows=exact_duplicate_rows,
        conflicting_patterns=conflicting_patterns,
        n_classes=int(records["disease"].nunique()),
        n_symptoms=len(vocab),
        empty_target_rows=empty_target_rows,
        empty_symptom_rows=empty_symptom_rows,
        warnings=warnings,
    )

    if not report.is_valid:
        raise ValueError(
            f"Dataset validation failed: empty_target_rows={empty_target_rows}, "
            f"empty_symptom_rows={empty_symptom_rows}."
        )
    return report
