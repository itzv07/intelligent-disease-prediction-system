"""Configurable raw dataset loading and canonical record extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import CONFIG
from src.data.inspect_dataset import canonicalize_symptom, compute_sha256


@dataclass(frozen=True)
class DatasetBundle:
    """Loaded raw dataset alongside its provenance metadata."""

    raw_df: pd.DataFrame
    dataset_path: Path
    sha256: str
    target_column: str
    symptom_columns: list[str]


def load_raw_dataset(
    raw_dir: Path | None = None,
    filename: str = "dataset.csv",
    target_column: str | None = None,
) -> DatasetBundle:
    """Load the raw symptom-disease CSV without modifying it on disk."""
    data_dir = raw_dir or CONFIG.raw_data_dir
    dataset_path = data_dir / filename
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at {dataset_path}. "
            "Place the Kaggle CSV files in Data/ or configure DATA_RAW_DIR."
        )

    df = pd.read_csv(dataset_path)
    target_col = target_column or CONFIG.target_column
    if target_col not in df.columns:
        raise ValueError(f"Configured target column '{target_col}' not found in {list(df.columns)}")

    symptom_cols = [col for col in df.columns if col != target_col]
    if not symptom_cols:
        raise ValueError("Dataset must contain at least one symptom feature column.")

    return DatasetBundle(
        raw_df=df,
        dataset_path=dataset_path,
        sha256=compute_sha256(dataset_path),
        target_column=target_col,
        symptom_columns=symptom_cols,
    )


def extract_canonical_records(
    df: pd.DataFrame,
    target_column: str,
    symptom_columns: list[str],
) -> pd.DataFrame:
    """Convert positional symptom columns into canonical deduplicated symptom sets per row."""
    rows: list[dict[str, object]] = []
    for idx, row in df.iterrows():
        raw_target = row[target_column]
        disease = "" if pd.isna(raw_target) else str(raw_target).strip()

        canon_set: set[str] = set()
        for col in symptom_columns:
            val = row[col]
            if pd.notna(val):
                token = str(val).strip()
                if token:
                    canon_set.add(canonicalize_symptom(token))

        sorted_syms = tuple(sorted(canon_set))
        rows.append(
            {
                "row_index": int(idx) if isinstance(idx, (int, float)) else str(idx),
                "disease": disease,
                "symptoms": sorted_syms,
                "pattern_key": "|".join(sorted_syms),
                "n_symptoms": len(sorted_syms),
            }
        )

    return pd.DataFrame(rows)
