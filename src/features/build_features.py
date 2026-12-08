"""Leak-free splitting and binary feature construction pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import CONFIG
from src.data.load_dataset import extract_canonical_records, load_raw_dataset
from src.data.validate_dataset import validate_dataset
from src.features.symptom_encoder import SymptomEncoder


@dataclass(frozen=True)
class FeatureSplits:
    """Complete train/validation/test feature arrays, labels, encoder, and provenance."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    encoder: SymptomEncoder
    classes: list[str]
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    metadata: dict[str, Any]


def split_deduplicated_patterns(
    records_df: pd.DataFrame,
    val_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deduplicate exact symptom patterns and perform stratified train/val/test splitting.

    Grouping by canonical pattern_key guarantees zero identical symptom patterns
    appear across train, validation, and test splits.
    """
    if val_size <= 0 or test_size <= 0 or (val_size + test_size) >= 1.0:
        raise ValueError("val_size and test_size must be positive and sum to < 1.0.")

    dedup = records_df.drop_duplicates(subset=["disease", "pattern_key"]).reset_index(drop=True)

    train_val_df, test_df = train_test_split(
        dedup,
        test_size=test_size,
        random_state=random_state,
        stratify=dedup["disease"],
    )

    val_ratio_within_remaining = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_ratio_within_remaining,
        random_state=random_state,
        stratify=train_val_df["disease"],
    )

    train_patterns = set(train_df["pattern_key"])
    val_patterns = set(val_df["pattern_key"])
    test_patterns = set(test_df["pattern_key"])

    if (train_patterns & val_patterns) or (train_patterns & test_patterns) or (
        val_patterns & test_patterns
    ):
        raise AssertionError("Pattern leakage detected across train/validation/test splits.")

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def build_feature_splits(
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    val_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int | None = None,
    save_metadata: bool = True,
) -> FeatureSplits:
    """Load, validate, split without leakage, and encode symptom features on train only."""
    seed = CONFIG.random_state if random_state is None else random_state
    bundle = load_raw_dataset(raw_dir=raw_dir)
    validation = validate_dataset(
        bundle.raw_df,
        target_column=bundle.target_column,
        symptom_columns=bundle.symptom_columns,
        fail_on_conflict=True,
    )
    records = extract_canonical_records(
        bundle.raw_df,
        target_column=bundle.target_column,
        symptom_columns=bundle.symptom_columns,
    )

    train_df, val_df, test_df = split_deduplicated_patterns(
        records,
        val_size=val_size,
        test_size=test_size,
        random_state=seed,
    )

    # Fit encoder strictly on training split to prevent vocabulary leakage
    encoder = SymptomEncoder()
    X_train = encoder.fit_transform(train_df["symptoms"].tolist())
    X_val, _, val_unknown = encoder.transform_with_report(val_df["symptoms"].tolist())
    X_test, _, test_unknown = encoder.transform_with_report(test_df["symptoms"].tolist())

    y_train = train_df["disease"].to_numpy()
    y_val = val_df["disease"].to_numpy()
    y_test = test_df["disease"].to_numpy()
    classes = sorted(set(y_train.tolist()))

    metadata: dict[str, Any] = {
        "dataset_file": bundle.dataset_path.name,
        "dataset_sha256": bundle.sha256,
        "raw_rows": validation.total_rows,
        "exact_duplicate_rows": validation.exact_duplicate_rows,
        "unique_patterns": validation.unique_patterns,
        "conflicting_patterns": validation.conflicting_patterns,
        "n_classes": len(classes),
        "train_vocabulary_size": len(encoder.vocabulary_),
        "split_sizes": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "unseen_symptoms_in_val": sorted({s for row in val_unknown for s in row}),
        "unseen_symptoms_in_test": sorted({s for row in test_unknown for s in row}),
        "random_state": seed,
        "split_strategy": "deduplicated_pattern_stratified",
    }

    if save_metadata:
        out_dir = processed_dir or CONFIG.processed_data_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "preprocessing_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

    return FeatureSplits(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        encoder=encoder,
        classes=classes,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        metadata=metadata,
    )
