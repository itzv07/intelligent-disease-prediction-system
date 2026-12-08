"""Unit tests for Phase 4 data loading, validation, encoding, and splitting."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.load_dataset import extract_canonical_records, load_raw_dataset
from src.data.validate_dataset import validate_dataset
from src.features.build_features import build_feature_splits, split_deduplicated_patterns
from src.features.symptom_encoder import SymptomEncoder, normalize_symptom_list


def test_normalize_symptom_list_handles_spaces_casing_and_blanks() -> None:
    raw = [
        " Itching ",
        "dischromic _patches",
        "foul_smell_of urine",
        "spotting_ urination",
        "",
        "  ",
        "ITCHING",
    ]
    normalized = normalize_symptom_list(raw)
    assert normalized == [
        "itching",
        "dischromic_patches",
        "foul_smell_of_urine",
        "spotting_urination",
    ]


def test_symptom_encoder_fits_on_train_only_and_reports_unknowns() -> None:
    encoder = SymptomEncoder()
    with pytest.raises(RuntimeError):
        encoder.transform([["itching"]])

    train_samples = [["itching", "skin_rash"], ["fever", "cough"]]
    X_train = encoder.fit_transform(train_samples)

    assert encoder.vocabulary_ == ["cough", "fever", "itching", "skin_rash"]
    assert X_train.shape == (2, 4)
    assert X_train[0].tolist() == [0, 0, 1, 1]

    # Transform unseen symptom 'alien_symptom' - must NOT mutate vocabulary_
    X_val, known, unknown = encoder.transform_with_report([["itching", "alien_symptom"]])
    assert encoder.vocabulary_ == ["cough", "fever", "itching", "skin_rash"]
    assert X_val.tolist() == [[0, 0, 1, 0]]
    assert known == [["itching"]]
    assert unknown == [["alien_symptom"]]


def test_validate_dataset_detects_conflicting_patterns() -> None:
    df = pd.DataFrame(
        {
            "Disease": ["Disease A", "Disease B"],
            "Symptom_1": ["itching", " itching "],
            "Symptom_2": ["skin_rash", "skin_rash"],
        }
    )
    report = validate_dataset(df, "Disease", ["Symptom_1", "Symptom_2"], fail_on_conflict=False)
    assert report.conflicting_patterns == 1

    with pytest.raises(ValueError, match="multiple diseases"):
        validate_dataset(df, "Disease", ["Symptom_1", "Symptom_2"], fail_on_conflict=True)


def test_split_deduplicated_patterns_prevents_leakage() -> None:
    # Build synthetic dataset with duplicates and 2 classes (5 unique patterns each)
    rows = []
    for cls in ("Alpha", "Beta"):
        for idx in range(5):
            for _ in range(3):  # Repeat each pattern 3x
                rows.append(
                    {
                        "Disease": cls,
                        "Symptom_1": f"{cls.lower()}_s{idx}",
                        "Symptom_2": "common",
                    }
                )
    df = pd.DataFrame(rows)
    records = extract_canonical_records(df, "Disease", ["Symptom_1", "Symptom_2"])
    train_df, val_df, test_df = split_deduplicated_patterns(
        records, val_size=0.2, test_size=0.2, random_state=42
    )

    assert len(train_df) + len(val_df) + len(test_df) == 10
    assert set(train_df["pattern_key"]).isdisjoint(set(val_df["pattern_key"]))
    assert set(train_df["pattern_key"]).isdisjoint(set(test_df["pattern_key"]))
    assert set(val_df["pattern_key"]).isdisjoint(set(test_df["pattern_key"]))


def test_load_raw_dataset_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_raw_dataset(raw_dir=tmp_path)


def test_build_feature_splits_end_to_end_on_real_dataset(tmp_path: Path) -> None:
    splits = build_feature_splits(processed_dir=tmp_path, save_metadata=True)

    assert splits.metadata["raw_rows"] == 4920
    assert splits.metadata["exact_duplicate_rows"] == 4616
    assert splits.metadata["unique_patterns"] == 304
    assert splits.metadata["conflicting_patterns"] == 0
    assert splits.X_train.shape[0] + splits.X_val.shape[0] + splits.X_test.shape[0] == 304
    assert len(splits.classes) == 41
    assert set(splits.y_val.tolist()) == set(splits.classes)
    assert set(splits.y_test.tolist()) == set(splits.classes)

    train_p = set(splits.train_df["pattern_key"])
    val_p = set(splits.val_df["pattern_key"])
    test_p = set(splits.test_df["pattern_key"])
    assert train_p.isdisjoint(val_p)
    assert train_p.isdisjoint(test_p)
    assert val_p.isdisjoint(test_p)

    meta_file = tmp_path / "preprocessing_metadata.json"
    assert meta_file.exists()
    loaded_meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert loaded_meta["train_vocabulary_size"] == len(splits.encoder.vocabulary_)
