"""Leak-free symptom normalization and binary MultiLabelBinarizer encoding."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer

from src.data.inspect_dataset import canonicalize_symptom


def normalize_symptom_list(symptoms: Iterable[str]) -> list[str]:
    """Canonicalize symptom strings, drop blanks, and deduplicate while preserving order."""
    seen: set[str] = set()
    normalized: list[str] = []
    for raw in symptoms:
        if raw is None:
            continue
        token = str(raw).strip()
        if not token:
            continue
        canon = canonicalize_symptom(token)
        if canon and canon not in seen:
            seen.add(canon)
            normalized.append(canon)
    return normalized


class SymptomEncoder:
    """Fits a stable symptom vocabulary on training data only and encodes binary vectors."""

    def __init__(self) -> None:
        self.vocabulary_: list[str] = []
        self._vocab_set: set[str] = set()
        self._mlb: MultiLabelBinarizer | None = None

    @property
    def is_fitted(self) -> bool:
        """Return True if fit() has been called."""
        return self._mlb is not None

    def fit(self, symptom_lists: Sequence[Iterable[str]]) -> SymptomEncoder:
        """Learn sorted symptom vocabulary strictly from training symptom lists."""
        vocab: set[str] = set()
        cleaned_lists: list[list[str]] = []
        for items in symptom_lists:
            norm = normalize_symptom_list(items)
            cleaned_lists.append(norm)
            vocab.update(norm)

        if not vocab:
            raise ValueError("Cannot fit SymptomEncoder on an empty vocabulary.")

        self.vocabulary_ = sorted(vocab)
        self._vocab_set = set(self.vocabulary_)
        self._mlb = MultiLabelBinarizer(classes=self.vocabulary_)
        self._mlb.fit(cleaned_lists)
        return self

    def transform_with_report(
        self, symptom_lists: Sequence[Iterable[str]]
    ) -> tuple[np.ndarray, list[list[str]], list[list[str]]]:
        """Encode symptom lists into binary matrix and report known vs unknown tokens per row."""
        if self._mlb is None:
            raise RuntimeError("SymptomEncoder must be fitted before calling transform.")

        known_rows: list[list[str]] = []
        unknown_rows: list[list[str]] = []
        for items in symptom_lists:
            norm = normalize_symptom_list(items)
            known = [sym for sym in norm if sym in self._vocab_set]
            unknown = [sym for sym in norm if sym not in self._vocab_set]
            known_rows.append(known)
            unknown_rows.append(unknown)

        encoded = np.asarray(self._mlb.transform(known_rows), dtype=np.int64)
        return encoded, known_rows, unknown_rows

    def transform(self, symptom_lists: Sequence[Iterable[str]]) -> np.ndarray:
        """Transform symptom lists into a binary feature matrix using the fitted vocabulary."""
        encoded, _, _ = self.transform_with_report(symptom_lists)
        return encoded

    def fit_transform(self, symptom_lists: Sequence[Iterable[str]]) -> np.ndarray:
        """Fit on training symptom lists and return the binary feature matrix."""
        return self.fit(symptom_lists).transform(symptom_lists)
