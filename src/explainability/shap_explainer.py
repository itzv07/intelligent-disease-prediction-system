"""SHAP-based global and per-prediction feature attribution.

All attributions describe how input binary features influenced the trained classifier's
mathematical score. They do NOT represent biological or medical causation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.base import BaseEstimator

EXPLAINABILITY_DISCLAIMER = (
    "Feature attributions describe how binary symptom inputs shifted the machine learning "
    "model's statistical score. They explain model behavior only and do not represent "
    "medical causation or clinical proof."
)


@dataclass(frozen=True)
class FeatureContribution:
    """Single feature's SHAP contribution for one prediction."""

    symptom: str
    is_present: bool
    shap_value: float


class ModelExplainer:
    """Computes global and local SHAP attributions for a fitted classifier."""

    def __init__(
        self,
        estimator: BaseEstimator,
        feature_names: list[str],
        class_names: list[str],
    ) -> None:
        self.estimator = estimator
        self.feature_names = feature_names
        self.class_names = class_names
        self._explainer = shap.TreeExplainer(estimator)

    def _raw_shap_values(self, X: np.ndarray) -> np.ndarray:
        """Return SHAP values normalized to shape (n_samples, n_features, n_classes)."""
        raw = self._explainer.shap_values(X)
        if isinstance(raw, list):
            # Older SHAP returns list[n_classes] of (n_samples, n_features)
            return np.stack(raw, axis=-1)
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 2:
            # Binary fallback: expand to 2-class shape
            return np.stack([-arr, arr], axis=-1)
        return arr

    def global_importance(
        self,
        X_sample: np.ndarray,
        top_k: int = 20,
    ) -> list[dict[str, float | str]]:
        """Compute mean absolute SHAP importance across classes and samples."""
        shap_3d = self._raw_shap_values(X_sample)
        # Mean |SHAP| across samples and classes -> shape (n_features,)
        mean_abs = np.mean(np.abs(shap_3d), axis=(0, 2))
        order = np.argsort(mean_abs)[::-1][:top_k]
        return [
            {
                "symptom": self.feature_names[idx],
                "mean_abs_shap": float(mean_abs[idx]),
            }
            for idx in order
        ]

    def explain_prediction(
        self,
        x_row: np.ndarray,
        target_class: str,
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Compute top feature contributions for a single encoded row and target class."""
        if x_row.ndim == 1:
            x_2d = x_row.reshape(1, -1)
        else:
            x_2d = x_row[:1]

        class_idx = self.class_names.index(target_class)
        shap_3d = self._raw_shap_values(x_2d)
        class_shap = shap_3d[0, :, class_idx]
        active_mask = x_2d[0] > 0

        # Prioritize active symptoms or largest absolute contributions
        ranked_indices = np.argsort(np.abs(class_shap))[::-1]
        contributions: list[dict[str, Any]] = []
        for idx in ranked_indices:
            val = float(class_shap[idx])
            present = bool(active_mask[idx])
            if present or abs(val) > 1e-4:
                contributions.append(
                    {
                        "symptom": self.feature_names[idx],
                        "is_present": present,
                        "shap_value": round(val, 6),
                    }
                )
            if len(contributions) >= top_k:
                break

        return {
            "target_class": target_class,
            "contributions": contributions,
            "disclaimer": EXPLAINABILITY_DISCLAIMER,
        }


def save_global_shap_plot(
    global_items: list[dict[str, float | str]],
    out_path: Path,
) -> Path:
    """Save horizontal bar chart of top global SHAP feature importances."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = list(reversed(global_items))
    symptoms = [str(item["symptom"]) for item in ordered]
    values = [float(item["mean_abs_shap"]) for item in ordered]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(symptoms, values, color="#6366f1")
    ax.set_title(
        "Global SHAP Feature Importance (Model Behavior Only — Not Medical Causation)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Mean |SHAP Value| Across Classes & Validation Samples")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
