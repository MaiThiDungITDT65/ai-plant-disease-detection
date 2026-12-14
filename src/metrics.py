"""Classification metrics and majority-class validation baseline evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.config import EXPECTED_NUM_CLASSES, load_class_mapping


def compute_classification_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    num_classes: int = EXPECTED_NUM_CLASSES,
) -> dict[str, float]:
    """Compute multi-class accuracy, macro P/R/F1, and weighted F1 over all K classes."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    labels = list(range(int(num_classes)))

    return {
        "accuracy": round(float(accuracy_score(y_t, y_p)), 6),
        "macro_precision": round(
            float(precision_score(y_t, y_p, labels=labels, average="macro", zero_division=0)),
            6,
        ),
        "macro_recall": round(
            float(recall_score(y_t, y_p, labels=labels, average="macro", zero_division=0)),
            6,
        ),
        "macro_f1": round(
            float(f1_score(y_t, y_p, labels=labels, average="macro", zero_division=0)),
            6,
        ),
        "weighted_f1": round(
            float(f1_score(y_t, y_p, labels=labels, average="weighted", zero_division=0)),
            6,
        ),
    }


def evaluate_majority_baseline(
    train_manifest: Path,
    val_manifest: Path,
    class_mapping_path: Path,
) -> dict[str, Any]:
    """Determine majority class from train_manifest only and evaluate on val_manifest only."""
    if val_manifest.name.lower() == "test.csv":
        raise ValueError("Refusing to evaluate majority baseline on test.csv during Phase 3.")

    train_df = pd.read_csv(train_manifest, usecols=["class_index"])
    val_df = pd.read_csv(val_manifest, usecols=["class_index"])
    mapping = {int(r["class_index"]): r for r in load_class_mapping(class_mapping_path)}

    counts = train_df["class_index"].value_counts()
    majority_idx = int(counts.index[0])
    majority_train_count = int(counts.iloc[0])

    y_val = val_df["class_index"].to_numpy(dtype=np.int64)
    y_pred = np.full(shape=len(y_val), fill_value=majority_idx, dtype=np.int64)
    metrics = compute_classification_metrics(y_val, y_pred, num_classes=len(mapping))

    maj_info = mapping[majority_idx]
    return {
        "model_name": "majority_class_baseline",
        "evaluated_split": "val",
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "majority_class": {
            "class_index": majority_idx,
            "raw_dir_name": maj_info["raw_dir_name"],
            "canonical_label_en": maj_info["canonical_label_en"],
            "display_label_vi": maj_info["display_label_vi"],
            "train_count": majority_train_count,
            "train_prior": round(majority_train_count / len(train_df), 6),
        },
        "validation_metrics": metrics,
    }
