"""Integrity verification tests against the actual frozen Phase 2 manifests."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.config import EXPECTED_NUM_CLASSES, MANIFESTS_DIR, OUTPUTS_DIR
from src.data_processing import sha256_file, verify_split_integrity


def _require_frozen_manifests() -> None:
    required = [
        MANIFESTS_DIR / "dataset_manifest.csv",
        MANIFESTS_DIR / "train.csv",
        MANIFESTS_DIR / "val.csv",
        MANIFESTS_DIR / "test.csv",
        MANIFESTS_DIR / "split_summary.json",
        OUTPUTS_DIR / "class_weights.json",
        OUTPUTS_DIR / "near_duplicate_audit.csv",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        pytest.skip(f"Frozen Phase 2 manifests not present: {missing}")


def test_frozen_manifests_zero_leakage_and_reconciliation() -> None:
    """Verify zero cross-split leakage and exact count reconciliation on frozen manifests."""
    _require_frozen_manifests()

    full_df = pd.read_csv(MANIFESTS_DIR / "dataset_manifest.csv", keep_default_na=False)
    train_df = pd.read_csv(MANIFESTS_DIR / "train.csv", keep_default_na=False)
    val_df = pd.read_csv(MANIFESTS_DIR / "val.csv", keep_default_na=False)
    test_df = pd.read_csv(MANIFESTS_DIR / "test.csv", keep_default_na=False)
    near_dup_df = pd.read_csv(OUTPUTS_DIR / "near_duplicate_audit.csv", keep_default_na=False)
    accepted_pairs = near_dup_df[near_dup_df["status"] == "accepted_high_confidence"]

    checks = verify_split_integrity(
        full_manifest_df=full_df,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        accepted_pairs_df=accepted_pairs,
        all_candidate_pairs_df=near_dup_df,
        expected_num_classes=EXPECTED_NUM_CLASSES,
    )
    assert checks["all_hard_checks_passed"] is True

    split_summary = json.loads((MANIFESTS_DIR / "split_summary.json").read_text(encoding="utf-8"))
    for fname, expected_sha in split_summary["checksums_sha256"].items():
        assert sha256_file(MANIFESTS_DIR / fname) == expected_sha


def test_frozen_class_weights_match_train_split_only() -> None:
    """Verify saved class_weights.json matches train.csv counts and inverse-frequency formula."""
    _require_frozen_manifests()

    train_df = pd.read_csv(MANIFESTS_DIR / "train.csv", keep_default_na=False)
    cw_payload = json.loads((OUTPUTS_DIR / "class_weights.json").read_text(encoding="utf-8"))

    assert cw_payload["n_train"] == len(train_df)
    assert cw_payload["num_classes"] == EXPECTED_NUM_CLASSES
    assert cw_payload["train_manifest_sha256"] == sha256_file(MANIFESTS_DIR / "train.csv")

    train_counts = train_df["class_index"].value_counts().to_dict()
    for row in cw_payload["weights"]:
        c_idx = int(row["class_index"])
        expected_cnt = int(train_counts[c_idx])
        assert row["train_count"] == expected_cnt
        expected_weight = round(len(train_df) / (EXPECTED_NUM_CLASSES * expected_cnt), 6)
        assert row["class_weight"] == pytest.approx(expected_weight, abs=1e-6)
