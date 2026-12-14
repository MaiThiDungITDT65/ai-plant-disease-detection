"""Automated regression tests for Phase 6.5A inference equivalence, PlantDoc audit, and UI disclaimers."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.config import DATA_DIR, MANIFESTS_DIR, MODELS_DIR, OUTPUTS_DIR, PROJECT_ROOT
from src.data_processing import sha256_file

EXPECTED_V1_SHA256 = "038a59c326667e0387ae8fbbf857550d8611c1a4129abca41909990d8b097af5"
EXTERNAL_EVAL_DIR = OUTPUTS_DIR / "external_evaluation"


def test_v1_checkpoint_and_original_manifests_remain_frozen() -> None:
    ckpt = MODELS_DIR / "mobilenet_v3_small_best.pt"
    if not ckpt.is_file():
        pytest.skip("V1 checkpoint absent locally.")
    assert sha256_file(ckpt) == EXPECTED_V1_SHA256

    split_summary = json.loads((MANIFESTS_DIR / "split_summary.json").read_text(encoding="utf-8"))
    for fname, expected_sha in split_summary["checksums_sha256"].items():
        if fname in {"train.csv", "val.csv", "test.csv", "class_mapping.json"}:
            assert sha256_file(MANIFESTS_DIR / fname) == expected_sha


def test_inference_equivalence_audit_artifact_verified() -> None:
    audit_path = EXTERNAL_EVAL_DIR / "inference_equivalence_audit.json"
    assert audit_path.is_file()
    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    assert payload["v1_sha256_matches_expected"] is True
    assert payload["num_samples_tested"] >= 20
    assert payload["predicted_class_index_mismatches"] == 0
    diffs = payload["max_score_abs_diff"]
    assert diffs["path_predict_vs_eval"] <= 1e-6
    assert diffs["bytes_stream_vs_eval"] <= 1e-6
    assert diffs["streamlit_locked_gradcam_vs_eval"] <= 1e-6
    assert diffs["cli_subprocess_vs_eval"] <= 1e-6
    assert payload["gradcam_safety_checks"]["hooks_remaining_after_30_runs"] == 0
    assert payload["all_checks_passed"] is True


def test_external_plantdoc_manifests_zero_cross_split_leakage() -> None:
    ext_train = pd.read_csv(MANIFESTS_DIR / "external_plantdoc_train.csv", keep_default_na=False)
    ext_val = pd.read_csv(MANIFESTS_DIR / "external_plantdoc_val.csv", keep_default_na=False)
    ext_test = pd.read_csv(MANIFESTS_DIR / "external_plantdoc_test.csv", keep_default_na=False)
    split_sum = json.loads(
        (MANIFESTS_DIR / "external_plantdoc_split_summary.json").read_text(encoding="utf-8")
    )

    assert len(ext_train) > 0 and len(ext_val) > 0 and len(ext_test) > 0
    for col in ("sample_id", "relative_path", "file_sha256", "pixel_hash", "ext_group_id"):
        assert len(set(ext_train[col]) & set(ext_val[col])) == 0
        assert len(set(ext_train[col]) & set(ext_test[col])) == 0
        assert len(set(ext_val[col]) & set(ext_test[col])) == 0

    assert split_sum["integrity_checks"]["accepted_near_duplicate_cross_split_edges"] == 0
    assert split_sum["plantvillage_exact_overlaps"] == 0
    assert split_sum["plantvillage_near_dup_strict_overlaps"] == 0


def test_external_baseline_metrics_preserve_unmasked_10class_policy() -> None:
    metrics_path = EXTERNAL_EVAL_DIR / "v1_plantdoc_test_metrics.json"
    assert metrics_path.is_file()
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "Unmasked full 10-class output" in payload["output_space_policy"]
    assert len(payload["per_class_report"]) == 10
    assert len(payload["supported_external_classes"]) == 8
    assert payload["external_image_count"] == sum(
        int(r["support"]) for r in payload["per_class_report"]
    )


def test_ui_pages_show_capture_guidance_and_non_misleading_disclaimers() -> None:
    at_over = AppTest.from_file(str(PROJECT_ROOT / "app_pages" / "overview.py"), default_timeout=20)
    at_over.run()
    assert not at_over.exception
    md_text = "\n".join(m.value for m in at_over.markdown)
    assert "PlantDoc" in md_text
    assert "điểm cao không bảo đảm dự đoán đúng" in md_text

    at_pred = AppTest.from_file(
        str(PROJECT_ROOT / "app_pages" / "predict_disease.py"), default_timeout=20
    )
    at_pred.run()
    assert not at_pred.exception
    pred_md = "\n".join(m.value for m in at_pred.markdown)
    assert "Chụp cận cảnh một lá cà chua" in pred_md
    assert "không đảm bảo mô hình sẽ dự đoán chính xác" in pred_md
    assert any("không bảo chứng dự đoán đúng" in w.value for w in at_pred.warning)


def test_overconfidence_and_070_threshold_artifact() -> None:
    oc_path = EXTERNAL_EVAL_DIR / "v1_plantdoc_overconfidence_analysis.json"
    assert oc_path.is_file()
    payload = json.loads(oc_path.read_text(encoding="utf-8"))
    pv = payload["plantvillage_held_out_test"]
    pd_res = payload["plantdoc_held_out_test"]
    pilot = payload["exploratory_user_pilot"]

    assert pv["score_correctness_auroc"] > 0.90
    assert pd_res["score_correctness_auroc"] < 0.65
    thr_70 = next(r for r in pd_res["thresholds"] if r["threshold"] == 0.70)
    assert thr_70["incorrect_missed_above_or_equal"] == 34
    assert pilot["total_images"] == 8
    assert pilot["images_in_workspace"] is False
    assert pilot["predicted_labels_recorded"] is False
    assert pilot["formal_benchmark"] is False
