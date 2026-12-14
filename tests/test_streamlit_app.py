"""Automated unit, concurrency, and Streamlit AppTest integration tests for PlantCare AI."""

from __future__ import annotations

import hashlib
import io
import json
import re
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from src import artifact_loader, ui_components
from src.config import PROJECT_ROOT
from src.inference import ImageValidationError, validate_and_load_image
from src.models import CustomTomatoCNN


def _make_dummy_png_bytes(width: int = 64, height: int = 64, color: tuple[int, int, int] = (34, 139, 34)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _create_dummy_cnn_checkpoint(tmp_path: Path) -> Path:
    ckpt_path = tmp_path / "dummy_custom_cnn.pt"
    model = CustomTomatoCNN(num_classes=10)
    class_mapping = artifact_loader.get_class_mapping_data()
    assert class_mapping is not None
    torch.save(
        {
            "architecture": "custom_cnn",
            "model_state_dict": model.state_dict(),
            "input_size": 160,
            "normalization": {"source": "test", "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]},
            "class_mapping": class_mapping,
            "best_epoch": 1,
            "training_stage": "scratch",
            "best_val_macro_f1": 0.9,
            "val_accuracy": 0.9,
            "val_loss": 0.2,
            "manifest_checksums": {"test": "dummy"},
            "training_config": {"epochs": 1},
        },
        ckpt_path,
    )
    return ckpt_path


# ---------------------------------------------------------------------------
# 1. Artifact loading & reconciliation tests
# ---------------------------------------------------------------------------


def test_core_aggregate_artifacts_load_and_reconcile() -> None:
    class_map = artifact_loader.get_class_mapping_data()
    stats = artifact_loader.get_dataset_statistics_data()
    eval_sum = artifact_loader.get_evaluation_summary_data()
    comp_df = artifact_loader.get_model_comparison_test_df()
    model_sel = artifact_loader.get_model_selection_data()

    assert class_map is not None and len(class_map) == 10
    assert [int(r["class_index"]) for r in class_map] == list(range(10))

    assert stats is not None
    orig = int(stats["original_total_images"])
    clean = int(stats["clean_retained_images"])
    excl = int(stats["excluded_images"])
    assert clean + excl == orig
    splits = stats["split_summary"]
    assert (
        int(splits["train"]["count"]) + int(splits["val"]["count"]) + int(splits["test"]["count"])
        == clean
    )

    assert eval_sum is not None and model_sel is not None
    assert eval_sum["selected_model"]["architecture"] == model_sel["selected_architecture"]
    assert comp_df is not None and len(comp_df) == 3
    assert "N/A" in set(comp_df["input_resolution"].tolist())


def test_missing_optional_artifact_returns_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(artifact_loader, "EVALUATION_OUTPUTS_DIR", tmp_path)
    assert artifact_loader.get_error_analysis_data() is None
    assert artifact_loader.get_calibration_summary_data() is None
    assert artifact_loader.get_optional_plot_path("does_not_exist_12345.png") is None


def test_missing_mandatory_checkpoint_fails_explicitly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "missing_weights.pt"
    monkeypatch.setenv(artifact_loader.MODEL_CHECKPOINT_ENV_VAR, str(missing))
    with pytest.raises(FileNotFoundError, match="Không tìm thấy tệp trọng số mô hình"):
        artifact_loader.build_predictor_bundle()


def test_normalized_confusion_matrix_handles_rows_and_zero_row() -> None:
    cm_df = artifact_loader.get_confusion_matrix_df("mobilenet_v3_small")
    assert cm_df is not None and cm_df.shape == (10, 10)
    norm_df = artifact_loader.compute_normalized_confusion_matrix(cm_df)
    assert np.allclose(norm_df.sum(axis=1).to_numpy(), 100.0, atol=1e-6)

    zero_df = pd.DataFrame([[0, 0], [3, 1]], columns=["A", "B"], index=["A", "B"])
    zero_norm = artifact_loader.compute_normalized_confusion_matrix(zero_df)
    assert np.allclose(zero_norm.iloc[0].to_numpy(), [0.0, 0.0])
    assert np.allclose(zero_norm.iloc[1].to_numpy(), [75.0, 25.0])


# ---------------------------------------------------------------------------
# 2. Without raw dataset & relative path checks
# ---------------------------------------------------------------------------


def test_discover_local_samples_without_raw_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_raw = tmp_path / "no_raw_color"
    empty_raw.mkdir()
    monkeypatch.setenv(artifact_loader.RAW_COLOR_DIR_ENV_VAR, str(empty_raw))

    samples, available = artifact_loader.discover_local_sample_images(max_per_class=1)
    assert available is False
    assert samples == []


def test_ui_and_app_code_contain_no_hardcoded_private_paths() -> None:
    pattern = re.compile(r"(?:[A-Za-z]:\\\\Us" + r"ers|D:\\\\AI " + r"Vin|fi" + r"le:///)", re.IGNORECASE)
    files_to_scan = [
        PROJECT_ROOT / "app.py",
        PROJECT_ROOT / "src" / "artifact_loader.py",
        PROJECT_ROOT / "src" / "ui_components.py",
        *sorted((PROJECT_ROOT / "app_pages").glob("*.py")),
    ]
    for path in files_to_scan:
        content = path.read_text(encoding="utf-8")
        assert not pattern.search(content), f"Private path found in {path}"


# ---------------------------------------------------------------------------
# 3. Image validation, state reset, Grad-CAM concurrency & hook cleanup
# ---------------------------------------------------------------------------


def test_image_validation_rejects_corrupted_bytes() -> None:
    with pytest.raises(ImageValidationError):
        validate_and_load_image(b"not_a_real_image_header")


def test_locked_prediction_thread_safety_and_hook_cleanup(tmp_path: Path) -> None:
    ckpt_path = _create_dummy_cnn_checkpoint(tmp_path)
    bundle = artifact_loader.build_predictor_bundle(ckpt_path)
    target_layer = bundle.predictor.gradcam_explainer.target_layer
    initial_param_sum = float(sum(p.detach().sum().item() for p in bundle.predictor.model.parameters()))

    img1 = _make_dummy_png_bytes(160, 160, (20, 120, 30))
    img2 = _make_dummy_png_bytes(160, 160, (120, 80, 30))
    results: list[dict] = []
    errors: list[Exception] = []

    def _worker(raw: bytes, target_cls: int) -> None:
        try:
            res = artifact_loader.run_locked_prediction(
                bundle, raw, include_gradcam=True, target_class=target_cls
            )
            results.append(res)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=_worker, args=(img1, 0)),
        threading.Thread(target=_worker, args=(img2, 3)),
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert errors == []
    assert len(results) == 2
    assert len(target_layer._forward_hooks) == 0
    assert bundle.predictor.model.training is False
    final_param_sum = float(sum(p.detach().sum().item() for p in bundle.predictor.model.parameters()))
    assert abs(final_param_sum - initial_param_sum) < 1e-6


# ---------------------------------------------------------------------------
# 4. Plotly chart builders sanity
# ---------------------------------------------------------------------------


def test_plotly_chart_builders_return_valid_figures() -> None:
    stats = artifact_loader.get_dataset_statistics_data()
    cal = artifact_loader.get_calibration_summary_data()
    cm_df = artifact_loader.get_confusion_matrix_df("mobilenet_v3_small")
    class_map = artifact_loader.get_class_mapping_data()
    assert stats and cal and cm_df is not None and class_map

    fig_dist, df_dist = ui_components.build_class_distribution_chart(stats, "clean")
    assert len(fig_dist.data) == 1 and len(df_dist) == 10

    fig_cm = ui_components.build_confusion_matrix_chart(cm_df, class_map, normalized=True)
    assert len(fig_cm.data) == 1
    assert fig_cm.layout.xaxis.title.text == "Nhãn dự đoán"
    assert fig_cm.layout.yaxis.title.text == "Nhãn thực tế"

    fig_rel = ui_components.build_reliability_diagram_chart(cal)
    assert len(fig_rel.data) == 3


# ---------------------------------------------------------------------------
# 5. Streamlit AppTest page smoke & interaction tests (mocked/lightweight)
# ---------------------------------------------------------------------------


def test_apptest_overview_page_renders_verified_metrics() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app_pages" / "overview.py"), default_timeout=20)
    at.run()
    assert not at.exception
    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Độ chính xác tập Test"] == "98.13%"
    assert metric_values["Macro F1 tập Test"] == "97.68%"
    assert metric_values["Ảnh sạch giữ lại"] == "18,146"


def test_apptest_data_analysis_page_without_raw_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(artifact_loader.RAW_COLOR_DIR_ENV_VAR, str(tmp_path))
    at = AppTest.from_file(str(PROJECT_ROOT / "app_pages" / "data_analysis.py"), default_timeout=20)
    at.run()
    assert not at.exception
    metric_labels = [m.label for m in at.metric]
    assert "Ảnh gốc ban đầu" in metric_labels
    assert "Ảnh sạch giữ lại" in metric_labels


def test_apptest_model_evaluation_page_renders_all_tabs() -> None:
    at = AppTest.from_file(
        str(PROJECT_ROOT / "app_pages" / "model_evaluation.py"), default_timeout=25
    )
    at.run()
    assert not at.exception
    tab_labels = {t.label for t in at.tabs}
    assert {
        "A. So sánh mô hình",
        "B. Quá trình huấn luyện",
        "C. Ma trận nhầm lẫn",
        "D. Phân tích lỗi",
        "E. Hiệu chuẩn (Calibration)",
        "F. Hiệu năng CPU",
    }.issubset(tab_labels)
    assert any("MobileNetV3-Small" in s.value for s in at.success)


def test_apptest_predict_page_missing_checkpoint_shows_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        artifact_loader.MODEL_CHECKPOINT_ENV_VAR, str(tmp_path / "nonexistent_ckpt.pt")
    )
    at = AppTest.from_file(
        str(PROJECT_ROOT / "app_pages" / "predict_disease.py"), default_timeout=20
    )
    at.run()
    assert not at.exception
    assert any("Không thể chạy nhận diện" in e.value for e in at.error)
    assert any("mobilenet_v3_small" in m.value for m in at.markdown)


def test_apptest_predict_page_resets_state_on_image_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dummy_ckpt = _create_dummy_cnn_checkpoint(tmp_path)
    monkeypatch.setenv(artifact_loader.MODEL_CHECKPOINT_ENV_VAR, str(dummy_ckpt))
    monkeypatch.setenv(artifact_loader.RAW_COLOR_DIR_ENV_VAR, str(tmp_path))

    stale_bytes = _make_dummy_png_bytes(64, 64, (10, 20, 30))
    at = AppTest.from_file(
        str(PROJECT_ROOT / "app_pages" / "predict_disease.py"), default_timeout=20
    )
    at.session_state["pred_image_digest"] = hashlib.sha256(stale_bytes).hexdigest()
    at.session_state["pred_result"] = {"predicted_label_vi": "Stale Prediction"}
    at.run()

    assert not at.exception
    assert at.session_state["pred_image_digest"] is None
    assert at.session_state["pred_result"] is None
    # Local sample info notice should show cleanly when raw dataset is missing
    assert at.segmented_control[0].value == "Tải ảnh từ thiết bị"


# ---------------------------------------------------------------------------
# 6. Genuine frozen checkpoint inference + Grad-CAM integration test
# ---------------------------------------------------------------------------


def test_genuine_frozen_mobilenet_checkpoint_inference_and_gradcam() -> None:
    ckpt = PROJECT_ROOT / "models" / "mobilenet_v3_small_best.pt"
    if not ckpt.is_file():
        pytest.skip("Frozen MobileNetV3-Small checkpoint is not present locally.")

    samples, raw_available = artifact_loader.discover_local_sample_images(max_per_class=1)
    if not raw_available or not samples:
        pytest.skip("Local PlantVillage sample images are not present.")

    sample = samples[0]
    bundle = artifact_loader.build_predictor_bundle(ckpt)
    result = artifact_loader.run_locked_prediction(
        bundle, sample["local_path"], include_gradcam=True, target_class=None
    )

    assert len(result["top3_predictions"]) == 3
    assert len(result["all_class_scores"]) == 10
    assert result["score_label_vi"] == "Điểm dự đoán của mô hình"
    gcam = result["gradcam"]
    assert gcam["target_layer_name"] == "backbone.features.12"
    assert gcam["gradients_finite"] is True
    assert gcam["heatmap_finite"] is True
    assert tuple(gcam["overlay_rgb"].shape) == (224, 224, 3)
    assert len(bundle.predictor.gradcam_explainer.target_layer._forward_hooks) == 0


# ---------------------------------------------------------------------------
# 7. Final V2 QA & Metric Reconciliation Regression Tests
# ---------------------------------------------------------------------------


def test_metric_consistency_target_spot_and_v2_predictions() -> None:
    pv_preds = artifact_loader.get_test_predictions_df("mobilenet_v3_small")
    pv_rep = artifact_loader.get_classification_report_df("mobilenet_v3_small")
    assert pv_preds is not None and pv_rep is not None
    assert len(pv_preds) == 2723

    target_row = pv_rep[pv_rep["class_index"] == 6].iloc[0]
    assert int(target_row["support"]) == 212
    assert abs(float(target_row["f1_score"]) - 0.949541) < 1e-6

    recomputed_acc = float((pv_preds["true_class_index"] == pv_preds["pred_class_index"]).mean())
    assert abs(recomputed_acc - 0.981271) < 1e-6

    v2_pd_preds = artifact_loader.load_csv_artifact(
        artifact_loader.DA_EVALUATION_DIR / "v2_plantdoc_test_predictions.csv"
    )
    v2_pd_metrics = artifact_loader.get_v2_plantdoc_test_metrics_data()
    assert v2_pd_preds is not None and v2_pd_metrics is not None
    assert len(v2_pd_preds) == 68
    v2_pd_corr = int((v2_pd_preds["true_class_index"] == v2_pd_preds["pred_class_index"]).sum())
    assert v2_pd_corr == 34
    assert abs(float(v2_pd_metrics["accuracy"]) - 0.5) < 1e-6


def test_frozen_manifests_and_local_checkpoints_sha256() -> None:
    expected_hashes = {
        "data/manifests/train.csv": "fbc50c0b68f994abfa5e06c75de304a8f05643b23375f8be55f421e89892115e",
        "data/manifests/val.csv": "aef760994215a8e386386f20a92ea5dd75f940df663502043f40de426b62b99c",
        "data/manifests/test.csv": "aba8da249e756a2a5f1a71854752ddc94d299bb824309aff244bc82eacbecebe",
        "data/manifests/class_mapping.json": "ef54117848f22c514b13da50028a10fa247b6e1231386d9cd784af1a349ba8fe",
        "data/manifests/external_plantdoc_train.csv": "92de2232a56b23d71476ffab4b1cba4c975f44fe3f75c8edd2396938e1abdb6a",
        "data/manifests/external_plantdoc_val.csv": "65026e5007ed98ac255e545974146303517fe8eca6b0a6a404de1933ce093e3f",
        "data/manifests/external_plantdoc_test.csv": "9f31b804cd10fe69ae6474d85571a6f8c2e664501b16cd77e93fccda97b001df",
    }
    for rel, exp in expected_hashes.items():
        assert artifact_loader.sha256_file(PROJECT_ROOT / rel) == exp

    local_ckpts = {
        "models/mobilenet_v3_small_best.pt": "038a59c326667e0387ae8fbbf857550d8611c1a4129abca41909990d8b097af5",
        "models/custom_cnn_best.pt": "1b55ec1e745bc9e764fb27bf36947a6c8ae8b51f175063d55063f7847b350127",
        "models/mobilenet_v3_small_v2_best.pt": "f4de054068c9979e32e9fe720318ee1a488763f0cfd137d4e74d2409b3e0363c",
    }
    for rel, exp in local_ckpts.items():
        p = PROJECT_ROOT / rel
        if p.is_file():
            assert artifact_loader.sha256_file(p) == exp


def test_apptest_overview_and_data_analysis_v2_plantdoc_displays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    at_ov = AppTest.from_file(str(PROJECT_ROOT / "app_pages" / "overview.py"), default_timeout=20)
    at_ov.run()
    assert not at_ov.exception
    ov_metrics = {m.label: m.value for m in at_ov.metric}
    assert ov_metrics["V2 PlantVillage Test (n=2,723)"] == "96.73%"
    assert ov_metrics["V2 PlantDoc Test (n=68, 8 lớp)"] == "50.00%"

    monkeypatch.setenv(artifact_loader.RAW_COLOR_DIR_ENV_VAR, str(tmp_path))
    at_da = AppTest.from_file(str(PROJECT_ROOT / "app_pages" / "data_analysis.py"), default_timeout=20)
    at_da.run()
    assert not at_da.exception
    da_metrics = [(m.label, m.value) for m in at_da.metric]
    assert ("Ảnh gốc PlantDoc", "746") in da_metrics
    assert ("Nhóm hợp nhất", "720") in da_metrics
    assert ("Train / Val / Test", "534 / 134 / 68") in da_metrics


def test_sidebar_default_model_label_in_app_py() -> None:
    app_src = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    assert "Mô hình mặc định: MobileNetV3-Small {active_ver} (CPU)" in app_src

    at_app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=25)
    at_app.run()
    assert not at_app.exception
    sidebar_alerts = [s.value for s in at_app.sidebar.success]
    assert any("Mô hình mặc định: MobileNetV3-Small V2 (CPU)" in s for s in sidebar_alerts)
