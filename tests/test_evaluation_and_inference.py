"""Offline synthetic unit tests for Phase 4 evaluation, calibration, inference, and Grad-CAM."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.config import PROJECT_ROOT, build_class_mapping_records
from src.evaluation import compute_expected_calibration_error, compute_top_k_accuracy
from src.gradcam import GradCAMExplainer, overlay_heatmap_on_rgb
from src.inference import ImageValidationError, PlantDiseasePredictor, validate_and_load_image
from src.metrics import compute_classification_metrics
from src.models import CustomTomatoCNN, MobileNetV3SmallClassifier, load_model_from_checkpoint


def _save_synthetic_checkpoint(tmp_path: Path, arch: str = "custom_cnn", input_size: int = 160) -> Path:
    torch.manual_seed(42)
    model = (
        CustomTomatoCNN(num_classes=10)
        if arch == "custom_cnn"
        else MobileNetV3SmallClassifier(num_classes=10, pretrained=False, stage="eval")
    )
    ckpt_path = tmp_path / f"{arch}_test.pt"
    torch.save(
        {
            "architecture": arch,
            "model_state_dict": model.state_dict(),
            "class_mapping": build_class_mapping_records(),
            "input_size": input_size,
            "normalization": {
                "source": "synthetic",
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
            "training_stage": "eval",
            "best_epoch": 1,
            "best_val_macro_f1": 0.9,
        },
        ckpt_path,
    )
    return ckpt_path


def _image_bytes(arr: np.ndarray, fmt: str = "PNG", mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format=fmt)
    return buf.getvalue()


def test_checkpoint_validation_missing_and_invalid(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model_from_checkpoint(tmp_path / "does_not_exist.pt")

    bad_ckpt = tmp_path / "invalid.pt"
    torch.save({"architecture": "custom_cnn"}, bad_ckpt)  # missing keys
    with pytest.raises(ValueError):
        load_model_from_checkpoint(bad_ckpt)

    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"not-a-pytorch-archive")
    with pytest.raises(ValueError):
        load_model_from_checkpoint(corrupt)

    valid_ckpt = _save_synthetic_checkpoint(tmp_path, arch="custom_cnn", input_size=160)
    model, meta = load_model_from_checkpoint(valid_ckpt)
    assert not model.training
    assert meta["architecture"] == "custom_cnn"
    assert len(meta["class_mapping"]) == 10


def test_image_validation_formats_modes_exif_and_limits(tmp_path: Path) -> None:
    # 1. RGB JPEG & RGBA PNG & Grayscale L PNG
    rgb_arr = np.full((32, 48, 3), 120, dtype=np.uint8)
    rgb_im, meta_rgb = validate_and_load_image(_image_bytes(rgb_arr, fmt="JPEG", mode="RGB"))
    assert rgb_im.mode == "RGB" and meta_rgb["decoded_format"] == "JPEG"

    rgba_arr = np.zeros((32, 32, 4), dtype=np.uint8)
    rgba_arr[..., 0] = 200
    rgba_arr[..., 3] = 128
    rgba_im, meta_rgba = validate_and_load_image(_image_bytes(rgba_arr, fmt="PNG", mode="RGBA"))
    assert rgba_im.mode == "RGB" and meta_rgba["original_mode"] == "RGBA"

    gray_arr = np.full((32, 32), 90, dtype=np.uint8)
    gray_im, meta_gray = validate_and_load_image(_image_bytes(gray_arr, fmt="PNG", mode="L"))
    assert gray_im.mode == "RGB" and meta_gray["original_mode"] == "L"

    # 2. EXIF orientation=6 (90-deg CW stored -> rotates 40x20 to 20x40)
    buf = io.BytesIO()
    im_exif = Image.fromarray(np.zeros((20, 40, 3), dtype=np.uint8), mode="RGB")
    exif = im_exif.getexif()
    exif[274] = 6
    im_exif.save(buf, format="JPEG", exif=exif.tobytes())
    oriented_im, meta_exif = validate_and_load_image(buf.getvalue())
    assert meta_exif["exif_orientation_applied"] is True
    assert oriented_im.size == (20, 40)

    # 3. Rejections: empty, corrupted, unsupported format (BMP), oversized bytes, oversized pixels
    with pytest.raises(ImageValidationError):
        validate_and_load_image(b"")
    with pytest.raises(ImageValidationError):
        validate_and_load_image(b"corrupted-bytes-payload")

    bmp_bytes = _image_bytes(rgb_arr, fmt="BMP", mode="RGB")
    with pytest.raises(ImageValidationError):
        validate_and_load_image(bmp_bytes)

    with pytest.raises(ImageValidationError):
        validate_and_load_image(_image_bytes(rgb_arr, fmt="PNG"), max_bytes=10)

    with pytest.raises(ImageValidationError):
        validate_and_load_image(_image_bytes(rgb_arr, fmt="PNG"), max_pixels=100)


def test_inference_predictor_top3_scores_and_determinism(tmp_path: Path) -> None:
    ckpt_path = _save_synthetic_checkpoint(tmp_path, arch="custom_cnn", input_size=160)
    predictor = PlantDiseasePredictor(checkpoint_path=ckpt_path, device="cpu")

    rng = np.random.default_rng(7)
    arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    img_path = tmp_path / "sample.png"
    Image.fromarray(arr, mode="RGB").save(img_path, format="PNG")

    res1 = predictor.predict(img_path, include_gradcam=False)
    res2 = predictor.predict(img_path, include_gradcam=False)

    assert len(res1["all_class_scores"]) == 10
    total_score = sum(item["score"] for item in res1["all_class_scores"])
    assert total_score == pytest.approx(1.0, abs=1e-5)

    top3 = res1["top3_predictions"]
    assert len(top3) == 3
    assert top3[0]["score"] >= top3[1]["score"] >= top3[2]["score"]
    assert res1["predicted_class_index"] == res2["predicted_class_index"]
    assert res1["top1_score"] == pytest.approx(res2["top1_score"], abs=1e-7)


def test_metrics_top3_and_calibration_empty_bins() -> None:
    scores = np.array(
        [
            [0.9, 0.05, 0.05, 0, 0, 0, 0, 0, 0, 0],
            [0.1, 0.6, 0.3, 0, 0, 0, 0, 0, 0, 0],
            [0.4, 0.3, 0.2, 0.1, 0, 0, 0, 0, 0, 0],
        ],
        dtype=np.float64,
    )
    y_true = np.array([0, 2, 2], dtype=np.int64)
    # sample 0: pred 0 (ok), sample 1: pred 1 (in top3), sample 2: pred 0 (in top3)
    assert compute_top_k_accuracy(scores, y_true, k=3) == pytest.approx(1.0)
    m = compute_classification_metrics(y_true, scores.argmax(axis=1), num_classes=10)
    assert m["accuracy"] == pytest.approx(1 / 3, abs=1e-5)

    cal = compute_expected_calibration_error(scores, y_true, n_bins=15)
    assert cal["num_bins"] == 15
    assert 0.0 <= cal["ece"] <= 1.0
    # Most bins are empty -> count == 0 and accuracy is None
    empty_bins = [b for b in cal["bins"] if b["count"] == 0]
    assert len(empty_bins) >= 10
    assert all(b["accuracy"] is None for b in empty_bins)


def test_gradcam_properties_hooks_weights_and_zero_safety(tmp_path: Path) -> None:
    ckpt_path = _save_synthetic_checkpoint(tmp_path, arch="mobilenet_v3_small", input_size=224)
    predictor = PlantDiseasePredictor(checkpoint_path=ckpt_path, device="cpu")
    model = predictor.model
    before_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}

    rng = np.random.default_rng(123)
    arr = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    plain = predictor.predict(_image_bytes(arr, fmt="PNG"), include_gradcam=False)
    with_gc = predictor.predict(_image_bytes(arr, fmt="PNG"), include_gradcam=True)

    gc = with_gc["gradcam"]
    assert gc["raw_heatmap"].shape == (224, 224)
    assert gc["heatmap_finite"] is True
    assert gc["gradients_finite"] is True
    assert 0.0 <= gc["heatmap_min"] <= gc["heatmap_max"] <= 1.0
    assert gc["overlay_rgb"].shape == (224, 224, 3)

    # Prediction unchanged, hooks cleaned up, parameters unchanged
    assert plain["predicted_class_index"] == with_gc["predicted_class_index"]
    assert plain["top1_score"] == pytest.approx(with_gc["top1_score"], abs=1e-6)
    assert len(model.get_gradcam_target_layer()._forward_hooks) == 0
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(before_weights[k], v) for k, v in model.state_dict().items())

    # Invalid target class raises cleanly
    with pytest.raises(ValueError):
        predictor.gradcam_explainer.explain(torch.randn(1, 3, 224, 224), target_class=10)

    # Zero-map safety
    hm_rgb, ov_rgb = overlay_heatmap_on_rgb(
        np.zeros((32, 32, 3), dtype=np.uint8), np.zeros((32, 32), dtype=np.float32)
    )
    assert hm_rgb.shape == (32, 32, 3) and ov_rgb.shape == (32, 32, 3)


def test_frozen_model_selection_preservation_and_relative_paths() -> None:
    sel_path = PROJECT_ROOT / "outputs" / "training" / "model_selection.json"
    if not sel_path.is_file():
        pytest.skip("model_selection.json not present")
    selection = json.loads(sel_path.read_text(encoding="utf-8"))
    assert selection["selected_architecture"] == "mobilenet_v3_small"
    assert selection["selection_metric"] == "validation_macro_f1"
    assert not str(selection["selected_checkpoint"]).startswith(("/", "C:", "D:"))
