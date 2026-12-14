"""Production local inference pipeline with defensive image validation and Grad-CAM."""

from __future__ import annotations

import io
import time
import warnings
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import torch
from PIL import Image, ImageOps

from src.config import IMAGENET_MEAN, IMAGENET_STD, MODELS_DIR
from src.gradcam import GRADCAM_DISCLAIMER_VI, GradCAMExplainer, overlay_heatmap_on_rgb
from src.models import load_model_from_checkpoint
from src.transforms import get_eval_transforms

DEFAULT_MODEL_CHECKPOINT: Path = MODELS_DIR / "mobilenet_v3_small_best.pt"
MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MiB
MAX_DECODED_PIXELS: int = 25_000_000     # 25 megapixels
ALLOWED_IMAGE_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG"})

EDUCATIONAL_DISCLAIMER_VI: str = (
    "Lưu ý sử dụng học thuật: Đây là nguyên mẫu phân loại ảnh 10 nhóm lá cà chua (tập đóng) "
    "trên dữ liệu PlantVillage; không phải công cụ chẩn đoán bệnh học nông nghiệp chuyên nghiệp. "
    "Mô hình có thể gán điểm dự đoán cao cho ảnh ngoài phạm vi hoặc cây trồng khác."
)
SCORE_LABEL_VI: str = "Điểm dự đoán của mô hình"


class ImageValidationError(ValueError):
    """Raised when an uploaded or local image fails safety or format validation."""


def _read_raw_bytes(
    source: Path | str | bytes | bytearray | BinaryIO,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> tuple[bytes, str]:
    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        name = "<memory_bytes>"
    elif isinstance(source, (Path, str)):
        path = Path(source)
        if not path.is_file():
            raise ImageValidationError(f"Không tìm thấy tệp ảnh: {path.name}")
        size = path.stat().st_size
        if size == 0:
            raise ImageValidationError("Tệp ảnh rỗng (0 byte).")
        if size > max_bytes:
            raise ImageValidationError(
                f"Kích thước tệp ({size / (1024 * 1024):.2f} MB) vượt quá giới hạn "
                f"{max_bytes / (1024 * 1024):.0f} MB."
            )
        raw = path.read_bytes()
        name = path.name
    elif hasattr(source, "read"):
        if hasattr(source, "seek"):
            source.seek(0)
        raw = source.read(max_bytes + 1)
        name = str(getattr(source, "name", "<stream>"))
    else:
        raise ImageValidationError(f"Nguồn ảnh không được hỗ trợ: {type(source).__name__}")

    if len(raw) == 0:
        raise ImageValidationError("Dữ liệu ảnh rỗng (0 byte).")
    if len(raw) > max_bytes:
        raise ImageValidationError(
            f"Kích thước ảnh vượt quá giới hạn tối đa {max_bytes / (1024 * 1024):.0f} MB."
        )
    return raw, name


def validate_and_load_image(
    source: Path | str | bytes | bytearray | BinaryIO,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_pixels: int = MAX_DECODED_PIXELS,
) -> tuple[Image.Image, dict[str, Any]]:
    """Validate image bytes safely (format, size, pixel limit, EXIF) and return RGB PIL image."""
    raw_bytes, source_name = _read_raw_bytes(source, max_bytes=max_bytes)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img_format = str(img.format or "").upper()
                if img_format not in ALLOWED_IMAGE_FORMATS:
                    raise ImageValidationError(
                        f"Định dạng ảnh không được hỗ trợ ('{img_format or 'unknown'}'). "
                        "Chỉ chấp nhận JPG/JPEG hoặc PNG hợp lệ."
                    )

                width, height = img.size
                if width <= 0 or height <= 0:
                    raise ImageValidationError(f"Kích thước ảnh không hợp lệ: {width}x{height}.")
                if width * height > max_pixels:
                    raise ImageValidationError(
                        f"Số điểm ảnh ({width * height:,}) vượt quá giới hạn cho phép ({max_pixels:,})."
                    )

                img.load()
                orig_mode = str(img.mode)
                orig_size = (int(width), int(height))

                exif = img.getexif()
                orientation_tag = int(exif.get(274, 1)) if exif else 1
                transposed = ImageOps.exif_transpose(img)
                exif_applied = orientation_tag != 1

                if transposed.mode in {"RGBA", "LA"} or (
                    transposed.mode == "P" and "transparency" in transposed.info
                ):
                    rgba = transposed.convert("RGBA")
                    bg = Image.new("RGB", rgba.size, (255, 255, 255))
                    bg.paste(rgba, mask=rgba.split()[3])
                    rgb_img = bg
                else:
                    rgb_img = transposed.convert("RGB")
    except ImageValidationError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageValidationError(
            "Ảnh có kích thước giải mã quá lớn (nghi ngờ decompression bomb)."
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise ImageValidationError(f"Tệp ảnh bị hỏng hoặc không thể giải mã: {exc}") from exc

    metadata = {
        "source_name": source_name,
        "decoded_format": img_format,
        "original_mode": orig_mode,
        "original_width": orig_size[0],
        "original_height": orig_size[1],
        "oriented_width": rgb_img.width,
        "oriented_height": rgb_img.height,
        "exif_orientation_tag": orientation_tag,
        "exif_orientation_applied": exif_applied,
        "file_size_bytes": len(raw_bytes),
    }
    return rgb_img, metadata


class PlantDiseasePredictor:
    """Reusable local CPU predictor with deterministic preprocessing and optional Grad-CAM."""

    def __init__(
        self,
        checkpoint_path: Path | str = DEFAULT_MODEL_CHECKPOINT,
        device: str | torch.device = "cpu",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        self.model, self.checkpoint_meta = load_model_from_checkpoint(
            self.checkpoint_path, map_location=self.device
        )
        self.architecture = str(self.checkpoint_meta["architecture"])
        self.input_size = int(self.checkpoint_meta["input_size"])
        self.class_mapping: list[dict[str, Any]] = sorted(
            self.checkpoint_meta["class_mapping"], key=lambda r: int(r["class_index"])
        )

        norm = self.checkpoint_meta.get("normalization", {})
        mean = tuple(float(x) for x in norm.get("mean", IMAGENET_MEAN))
        std = tuple(float(x) for x in norm.get("std", IMAGENET_STD))
        self.normalization = {"mean": list(mean), "std": list(std), "source": norm.get("source", "default")}
        self.transform = get_eval_transforms(self.input_size, mean=mean, std=std)  # type: ignore[arg-type]
        self.gradcam_explainer = GradCAMExplainer(
            self.model, num_classes=len(self.class_mapping)
        )

    def get_model_metadata(self) -> dict[str, Any]:
        """Return safe, portable metadata about the loaded checkpoint."""
        return {
            "architecture": self.architecture,
            "input_size": self.input_size,
            "normalization": self.normalization,
            "training_stage": self.checkpoint_meta.get("training_stage"),
            "best_epoch": self.checkpoint_meta.get("best_epoch"),
            "best_val_macro_f1": self.checkpoint_meta.get("best_val_macro_f1"),
            "gradcam_target_layer": self.gradcam_explainer.target_layer_name,
            "num_classes": len(self.class_mapping),
        }

    def predict(
        self,
        source: Path | str | bytes | bytearray | BinaryIO,
        include_gradcam: bool = False,
        target_class: int | None = None,
    ) -> dict[str, Any]:
        """Validate, preprocess, classify, and optionally explain an input leaf image."""
        t0 = time.perf_counter()
        rgb_img, input_meta = validate_and_load_image(source)
        resized_rgb = rgb_img.resize((self.input_size, self.input_size), Image.Resampling.BILINEAR)
        tensor = self.transform(rgb_img).unsqueeze(0).to(self.device)
        t1 = time.perf_counter()

        self.model.eval()
        with torch.inference_mode():
            logits = self.model(tensor)
            scores = torch.softmax(logits, dim=1)[0].cpu().numpy()
        t2 = time.perf_counter()

        ordered_indices = np.argsort(-scores, kind="stable")
        all_scores = []
        for idx in range(len(self.class_mapping)):
            cls_rec = self.class_mapping[idx]
            all_scores.append(
                {
                    "class_index": int(idx),
                    "raw_dir_name": cls_rec["raw_dir_name"],
                    "canonical_label_en": cls_rec["canonical_label_en"],
                    "display_label_vi": cls_rec["display_label_vi"],
                    "score": float(scores[idx]),
                }
            )

        top3 = []
        for rank_idx, cls_idx in enumerate(ordered_indices[:3].tolist(), start=1):
            cls_rec = self.class_mapping[cls_idx]
            top3.append(
                {
                    "rank": rank_idx,
                    "class_index": int(cls_idx),
                    "raw_dir_name": cls_rec["raw_dir_name"],
                    "canonical_label_en": cls_rec["canonical_label_en"],
                    "display_label_vi": cls_rec["display_label_vi"],
                    "score": float(scores[cls_idx]),
                }
            )

        top1 = top3[0]
        decode_preprocess_ms = (t1 - t0) * 1000.0
        model_forward_ms = (t2 - t1) * 1000.0
        total_cls_ms = (t2 - t0) * 1000.0

        result: dict[str, Any] = {
            "predicted_class_index": top1["class_index"],
            "predicted_raw_dir": top1["raw_dir_name"],
            "predicted_label_en": top1["canonical_label_en"],
            "predicted_label_vi": top1["display_label_vi"],
            "top1_score": top1["score"],
            "score_label_vi": SCORE_LABEL_VI,
            "top3_predictions": top3,
            "all_class_scores": all_scores,
            "latency_ms": {
                "decode_preprocess_ms": round(decode_preprocess_ms, 3),
                "model_forward_ms": round(model_forward_ms, 3),
                "total_classification_ms": round(total_cls_ms, 3),
            },
            "input_metadata": input_meta,
            "model_metadata": self.get_model_metadata(),
            "disclaimer_vi": EDUCATIONAL_DISCLAIMER_VI,
        }

        if include_gradcam:
            tg0 = time.perf_counter()
            gcam = self.gradcam_explainer.explain(tensor, target_class=target_class)
            model_input_np = np.asarray(resized_rgb, dtype=np.uint8)
            heatmap_rgb, overlay_rgb = overlay_heatmap_on_rgb(model_input_np, gcam.heatmap, alpha=0.45)
            tg1 = time.perf_counter()

            target_rec = self.class_mapping[gcam.target_class]
            result["latency_ms"]["gradcam_ms"] = round((tg1 - tg0) * 1000.0, 3)
            result["gradcam"] = {
                "target_class": gcam.target_class,
                "target_label_en": target_rec["canonical_label_en"],
                "target_label_vi": target_rec["display_label_vi"],
                "target_layer_name": gcam.target_layer_name,
                "activation_shape": list(gcam.activation_shape),
                "gradients_finite": gcam.gradients_finite,
                "heatmap_finite": gcam.heatmap_finite,
                "is_nonzero_map": gcam.is_nonzero_map,
                "heatmap_min": gcam.heatmap_min,
                "heatmap_max": gcam.heatmap_max,
                "disclaimer_vi": GRADCAM_DISCLAIMER_VI,
                "raw_heatmap": gcam.heatmap,
                "model_input_rgb": model_input_np,
                "heatmap_rgb": heatmap_rgb,
                "overlay_rgb": overlay_rgb,
            }

        return result
