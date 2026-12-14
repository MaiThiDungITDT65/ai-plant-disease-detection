"""Command-line prediction and Grad-CAM explanation tool."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import DEFAULT_MODEL_CHECKPOINT, ImageValidationError, PlantDiseasePredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict tomato leaf disease category from a JPG/PNG image (offline CPU inference)."
    )
    parser.add_argument("--image", required=True, type=str, help="Path to input JPG/JPEG/PNG leaf image.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_MODEL_CHECKPOINT),
        help="Path to frozen model checkpoint (.pt).",
    )
    parser.add_argument("--gradcam", action="store_true", help="Generate Grad-CAM heatmap and overlay.")
    parser.add_argument(
        "--target-class",
        type=int,
        default=None,
        help="Optional target class index (0-9) for Grad-CAM (defaults to predicted class).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional directory to save JSON prediction and Grad-CAM images.",
    )
    parser.add_argument("--threads", type=int, default=8, help="PyTorch CPU intra-op threads.")
    parser.add_argument("--json", action="store_true", help="Print structured JSON output.")
    return parser.parse_args()


def _serialize_json_safe(result: dict[str, Any]) -> dict[str, Any]:
    out = dict(result)
    if "gradcam" in out:
        gc = dict(out["gradcam"])
        for arr_key in ("raw_heatmap", "model_input_rgb", "heatmap_rgb", "overlay_rgb"):
            gc.pop(arr_key, None)
        out["gradcam"] = gc
    return out


def main() -> None:
    args = parse_args()
    import torch

    torch.set_num_threads(max(1, int(args.threads)))

    try:
        predictor = PlantDiseasePredictor(checkpoint_path=args.checkpoint, device="cpu")
        result = predictor.predict(
            args.image,
            include_gradcam=bool(args.gradcam),
            target_class=args.target_class,
        )
    except (ImageValidationError, FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    saved_files: list[str] = []
    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(args.image).stem
        if args.gradcam and "gradcam" in result:
            gc = result["gradcam"]
            inp_path = out_dir / f"{stem}_input.png"
            hm_path = out_dir / f"{stem}_heatmap.png"
            ov_path = out_dir / f"{stem}_overlay.png"
            Image.fromarray(gc["model_input_rgb"]).save(inp_path)
            Image.fromarray(gc["heatmap_rgb"]).save(hm_path)
            Image.fromarray(gc["overlay_rgb"]).save(ov_path)
            saved_files.extend([str(inp_path), str(hm_path), str(ov_path)])

        json_path = out_dir / f"{stem}_prediction.json"
        json_path.write_text(
            json.dumps(_serialize_json_safe(result), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        saved_files.append(str(json_path))

    if args.json:
        payload = _serialize_json_safe(result)
        if saved_files:
            payload["saved_files"] = saved_files
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    print("=== KẾT QUẢ NHẬN DIỆN LÁ CÀ CHUA ===")
    print(f"Ảnh đầu vào: {args.image} ({result['input_metadata']['decoded_format']}, {result['input_metadata']['oriented_width']}x{result['input_metadata']['oriented_height']})")
    print(f"Mô hình:     {result['model_metadata']['architecture']} (input={result['model_metadata']['input_size']}x{result['model_metadata']['input_size']})")
    print(
        f"Dự đoán #1:  {result['predicted_label_vi']} ({result['predicted_label_en']}) "
        f"[class={result['predicted_class_index']}]"
    )
    print(f"{result['score_label_vi']}: {result['top1_score']:.4f} ({result['top1_score'] * 100:.2f}%)")
    print("\nTop 3 lớp cao nhất:")
    for item in result["top3_predictions"]:
        print(
            f"  #{item['rank']}: {item['display_label_vi']} ({item['canonical_label_en']}) "
            f"— {item['score']:.4f} ({item['score'] * 100:.2f}%)"
        )
    lat = result["latency_ms"]
    print(
        f"\nĐộ trễ (CPU): tiền xử lý={lat['decode_preprocess_ms']:.2f} ms | "
        f"suy luận={lat['model_forward_ms']:.2f} ms | "
        f"tổng phân loại={lat['total_classification_ms']:.2f} ms"
    )
    if "gradcam" in result:
        gc = result["gradcam"]
        print(
            f"Grad-CAM: layer={gc['target_layer_name']} | target={gc['target_label_vi']} | "
            f"gradcam_ms={lat['gradcam_ms']:.2f} ms | nonzero={gc['is_nonzero_map']}"
        )
        print(f"Giải thích Grad-CAM: {gc['disclaimer_vi']}")
    if saved_files:
        print("\nĐã lưu tệp kết quả:")
        for f in saved_files:
            print(f"  - {f}")
    print(f"\n{result['disclaimer_vi']}")


if __name__ == "__main__":
    main()
