"""Artifact loading, cached predictor isolation, and category metadata for PlantCare AI."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    CLASS_MAPPING_PATH,
    DOCS_DIR,
    MANIFESTS_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    PLOTS_DIR,
    PROJECT_ROOT,
    RAW_COLOR_DIR,
)
from src.data_processing import sha256_file
from src.inference import PlantDiseasePredictor

TRAINING_OUTPUTS_DIR: Path = OUTPUTS_DIR / "training"
EVALUATION_OUTPUTS_DIR: Path = OUTPUTS_DIR / "evaluation"
DOMAIN_ADAPTATION_DIR: Path = OUTPUTS_DIR / "domain_adaptation"
DA_TRAINING_DIR: Path = DOMAIN_ADAPTATION_DIR / "training"
DA_EVALUATION_DIR: Path = DOMAIN_ADAPTATION_DIR / "evaluation"
EXTERNAL_EVAL_DIR: Path = OUTPUTS_DIR / "external_evaluation"

MODEL_CHECKPOINT_ENV_VAR: str = "PLANTCARE_MODEL_CHECKPOINT"
RAW_COLOR_DIR_ENV_VAR: str = "PLANTCARE_RAW_COLOR_DIR"
MODEL_ARTIFACTS_ENV_VAR: str = "PLANTCARE_REQUIRE_LOCAL_RAW"

DEFAULT_CHECKPOINT_PATH: Path = MODELS_DIR / "mobilenet_v3_small_best.pt"
V1_CHECKPOINT_PATH: Path = MODELS_DIR / "mobilenet_v3_small_best.pt"
V2_CHECKPOINT_PATH: Path = MODELS_DIR / "mobilenet_v3_small_v2_best.pt"


@dataclass(slots=True)
class PredictorBundle:
    """Thread-safe container wrapping the shared CPU predictor and concurrency lock."""

    predictor: PlantDiseasePredictor
    lock: threading.Lock
    checkpoint_path: Path
    checkpoint_sha256: str = ""
    model_version: str = "v1"


TOMATO_CATEGORY_INFO_VI: dict[str, dict[str, str]] = {
    "Tomato___Bacterial_spot": {
        "cause": "Vi khuẩn (chi Xanthomonas spp.)",
        "symptoms": "Đốm nhỏ sũng nước, chuyển nâu sẫm đến đen, có thể có quầng vàng mỏng xung quanh và làm rách hoặc rụng lá khi nặng.",
        "notes": "Thường phát triển thuận lợi trong điều kiện ẩm ướt kéo dài; cần tham khảo chuyên gia nông nghiệp hoặc cán bộ bảo vệ thực vật tại địa phương trước khi quyết định biện pháp canh tác.",
    },
    "Tomato___Early_blight": {
        "cause": "Nấm (Alternaria linariae / Alternaria solani)",
        "symptoms": "Đốm nâu sẫm thường xuất hiện trên lá già phía dưới, đặc trưng bởi các vòng đồng tâm giống hình bia bắn kèm mô úa vàng xung quanh.",
        "notes": "Có thể nhầm lẫn về mặt thị giác với Bệnh đốm vòng (Target Spot) trên ảnh tĩnh; chỉ xem kết quả AI là gợi ý trực quan ban đầu.",
    },
    "Tomato___Late_blight": {
        "cause": "Nấm giả / Oomycete (Phytophthora infestans)",
        "symptoms": "Vết úng nước lớn màu xanh xám đến nâu đen phát triển nhanh, viền vết bệnh không rõ và có thể thấy lớp tơ trắng ở mặt dưới lá khi ẩm cao.",
        "notes": "Là bệnh hại tiến triển nhanh trong điều kiện mát ẩm; khi nghi ngờ ngoài đồng ruộng cần kiểm tra thực địa và tham vấn chuyên gia.",
    },
    "Tomato___Leaf_Mold": {
        "cause": "Nấm (Passalora fulva / Fulvia fulva)",
        "symptoms": "Mảng vàng nhạt đến vàng tươi ở mặt trên lá, tương ứng với lớp bào tử màu ô liu đến tím xám ở mặt dưới lá.",
        "notes": "Phổ biến trong nhà kính hoặc môi trường thông thoáng kém, độ ẩm cao.",
    },
    "Tomato___Septoria_leaf_spot": {
        "cause": "Nấm (Septoria lycopersici)",
        "symptoms": "Nhiều đốm tròn nhỏ đường kính vài milimet, viền nâu sẫm và tâm xám sáng hơn, đôi khi thấy các chấm đen nhỏ ở giữa đốm.",
        "notes": "Thường bắt đầu từ các lá tầng dưới và có thể tương đồng với một số đốm lá khác khi kích thước tổn thương nhỏ.",
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "cause": "Dịch hại nhện đỏ hai chấm (Tetranychus urticae)",
        "symptoms": "Các chấm lấm tấm trắng bạc hoặc vàng li ti trên bề mặt lá do côn trùng chích hút, lá chuyển vàng đồng và khô dần khi mật độ cao.",
        "notes": "Là tổn thương do côn trùng/nhện chích hút chứ không phải bệnh do nấm hay vi khuẩn; cần quan sát trực tiếp mặt dưới lá.",
    },
    "Tomato___Target_Spot": {
        "cause": "Nấm (Corynespora cassiicola)",
        "symptoms": "Đốm hoại tử màu nâu từ nhỏ đến trung bình, đôi khi có vòng đồng tâm và dễ gây nhầm lẫn với Bệnh cháy lá sớm hoặc Đốm vi khuẩn trên ảnh lá rời.",
        "notes": "Trên tập kiểm thử PlantVillage, đây là một trong những lớp dễ bị nhầm lẫn chéo với Early Blight và Spider Mites.",
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "cause": "Virus xoăn vàng lá cà chua (TYLCV — Begomovirus)",
        "symptoms": "Lá non nhỏ lại, mép lá cong hoặc cuốn lên phía trên, phiến lá vàng giữa gân hoặc vàng mép lá và cây còi cọc.",
        "notes": "Trong thực tế truyền lây chủ yếu qua bọ phấn trắng; hình thái lá biến dạng khá đặc trưng trong bộ dữ liệu PlantVillage.",
    },
    "Tomato___Tomato_mosaic_virus": {
        "cause": "Virus khảm cà chua (ToMV — Tobamovirus)",
        "symptoms": "Mảng màu xanh đậm – xanh nhạt xen kẽ kiểu khảm trên phiến lá, đôi khi lá hơi biến dạng hoặc hẹp lại.",
        "notes": "Là lớp thiểu số ít mẫu nhất trong bộ dữ liệu (373 ảnh gốc), nên cần lưu ý hạn chế về số lượng mẫu đại diện.",
    },
    "Tomato___healthy": {
        "cause": "Không ghi nhận dấu hiệu bệnh lý trong nhãn PlantVillage",
        "symptoms": "Phiến lá màu xanh đồng đều, không có đốm hoại tử, mảng úa vàng bất thường hoặc biến dạng cuốn lá rõ rệt.",
        "notes": "Dự đoán 'Lá khỏe mạnh' trong nguyên mẫu này không thay thế kiểm tra thực địa hoặc xét nghiệm bệnh học.",
    },
}


def resolve_checkpoint_path(checkpoint_path: Path | str | None = None) -> Path:
    """Resolve active default checkpoint path respecting env override and deployment_selection.json."""
    if checkpoint_path is not None:
        return Path(checkpoint_path)
    env_override = os.environ.get(MODEL_CHECKPOINT_ENV_VAR, "").strip()
    if env_override:
        return Path(env_override)
    dep = get_deployment_selection_data()
    if dep and isinstance(dep.get("selected_checkpoint"), str):
        return PROJECT_ROOT / str(dep["selected_checkpoint"])
    return DEFAULT_CHECKPOINT_PATH


def resolve_raw_color_dir() -> Path:
    """Resolve the raw color image folder, respecting test env override."""
    env_override = os.environ.get(RAW_COLOR_DIR_ENV_VAR, "").strip()
    if env_override:
        return Path(env_override)
    return RAW_COLOR_DIR


def load_json_artifact(path: Path) -> dict[str, Any] | list[Any] | None:
    """Read a UTF-8 JSON file safely, returning None when absent."""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_csv_artifact(path: Path, **read_csv_kwargs: Any) -> pd.DataFrame | None:
    """Read a CSV file safely without coercing literal 'N/A' strings by default."""
    if not path.is_file():
        return None
    kwargs = {"keep_default_na": False}
    kwargs.update(read_csv_kwargs)
    try:
        return pd.read_csv(path, **kwargs)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return None


def compute_normalized_confusion_matrix(cm_df: pd.DataFrame) -> pd.DataFrame:
    """Return row-normalized confusion matrix percentages (0-100), handling zero rows safely."""
    numeric = cm_df.copy()
    label_col = "Unnamed: 0" if "Unnamed: 0" in numeric.columns else None
    if label_col is not None:
        numeric = numeric.set_index(label_col)
    values = numeric.to_numpy(dtype=np.float64)
    row_sums = values.sum(axis=1, keepdims=True)
    normalized = np.divide(
        values * 100.0,
        row_sums,
        out=np.zeros_like(values, dtype=np.float64),
        where=row_sums > 0.0,
    )
    return pd.DataFrame(normalized, index=numeric.index, columns=numeric.columns)


def get_class_mapping_data() -> list[dict[str, Any]] | None:
    data = load_json_artifact(CLASS_MAPPING_PATH)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("classes"), list):
        return data["classes"]
    return None


def get_split_summary_data() -> dict[str, Any] | None:
    data = load_json_artifact(MANIFESTS_DIR / "split_summary.json")
    return data if isinstance(data, dict) else None


def get_data_audit_summary_data() -> dict[str, Any] | None:
    data = load_json_artifact(OUTPUTS_DIR / "data_audit_summary.json")
    return data if isinstance(data, dict) else None


def get_dataset_statistics_data() -> dict[str, Any] | None:
    data = load_json_artifact(OUTPUTS_DIR / "dataset_statistics.json")
    return data if isinstance(data, dict) else None


def get_leakage_audit_data() -> dict[str, Any] | None:
    data = load_json_artifact(OUTPUTS_DIR / "leakage_audit_report.json")
    if isinstance(data, dict):
        return data
    split_summary = get_split_summary_data()
    if split_summary and isinstance(split_summary.get("leakage_checks"), dict):
        return {"hard_integrity_checks": split_summary["leakage_checks"]}
    return None


def get_class_weights_data() -> dict[str, Any] | None:
    data = load_json_artifact(OUTPUTS_DIR / "class_weights.json")
    return data if isinstance(data, dict) else None


def get_model_selection_data() -> dict[str, Any] | None:
    data = load_json_artifact(TRAINING_OUTPUTS_DIR / "model_selection.json")
    return data if isinstance(data, dict) else None


def get_training_summary_data() -> dict[str, Any] | None:
    data = load_json_artifact(TRAINING_OUTPUTS_DIR / "training_summary.json")
    return data if isinstance(data, dict) else None


def get_training_history_df(model_id: str) -> pd.DataFrame | None:
    if model_id == "mobilenet_v3_small":
        return load_csv_artifact(TRAINING_OUTPUTS_DIR / "mobilenet_combined_history.csv")
    if model_id == "custom_cnn":
        return load_csv_artifact(TRAINING_OUTPUTS_DIR / "custom_cnn_history.csv")
    return None


def get_evaluation_summary_data() -> dict[str, Any] | None:
    data = load_json_artifact(EVALUATION_OUTPUTS_DIR / "evaluation_summary.json")
    return data if isinstance(data, dict) else None


def get_model_comparison_test_df() -> pd.DataFrame | None:
    return load_csv_artifact(EVALUATION_OUTPUTS_DIR / "model_comparison_test.csv")


def get_classification_report_df(model_id: str) -> pd.DataFrame | None:
    filename = (
        "mobilenet_classification_report.csv"
        if model_id == "mobilenet_v3_small"
        else "custom_cnn_classification_report.csv"
    )
    return load_csv_artifact(EVALUATION_OUTPUTS_DIR / filename)


def get_confusion_matrix_df(model_id: str) -> pd.DataFrame | None:
    filename = (
        "mobilenet_confusion_matrix.csv"
        if model_id == "mobilenet_v3_small"
        else "custom_cnn_confusion_matrix.csv"
    )
    df = load_csv_artifact(EVALUATION_OUTPUTS_DIR / filename)
    if df is None:
        return None
    if "Unnamed: 0" in df.columns:
        df = df.set_index("Unnamed: 0")
    return df


def get_calibration_summary_data() -> dict[str, Any] | None:
    data = load_json_artifact(EVALUATION_OUTPUTS_DIR / "calibration_summary.json")
    return data if isinstance(data, dict) else None


def get_inference_benchmark_data() -> dict[str, Any] | None:
    data = load_json_artifact(EVALUATION_OUTPUTS_DIR / "inference_benchmark.json")
    return data if isinstance(data, dict) else None


def get_error_analysis_data() -> dict[str, Any] | None:
    data = load_json_artifact(EVALUATION_OUTPUTS_DIR / "error_analysis.json")
    return data if isinstance(data, dict) else None


def get_test_predictions_df(model_id: str) -> pd.DataFrame | None:
    filename = (
        "mobilenet_test_predictions.csv"
        if model_id == "mobilenet_v3_small"
        else "custom_cnn_test_predictions.csv"
    )
    return load_csv_artifact(EVALUATION_OUTPUTS_DIR / filename)


def get_gradcam_verification_data() -> dict[str, Any] | None:
    data = load_json_artifact(EVALUATION_OUTPUTS_DIR / "gradcam_verification.json")
    return data if isinstance(data, dict) else None


def check_raw_dataset_available() -> bool:
    """Return True only when the local color directory exists with image files."""
    raw_dir = resolve_raw_color_dir()
    if not raw_dir.is_dir():
        return False
    for entry in raw_dir.iterdir():
        if entry.is_dir():
            return True
    return False


def discover_local_sample_images(max_per_class: int = 1) -> tuple[list[dict[str, Any]], bool]:
    """Discover representative training-split local samples when raw data is present.

    Reads ``data/manifests/train.csv`` (training split only) deterministically so
    held-out test images are never mixed into interactive demo selection.
    """
    raw_dir = resolve_raw_color_dir()
    if not raw_dir.is_dir():
        return [], False

    train_df = load_csv_artifact(MANIFESTS_DIR / "train.csv")
    if train_df is None or train_df.empty:
        return [], False

    samples: list[dict[str, Any]] = []
    class_counts: dict[int, int] = {}
    class_map_by_idx = {
        int(rec["class_index"]): rec for rec in (get_class_mapping_data() or [])
    }

    ordered = train_df.sort_values(["class_index", "sample_id"], kind="mergesort")
    for _, row in ordered.iterrows():
        cls_idx = int(row["class_index"])
        if class_counts.get(cls_idx, 0) >= max_per_class:
            continue
        rel_path = str(row["relative_path"])
        # Remap prefix under active raw_color_dir cleanly for isolated testing
        rel_parts = Path(rel_path).parts
        if len(rel_parts) >= 4 and rel_parts[:3] == ("data", "raw", "color"):
            candidate_path = raw_dir.joinpath(*rel_parts[3:])
        else:
            candidate_path = PROJECT_ROOT / rel_path
        if not candidate_path.is_file():
            continue
        class_counts[cls_idx] = class_counts.get(cls_idx, 0) + 1
        cls_meta = class_map_by_idx.get(cls_idx, {})
        raw_dir_name = str(
            row.get("original_class_dir") or cls_meta.get("raw_dir_name") or ""
        )
        canonical_en = str(
            cls_meta.get("canonical_label_en") or row.get("class_label") or raw_dir_name
        )
        display_vi = str(cls_meta.get("display_label_vi") or canonical_en)
        samples.append(
            {
                "sample_id": str(row["sample_id"]),
                "class_index": cls_idx,
                "raw_dir_name": raw_dir_name,
                "canonical_label_en": canonical_en,
                "display_label_vi": display_vi,
                "relative_path": rel_path,
                "local_path": candidate_path,
                "split": "train",
            }
        )

    return samples, len(samples) > 0


def build_predictor_bundle(
    checkpoint_path: Path | str | None = None,
    model_version: str | None = None,
) -> PredictorBundle:
    """Create a thread-safe PredictorBundle, failing explicitly when weights are missing."""
    resolved = resolve_checkpoint_path(checkpoint_path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy tệp trọng số mô hình tại '{resolved}'. "
            "Ứng dụng không khởi tạo mô hình chưa huấn luyện."
        )
    ckpt_sha = sha256_file(resolved)
    predictor = PlantDiseasePredictor(checkpoint_path=resolved, device="cpu")
    inferred_ver = model_version or str(
        predictor.checkpoint_meta.get("model_version")
        or ("v2" if "v2" in resolved.name.lower() else "v1")
    )
    return PredictorBundle(
        predictor=predictor,
        lock=threading.Lock(),
        checkpoint_path=resolved,
        checkpoint_sha256=ckpt_sha,
        model_version=inferred_ver.lower(),
    )


def get_deployment_selection_data() -> dict[str, Any] | None:
    data = load_json_artifact(DOMAIN_ADAPTATION_DIR / "deployment_selection.json")
    return data if isinstance(data, dict) else None


def get_v2_evaluation_summary_data() -> dict[str, Any] | None:
    data = load_json_artifact(DA_EVALUATION_DIR / "v2_evaluation_summary.json")
    return data if isinstance(data, dict) else None


def get_v1_vs_v2_comparison_df() -> pd.DataFrame | None:
    return load_csv_artifact(DA_EVALUATION_DIR / "v1_vs_v2_comparison.csv")


def get_v1_vs_v2_overconfidence_data() -> dict[str, Any] | None:
    data = load_json_artifact(DA_EVALUATION_DIR / "v1_vs_v2_overconfidence_analysis.json")
    return data if isinstance(data, dict) else None


def get_v1_validation_baseline_data() -> dict[str, Any] | None:
    data = load_json_artifact(DA_TRAINING_DIR / "v1_validation_baseline.json")
    return data if isinstance(data, dict) else None


def get_v2_checkpoint_selection_data() -> dict[str, Any] | None:
    data = load_json_artifact(DA_TRAINING_DIR / "v2_checkpoint_selection.json")
    return data if isinstance(data, dict) else None


def get_v2_training_history_df() -> pd.DataFrame | None:
    return load_csv_artifact(DA_TRAINING_DIR / "v2_training_history.csv")


def get_v2_plantdoc_test_metrics_data() -> dict[str, Any] | None:
    data = load_json_artifact(DA_EVALUATION_DIR / "v2_plantdoc_test_metrics.json")
    return data if isinstance(data, dict) else None


def get_v1_plantdoc_test_metrics_data() -> dict[str, Any] | None:
    data = load_json_artifact(EXTERNAL_EVAL_DIR / "v1_plantdoc_test_metrics.json")
    return data if isinstance(data, dict) else None


def get_v2_plantdoc_confusion_matrix_df() -> pd.DataFrame | None:
    df = load_csv_artifact(DA_EVALUATION_DIR / "v2_plantdoc_confusion_matrix.csv")
    if df is not None and "Unnamed: 0" in df.columns:
        df = df.set_index("Unnamed: 0")
    return df


def get_v1_vs_v2_robustness_data() -> dict[str, Any] | None:
    data = load_json_artifact(DA_EVALUATION_DIR / "v1_vs_v2_robustness_comparison.json")
    return data if isinstance(data, dict) else None


def get_v2_temperature_scaling_data() -> dict[str, Any] | None:
    data = load_json_artifact(DA_EVALUATION_DIR / "v2_temperature_scaling.json")
    return data if isinstance(data, dict) else None


def get_exploratory_pilot_data() -> dict[str, Any] | None:
    data = load_json_artifact(EXTERNAL_EVAL_DIR / "v1_plantdoc_overconfidence_analysis.json")
    if isinstance(data, dict) and isinstance(data.get("exploratory_user_pilot"), dict):
        return data["exploratory_user_pilot"]
    return None


def get_external_plantdoc_split_summary_data() -> dict[str, Any] | None:
    data = load_json_artifact(MANIFESTS_DIR / "external_plantdoc_split_summary.json")
    return data if isinstance(data, dict) else None


def get_plantdoc_audit_summary_data() -> dict[str, Any] | None:
    data = load_json_artifact(EXTERNAL_EVAL_DIR / "plantdoc_audit_summary.json")
    return data if isinstance(data, dict) else None


def get_v2_training_config_data() -> dict[str, Any] | None:
    data = load_json_artifact(DA_TRAINING_DIR / "v2_training_config.json")
    return data if isinstance(data, dict) else None


def get_v2_inference_benchmark_data() -> dict[str, Any] | None:
    data = load_json_artifact(DA_EVALUATION_DIR / "v2_inference_benchmark.json")
    return data if isinstance(data, dict) else None


def get_v1_plantdoc_classification_report_df() -> pd.DataFrame | None:
    return load_csv_artifact(EXTERNAL_EVAL_DIR / "v1_plantdoc_classification_report.csv")


def get_v2_plantdoc_classification_report_df() -> pd.DataFrame | None:
    return load_csv_artifact(DA_EVALUATION_DIR / "v2_plantdoc_classification_report.csv")


def get_model_version_registry() -> list[dict[str, Any]]:
    """Return explicit V1/V2 model options honoring deployment_selection and env override."""
    env_override = os.environ.get(MODEL_CHECKPOINT_ENV_VAR, "").strip()
    if env_override:
        ov_path = Path(env_override)
        return [
            {
                "version_id": "custom",
                "display_label": "Mô hình tùy chỉnh (Env Override)",
                "path": ov_path,
                "exists": ov_path.is_file(),
                "sha256": sha256_file(ov_path) if ov_path.is_file() else "",
                "is_default": True,
                "description": "Điểm kiểm tra được chỉ định qua PLANTCARE_MODEL_CHECKPOINT.",
            }
        ]

    dep = get_deployment_selection_data()
    default_ver = str((dep or {}).get("selected_deployment_version", "v1")).lower()
    v2_accepted = bool((dep or {}).get("v2_accepted", False))

    entries = []
    v2_exists = V2_CHECKPOINT_PATH.is_file()
    v1_exists = V1_CHECKPOINT_PATH.is_file()

    if dep and (v2_exists or v2_accepted):
        entries.append(
            {
                "version_id": "v2",
                "display_label": (
                    "MobileNetV3-Small V2 (Mặc định — Domain Adaptation)"
                    if default_ver == "v2"
                    else "MobileNetV3-Small V2 (Thử nghiệm — Không chọn mặc định)"
                ),
                "path": V2_CHECKPOINT_PATH,
                "exists": v2_exists,
                "sha256": sha256_file(V2_CHECKPOINT_PATH) if v2_exists else "",
                "is_default": default_ver == "v2",
                "description": "Tinh chỉnh hỗn hợp PlantVillage + PlantDoc kèm augmentation đa tỷ lệ/nền.",
            }
        )

    entries.append(
        {
            "version_id": "v1",
            "display_label": (
                "MobileNetV3-Small V1 (Mặc định — PlantVillage)"
                if default_ver == "v1"
                else "MobileNetV3-Small V1 (Đối chứng nghiên cứu)"
            ),
            "path": V1_CHECKPOINT_PATH,
            "exists": v1_exists,
            "sha256": sha256_file(V1_CHECKPOINT_PATH) if v1_exists else "",
            "is_default": default_ver == "v1",
            "description": "Mô hình PlantVillage gốc (98.13% Test PlantVillage / 30.88% PlantDoc).",
        }
    )
    # Order so default entry appears first
    entries.sort(key=lambda e: (not e["is_default"], e["version_id"]))
    return entries


def run_locked_prediction(
    bundle: PredictorBundle,
    image_source: Path | str | bytes,
    include_gradcam: bool = True,
    target_class: int | None = None,
) -> dict[str, Any]:
    """Execute classification + Grad-CAM under the shared model lock."""
    with bundle.lock:
        return bundle.predictor.predict(
            image_source,
            include_gradcam=include_gradcam,
            target_class=target_class,
        )


def get_optional_plot_path(filename: str) -> Path | None:
    """Return plot path under outputs/plots/ if present, else None."""
    candidate = PLOTS_DIR / filename
    return candidate if candidate.is_file() else None


def get_missing_model_instructions_md() -> str:
    """Return clear Vietnamese commands for local setup and V1/V2 checkpoint reproduction."""
    return (
        "Tệp trọng số mô hình (`models/mobilenet_v3_small_v2_best.pt` hoặc "
        "`models/mobilenet_v3_small_best.pt`) hiện chưa có trong môi trường cục bộ.\n\n"
        "Để tái lập đầy đủ mô hình V1 và V2 trên CPU cục bộ, hãy chạy tuần tự các lệnh sau tại thư mục gốc dự án:\n"
        "```powershell\n"
        ".\\.venv\\Scripts\\python.exe scripts/download_dataset.py\n"
        ".\\.venv\\Scripts\\python.exe scripts/prepare_dataset.py\n"
        ".\\.venv\\Scripts\\python.exe train.py --model mobilenet_v3_small --stage frozen\n"
        ".\\.venv\\Scripts\\python.exe train.py --model mobilenet_v3_small --stage finetune\n"
        ".\\.venv\\Scripts\\python.exe scripts/download_plantdoc.py\n"
        ".\\.venv\\Scripts\\python.exe scripts/audit_and_evaluate_plantdoc.py\n"
        ".\\.venv\\Scripts\\python.exe train_domain_adaptation.py\n"
        ".\\.venv\\Scripts\\python.exe evaluate_domain_adaptation.py\n"
        "```\n"
        "Các trang **Tổng quan**, **Phân tích dữ liệu** và **Đánh giá mô hình** vẫn hoạt động đầy đủ từ các tệp tổng hợp."
    )


# ---------------------------------------------------------------------------
# Streamlit-cached wrappers
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def cached_class_mapping() -> list[dict[str, Any]] | None:
    return get_class_mapping_data()


@st.cache_data(show_spinner=False)
def cached_split_summary() -> dict[str, Any] | None:
    return get_split_summary_data()


@st.cache_data(show_spinner=False)
def cached_data_audit_summary() -> dict[str, Any] | None:
    return get_data_audit_summary_data()


@st.cache_data(show_spinner=False)
def cached_dataset_statistics() -> dict[str, Any] | None:
    return get_dataset_statistics_data()


@st.cache_data(show_spinner=False)
def cached_leakage_audit() -> dict[str, Any] | None:
    return get_leakage_audit_data()


@st.cache_data(show_spinner=False)
def cached_class_weights() -> dict[str, Any] | None:
    return get_class_weights_data()


@st.cache_data(show_spinner=False)
def cached_model_selection() -> dict[str, Any] | None:
    return get_model_selection_data()


@st.cache_data(show_spinner=False)
def cached_training_summary() -> dict[str, Any] | None:
    return get_training_summary_data()


@st.cache_data(show_spinner=False)
def cached_training_history(model_id: str) -> pd.DataFrame | None:
    return get_training_history_df(model_id)


@st.cache_data(show_spinner=False)
def cached_evaluation_summary() -> dict[str, Any] | None:
    return get_evaluation_summary_data()


@st.cache_data(show_spinner=False)
def cached_model_comparison_test() -> pd.DataFrame | None:
    return get_model_comparison_test_df()


@st.cache_data(show_spinner=False)
def cached_classification_report(model_id: str) -> pd.DataFrame | None:
    return get_classification_report_df(model_id)


@st.cache_data(show_spinner=False)
def cached_confusion_matrix(model_id: str) -> pd.DataFrame | None:
    return get_confusion_matrix_df(model_id)


@st.cache_data(show_spinner=False)
def cached_calibration_summary() -> dict[str, Any] | None:
    return get_calibration_summary_data()


@st.cache_data(show_spinner=False)
def cached_inference_benchmark() -> dict[str, Any] | None:
    return get_inference_benchmark_data()


@st.cache_data(show_spinner=False)
def cached_error_analysis() -> dict[str, Any] | None:
    return get_error_analysis_data()


@st.cache_data(show_spinner=False)
def cached_test_predictions(model_id: str) -> pd.DataFrame | None:
    return get_test_predictions_df(model_id)


@st.cache_data(show_spinner=False)
def cached_gradcam_verification() -> dict[str, Any] | None:
    return get_gradcam_verification_data()


@st.cache_data(show_spinner=False)
def cached_deployment_selection() -> dict[str, Any] | None:
    return get_deployment_selection_data()


@st.cache_data(show_spinner=False)
def cached_v2_evaluation_summary() -> dict[str, Any] | None:
    return get_v2_evaluation_summary_data()


@st.cache_data(show_spinner=False)
def cached_v1_vs_v2_comparison() -> pd.DataFrame | None:
    return get_v1_vs_v2_comparison_df()


@st.cache_data(show_spinner=False)
def cached_v1_vs_v2_overconfidence() -> dict[str, Any] | None:
    return get_v1_vs_v2_overconfidence_data()


@st.cache_data(show_spinner=False)
def cached_v1_validation_baseline() -> dict[str, Any] | None:
    return get_v1_validation_baseline_data()


@st.cache_data(show_spinner=False)
def cached_v2_checkpoint_selection() -> dict[str, Any] | None:
    return get_v2_checkpoint_selection_data()


@st.cache_data(show_spinner=False)
def cached_v2_training_history() -> pd.DataFrame | None:
    return get_v2_training_history_df()


@st.cache_data(show_spinner=False)
def cached_v2_plantdoc_test_metrics() -> dict[str, Any] | None:
    return get_v2_plantdoc_test_metrics_data()


@st.cache_data(show_spinner=False)
def cached_v1_plantdoc_test_metrics() -> dict[str, Any] | None:
    return get_v1_plantdoc_test_metrics_data()


@st.cache_data(show_spinner=False)
def cached_v2_plantdoc_confusion_matrix() -> pd.DataFrame | None:
    return get_v2_plantdoc_confusion_matrix_df()


@st.cache_data(show_spinner=False)
def cached_v1_vs_v2_robustness() -> dict[str, Any] | None:
    return get_v1_vs_v2_robustness_data()


@st.cache_data(show_spinner=False)
def cached_v2_temperature_scaling() -> dict[str, Any] | None:
    return get_v2_temperature_scaling_data()


@st.cache_data(show_spinner=False)
def cached_exploratory_pilot() -> dict[str, Any] | None:
    return get_exploratory_pilot_data()


@st.cache_data(show_spinner=False)
def cached_external_plantdoc_split_summary() -> dict[str, Any] | None:
    return get_external_plantdoc_split_summary_data()


@st.cache_data(show_spinner=False)
def cached_plantdoc_audit_summary() -> dict[str, Any] | None:
    return get_plantdoc_audit_summary_data()


@st.cache_data(show_spinner=False)
def cached_v2_training_config() -> dict[str, Any] | None:
    return get_v2_training_config_data()


@st.cache_data(show_spinner=False)
def cached_v2_inference_benchmark() -> dict[str, Any] | None:
    return get_v2_inference_benchmark_data()


@st.cache_data(show_spinner=False)
def cached_v1_plantdoc_classification_report() -> pd.DataFrame | None:
    return get_v1_plantdoc_classification_report_df()


@st.cache_data(show_spinner=False)
def cached_v2_plantdoc_classification_report() -> pd.DataFrame | None:
    return get_v2_plantdoc_classification_report_df()


@st.cache_resource(show_spinner="Đang tải mô hình MobileNetV3-Small trên CPU...")
def cached_predictor_bundle(
    resolved_checkpoint: str,
    checkpoint_sha256: str = "",
    model_version: str = "",
) -> PredictorBundle:
    """Cache the immutable model predictor and lock keyed by checkpoint path & SHA-256."""
    _ = checkpoint_sha256  # Explicitly part of cache key
    return build_predictor_bundle(
        checkpoint_path=resolved_checkpoint,
        model_version=model_version or None,
    )
