"""Project configuration and environment device helpers.

All paths are resolved dynamically from the repository root via ``pathlib.Path``
so the codebase remains portable across machines. Hyperparameters defined here
are provisional for Phase 1 and will be finalized after the Phase 2 data audit
and Phase 3 training experiments.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

# Relative project root resolution (no hardcoded machine-specific paths)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
RAW_COLOR_DIR: Path = RAW_DATA_DIR / "color"
RAW_METADATA_DIR: Path = RAW_DATA_DIR / "metadata"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MANIFESTS_DIR: Path = DATA_DIR / "manifests"

MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
PLOTS_DIR: Path = OUTPUTS_DIR / "plots"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

# Provisional experimental defaults (subject to Phase 2 audit & Phase 3 tuning)
RANDOM_SEED: int = 42
EXPECTED_NUM_CLASSES: int = 10

EXPECTED_CLASS_NAMES: tuple[str, ...] = (
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
)

CANONICAL_CLASS_LABELS_EN: dict[str, str] = {
    "Tomato___Bacterial_spot": "Bacterial Spot",
    "Tomato___Early_blight": "Early Blight",
    "Tomato___Late_blight": "Late Blight",
    "Tomato___Leaf_Mold": "Leaf Mold",
    "Tomato___Septoria_leaf_spot": "Septoria Leaf Spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Spider Mites",
    "Tomato___Target_Spot": "Target Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Tomato Yellow Leaf Curl Virus",
    "Tomato___Tomato_mosaic_virus": "Tomato Mosaic Virus",
    "Tomato___healthy": "Healthy",
}

CLASS_DISPLAY_NAMES_VI: dict[str, str] = {
    "Tomato___Bacterial_spot": "Đốm vi khuẩn",
    "Tomato___Early_blight": "Bệnh cháy lá sớm",
    "Tomato___Late_blight": "Bệnh mốc sương",
    "Tomato___Leaf_Mold": "Bệnh mốc lá",
    "Tomato___Septoria_leaf_spot": "Đốm lá Septoria",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Tổn thương do nhện đỏ",
    "Tomato___Target_Spot": "Bệnh đốm vòng",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Virus xoăn vàng lá cà chua",
    "Tomato___Tomato_mosaic_virus": "Virus khảm cà chua",
    "Tomato___healthy": "Lá khỏe mạnh",
}

CLASS_MAPPING_PATH: Path = MANIFESTS_DIR / "class_mapping.json"

SPLIT_RATIOS: dict[str, float] = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

# Provisional training parameters (subject to Phase 3 DataLoader/step benchmarks)
CUSTOM_CNN_IMAGE_SIZE: int = 160
MOBILENET_IMAGE_SIZE: int = 224
IMAGE_SIZE: int = 224
BATCH_SIZE: int = 32
NUM_WORKERS: int = 0  # Windows-safe provisional default

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(slots=True)
class ProjectConfig:
    """Central configuration container for paths and provisional settings."""

    project_root: Path = PROJECT_ROOT
    data_dir: Path = DATA_DIR
    raw_data_dir: Path = RAW_DATA_DIR
    raw_color_dir: Path = RAW_COLOR_DIR
    raw_metadata_dir: Path = RAW_METADATA_DIR
    processed_data_dir: Path = PROCESSED_DATA_DIR
    manifests_dir: Path = MANIFESTS_DIR
    models_dir: Path = MODELS_DIR
    outputs_dir: Path = OUTPUTS_DIR
    plots_dir: Path = PLOTS_DIR
    assets_dir: Path = ASSETS_DIR
    docs_dir: Path = DOCS_DIR

    random_seed: int = RANDOM_SEED
    expected_num_classes: int = EXPECTED_NUM_CLASSES
    expected_class_names: tuple[str, ...] = EXPECTED_CLASS_NAMES
    canonical_class_labels_en: dict[str, str] = field(
        default_factory=lambda: dict(CANONICAL_CLASS_LABELS_EN)
    )
    class_display_names_vi: dict[str, str] = field(
        default_factory=lambda: dict(CLASS_DISPLAY_NAMES_VI)
    )
    split_ratios: dict[str, float] = field(default_factory=lambda: dict(SPLIT_RATIOS))

    # Provisional hyperparameters
    custom_cnn_image_size: int = CUSTOM_CNN_IMAGE_SIZE
    mobilenet_image_size: int = MOBILENET_IMAGE_SIZE
    image_size: int = IMAGE_SIZE
    batch_size: int = BATCH_SIZE
    num_workers: int = NUM_WORKERS
    imagenet_mean: tuple[float, float, float] = IMAGENET_MEAN
    imagenet_std: tuple[float, float, float] = IMAGENET_STD

    def get_class_to_idx(self) -> dict[str, int]:
        """Return deterministic mapping from raw class directory name to index."""
        return {name: idx for idx, name in enumerate(self.expected_class_names)}

    def get_idx_to_class(self) -> dict[int, str]:
        """Return deterministic mapping from integer class index to raw class name."""
        return {idx: name for idx, name in enumerate(self.expected_class_names)}

    def ensure_directories(self) -> None:
        """Create standard project directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.raw_data_dir,
            self.raw_color_dir,
            self.raw_metadata_dir,
            self.processed_data_dir,
            self.manifests_dir,
            self.models_dir,
            self.outputs_dir,
            self.plots_dir,
            self.assets_dir,
            self.docs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def build_class_mapping_records() -> list[dict[str, Any]]:
    """Build deterministic machine-readable mapping records for the 10 Tomato classes."""
    records: list[dict[str, Any]] = []
    for idx, raw_dir_name in enumerate(EXPECTED_CLASS_NAMES):
        records.append(
            {
                "class_index": idx,
                "raw_dir_name": raw_dir_name,
                "canonical_label_en": CANONICAL_CLASS_LABELS_EN[raw_dir_name],
                "display_label_vi": CLASS_DISPLAY_NAMES_VI[raw_dir_name],
            }
        )
    return records


def save_class_mapping(path: Path = CLASS_MAPPING_PATH) -> Path:
    """Persist the explicit class mapping to JSON and return the written path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "num_classes": EXPECTED_NUM_CLASSES,
        "classes": build_class_mapping_records(),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_class_mapping(path: Path = CLASS_MAPPING_PATH) -> list[dict[str, Any]]:
    """Load the persisted class mapping records from JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload["classes"])


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return the active PyTorch execution device (CUDA if available and preferred, else CPU)."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_device_info(prefer_cuda: bool = True) -> dict[str, Any]:
    """Return structured diagnostics about the current PyTorch execution device."""
    cuda_available = bool(torch.cuda.is_available())
    device = get_device(prefer_cuda=prefer_cuda)
    device_count = int(torch.cuda.device_count()) if cuda_available else 0

    if device.type == "cuda" and device_count > 0:
        device_name = torch.cuda.get_device_name(0)
    else:
        device_name = "CPU"

    return {
        "device": str(device),
        "cuda_available": cuda_available,
        "device_count": device_count,
        "device_name": device_name,
        "cpu_threads": int(torch.get_num_threads()),
    }
