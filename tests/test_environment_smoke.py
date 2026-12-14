"""Deterministic offline smoke tests for Phase 1 environment and configuration."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.config import (
    CLASS_DISPLAY_NAMES_VI,
    DATA_DIR,
    EXPECTED_CLASS_NAMES,
    EXPECTED_NUM_CLASSES,
    PROJECT_ROOT,
    RAW_COLOR_DIR,
    SPLIT_RATIOS,
    ProjectConfig,
    get_device,
    get_device_info,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@pytest.mark.parametrize(
    "module_name",
    [
        "torch",
        "torchvision",
        "numpy",
        "pandas",
        "PIL",
        "sklearn",
        "matplotlib",
        "plotly",
        "streamlit",
        "cv2",
        "pytest",
        "tqdm",
        "imagehash",
    ],
)
def test_required_imports(module_name: str) -> None:
    """All required core libraries must import cleanly."""
    module = importlib.import_module(module_name)
    assert module is not None


def test_config_loading_and_relative_paths() -> None:
    """ProjectConfig must resolve relative paths without hardcoded drive letters."""
    cfg = ProjectConfig()
    assert cfg.project_root == PROJECT_ROOT
    assert cfg.project_root.is_dir()

    for path_attr in (
        cfg.data_dir,
        cfg.raw_data_dir,
        cfg.raw_color_dir,
        cfg.raw_metadata_dir,
        cfg.processed_data_dir,
        cfg.manifests_dir,
        cfg.models_dir,
        cfg.outputs_dir,
        cfg.plots_dir,
        cfg.assets_dir,
        cfg.docs_dir,
    ):
        assert isinstance(path_attr, Path)
        assert path_attr.resolve().is_relative_to(cfg.project_root.resolve())

    config_source = (PROJECT_ROOT / "src" / "config.py").read_text(encoding="utf-8")
    for forbidden in ("D:\\", "C:\\", "D:/", "C:/"):
        assert forbidden not in config_source


def test_device_detection() -> None:
    """Device detection helper must match torch.cuda.is_available()."""
    device = get_device()
    info = get_device_info()

    expected_type = "cuda" if torch.cuda.is_available() else "cpu"
    assert device.type == expected_type
    assert info["device"] == str(device)
    assert info["cuda_available"] is torch.cuda.is_available()
    assert int(info["cpu_threads"]) >= 1

    cpu_device = get_device(prefer_cuda=False)
    assert cpu_device.type == "cpu"


def test_pytorch_tensor_operations() -> None:
    """Deterministic PyTorch tensor creation and arithmetic must succeed."""
    torch.manual_seed(42)
    device = get_device()
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]], device=device)
    c = a @ b + 1.0
    expected = torch.tensor([[20.0, 23.0], [44.0, 51.0]], device=device)
    assert c.device.type == device.type
    assert torch.allclose(c, expected)


def test_conv2d_forward_and_backward() -> None:
    """A small Conv2d forward and backward pass must produce finite gradients."""
    torch.manual_seed(42)
    device = get_device()
    conv = nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, padding=1).to(device)
    x = torch.randn(2, 3, 32, 32, device=device)
    out = conv(x)
    assert out.shape == (2, 8, 32, 32)
    assert out.device.type == device.type

    loss = out.pow(2).mean()
    loss.backward()
    assert conv.weight.grad is not None
    assert torch.isfinite(conv.weight.grad).all()


def test_expected_label_mapping_structure() -> None:
    """Expected Tomato classes, Vietnamese labels, and split ratios must be consistent."""
    cfg = ProjectConfig()
    assert cfg.expected_num_classes == EXPECTED_NUM_CLASSES == 10
    assert len(EXPECTED_CLASS_NAMES) == EXPECTED_NUM_CLASSES

    class_to_idx = cfg.get_class_to_idx()
    idx_to_class = cfg.get_idx_to_class()
    assert len(class_to_idx) == EXPECTED_NUM_CLASSES
    assert len(idx_to_class) == EXPECTED_NUM_CLASSES

    for idx, class_name in enumerate(EXPECTED_CLASS_NAMES):
        assert class_to_idx[class_name] == idx
        assert idx_to_class[idx] == class_name
        assert class_name in CLASS_DISPLAY_NAMES_VI
        assert CLASS_DISPLAY_NAMES_VI[class_name].strip()

    assert pytest.approx(sum(SPLIT_RATIOS.values()), abs=1e-9) == 1.0


def test_dataset_directory_handling() -> None:
    """When raw Tomato dataset is present, all 10 class directories must contain images."""
    if not RAW_COLOR_DIR.exists():
        pytest.skip(f"Raw color dataset directory not present yet: {RAW_COLOR_DIR}")

    present_dirs = {p.name: p for p in RAW_COLOR_DIR.iterdir() if p.is_dir()}
    for class_name in EXPECTED_CLASS_NAMES:
        assert class_name in present_dirs, f"Missing expected class folder: {class_name}"
        image_count = sum(
            1
            for item in present_dirs[class_name].iterdir()
            if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
        )
        assert image_count > 0, f"Class folder {class_name} has no image files"


def test_provenance_file_exists_and_valid() -> None:
    """When dataset provenance JSON exists, it must record valid Phase 1 inventory fields."""
    provenance_path = DATA_DIR / "dataset_provenance.json"
    if not provenance_path.is_file():
        pytest.skip(f"Dataset provenance file not present yet: {provenance_path}")

    data = json.loads(provenance_path.read_text(encoding="utf-8"))
    assert "acquisition" in data
    assert "inventory" in data
    inventory = data["inventory"]
    assert inventory["num_class_directories"] == EXPECTED_NUM_CLASSES
    assert inventory["total_images"] > 0
