"""Mixed-domain data preparation, robustness augmentations, validation baseline, and V2 training engine."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image, ImageOps
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (
    CLASS_MAPPING_PATH,
    DATA_DIR,
    EXPECTED_NUM_CLASSES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MANIFESTS_DIR,
    MOBILENET_IMAGE_SIZE,
    MODELS_DIR,
    OUTPUTS_DIR,
    PLOTS_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    load_class_mapping,
)
from src.data_processing import sha256_file
from src.metrics import compute_classification_metrics
from src.models import (
    MOBILENET_PRETRAINED_WEIGHTS_ID,
    MobileNetV3SmallClassifier,
    count_parameters,
    describe_architecture,
    load_model_from_checkpoint,
)
from src.trainer import configure_cpu_threads, set_seed
from src.transforms import get_eval_transforms

DA_ROOT_DIR: Path = OUTPUTS_DIR / "domain_adaptation"
DA_TRAINING_DIR: Path = DA_ROOT_DIR / "training"
DA_EVALUATION_DIR: Path = DA_ROOT_DIR / "evaluation"
PLANTDOC_CACHE_1024_DIR: Path = DATA_DIR / "external" / "plantdoc_cache_1024"
V2_CHECKPOINTS_DIR: Path = MODELS_DIR / "checkpoints"
REPRODUCTIONS_OUTPUTS_DIR: Path = OUTPUTS_DIR / "reproductions"
REPRODUCTIONS_MODELS_DIR: Path = MODELS_DIR / "reproductions"

V1_CHECKPOINT_PATH: Path = MODELS_DIR / "mobilenet_v3_small_best.pt"
V2_BEST_CHECKPOINT_PATH: Path = MODELS_DIR / "mobilenet_v3_small_v2_best.pt"
EXPECTED_V1_SHA256: str = "038a59c326667e0387ae8fbbf857550d8611c1a4129abca41909990d8b097af5"
EXPECTED_CUSTOM_CNN_SHA256: str = "1b55ec1e745bc9e764fb27bf36947a6c8ae8b51f175063d55063f7847b350127"

PV_VAL_FLOOR: float = 0.94


def verify_phase65b_frozen_artifacts() -> dict[str, Any]:
    """Verify integrity of V1, Custom CNN, PV frozen manifests, and PlantDoc frozen manifests."""
    pv_split_summary = json.loads((MANIFESTS_DIR / "split_summary.json").read_text(encoding="utf-8"))
    ext_split_summary = json.loads(
        (MANIFESTS_DIR / "external_plantdoc_split_summary.json").read_text(encoding="utf-8")
    )

    v1_sha = sha256_file(V1_CHECKPOINT_PATH)
    cnn_sha = sha256_file(MODELS_DIR / "custom_cnn_best.pt")
    if v1_sha != EXPECTED_V1_SHA256:
        raise AssertionError(f"V1 checkpoint SHA-256 mismatch: {v1_sha} != {EXPECTED_V1_SHA256}")
    if cnn_sha != EXPECTED_CUSTOM_CNN_SHA256:
        raise AssertionError(f"Custom CNN SHA-256 mismatch: {cnn_sha} != {EXPECTED_CUSTOM_CNN_SHA256}")

    pv_shas: dict[str, str] = {}
    for fname in ("class_mapping.json", "train.csv", "val.csv", "test.csv"):
        actual = sha256_file(MANIFESTS_DIR / fname)
        expected = pv_split_summary["checksums_sha256"][fname]
        if actual != expected:
            raise AssertionError(f"PV manifest mismatch for {fname}: {actual} != {expected}")
        pv_shas[fname] = actual

    ext_shas: dict[str, str] = {}
    for fname in (
        "external_plantdoc_class_mapping.json",
        "external_plantdoc_manifest.csv",
        "external_plantdoc_train.csv",
        "external_plantdoc_val.csv",
        "external_plantdoc_test.csv",
    ):
        actual = sha256_file(MANIFESTS_DIR / fname)
        expected = ext_split_summary["checksums_sha256"][fname]
        if actual != expected:
            raise AssertionError(f"PlantDoc manifest mismatch for {fname}: {actual} != {expected}")
        ext_shas[fname] = actual

    orig_sel_path = OUTPUTS_DIR / "training" / "model_selection.json"
    orig_sel = json.loads(orig_sel_path.read_text(encoding="utf-8"))
    if orig_sel.get("checkpoint_sha256") != EXPECTED_V1_SHA256:
        raise AssertionError("Original model_selection.json does not match V1 checksum.")

    # Guard against any test contamination inside train/val manifests
    for fname, forbidden in (
        ("train.csv", {"test", "val"}),
        ("val.csv", {"test", "train"}),
        ("external_plantdoc_train.csv", {"test", "val"}),
        ("external_plantdoc_val.csv", {"test", "train"}),
    ):
        df = pd.read_csv(MANIFESTS_DIR / fname, keep_default_na=False)
        split_col = "split" if "split" in df.columns else "assigned_split"
        found = set(df[split_col].astype(str).str.lower())
        if found & forbidden:
            raise AssertionError(f"Contaminated splits {found & forbidden} found in {fname}")

    return {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "v1_checkpoint_sha256": v1_sha,
        "custom_cnn_checkpoint_sha256": cnn_sha,
        "original_model_selection_sha256": sha256_file(orig_sel_path),
        "plantvillage_checksums": pv_shas,
        "plantdoc_checksums": ext_shas,
    }


def _verify_frozen_manifests_and_splits() -> tuple[dict[str, str], dict[str, str]]:
    """Verify frozen PlantVillage & PlantDoc manifest checksums and split non-contamination."""
    pv_split_summary = json.loads((MANIFESTS_DIR / "split_summary.json").read_text(encoding="utf-8"))
    ext_split_summary = json.loads(
        (MANIFESTS_DIR / "external_plantdoc_split_summary.json").read_text(encoding="utf-8")
    )

    pv_shas: dict[str, str] = {}
    for fname in ("class_mapping.json", "train.csv", "val.csv", "test.csv"):
        actual = sha256_file(MANIFESTS_DIR / fname)
        expected = pv_split_summary["checksums_sha256"][fname]
        if actual != expected:
            raise AssertionError(f"PV manifest mismatch for {fname}: {actual} != {expected}")
        pv_shas[fname] = actual

    ext_shas: dict[str, str] = {}
    for fname in (
        "external_plantdoc_class_mapping.json",
        "external_plantdoc_manifest.csv",
        "external_plantdoc_train.csv",
        "external_plantdoc_val.csv",
        "external_plantdoc_test.csv",
    ):
        actual = sha256_file(MANIFESTS_DIR / fname)
        expected = ext_split_summary["checksums_sha256"][fname]
        if actual != expected:
            raise AssertionError(f"PlantDoc manifest mismatch for {fname}: {actual} != {expected}")
        ext_shas[fname] = actual

    for fname, forbidden in (
        ("train.csv", {"test", "val"}),
        ("val.csv", {"test", "train"}),
        ("external_plantdoc_train.csv", {"test", "val"}),
        ("external_plantdoc_val.csv", {"test", "train"}),
    ):
        df = pd.read_csv(MANIFESTS_DIR / fname, keep_default_na=False)
        split_col = "split" if "split" in df.columns else "assigned_split"
        found = set(df[split_col].astype(str).str.lower())
        if found & forbidden:
            raise AssertionError(f"Contaminated splits {found & forbidden} found in {fname}")

    return pv_shas, ext_shas


def _validate_manifest_checksums_subset(
    recorded: dict[str, Any] | None,
    pv_shas: dict[str, str],
) -> None:
    if not isinstance(recorded, dict) or not recorded:
        raise ValueError("Checkpoint is missing required 'manifest_checksums' metadata.")
    for key in ("train.csv", "val.csv", "class_mapping.json", "test.csv"):
        if key in recorded and str(recorded[key]) != pv_shas[key]:
            raise ValueError(
                f"Checkpoint manifest checksum mismatch for '{key}': {recorded[key]} != {pv_shas[key]}"
            )
    if not any(k in recorded for k in ("train.csv", "val.csv", "pv_train", "pv_val")):
        raise ValueError("Checkpoint 'manifest_checksums' lacks recognized train/val manifest checksum entries.")


def validate_reproduction_v1_checkpoint(
    checkpoint_path: Path | str,
    expected_sha256: str | None = None,
    v1_selection_json: Path | str | None = None,
) -> dict[str, Any]:
    """Strictly validate a locally reproduced V1 checkpoint without trusting hardcoded original hashes."""
    ckpt = Path(checkpoint_path)
    pv_shas, _ = _verify_frozen_manifests_and_splits()
    _, meta = load_model_from_checkpoint(ckpt, map_location="cpu")

    if str(meta.get("architecture", "")).lower() != "mobilenet_v3_small":
        raise ValueError(f"Expected mobilenet_v3_small checkpoint, got {meta.get('architecture')!r}")
    if int(meta.get("input_size", 0)) != MOBILENET_IMAGE_SIZE:
        raise ValueError(f"Expected input_size={MOBILENET_IMAGE_SIZE}, got {meta.get('input_size')!r}")

    expected_mapping = sorted(load_class_mapping(CLASS_MAPPING_PATH), key=lambda r: int(r["class_index"]))
    actual_mapping = sorted(meta.get("class_mapping", []), key=lambda r: int(r["class_index"]))
    for exp_row, act_row in zip(expected_mapping, actual_mapping):
        for field in ("class_index", "raw_dir_name", "canonical_label_en", "display_label_vi"):
            if exp_row.get(field) != act_row.get(field):
                raise ValueError(
                    f"Checkpoint class_mapping mismatch at field '{field}': {act_row.get(field)!r} != {exp_row.get(field)!r}"
                )

    norm = meta.get("normalization")
    if not isinstance(norm, dict):
        raise ValueError("Checkpoint is missing 'normalization' preprocessing metadata.")
    mean_vals = [float(x) for x in norm.get("mean", [])]
    std_vals = [float(x) for x in norm.get("std", [])]
    if len(mean_vals) != 3 or len(std_vals) != 3:
        raise ValueError("Checkpoint normalization must provide 3-channel mean and std.")
    if not (np.allclose(mean_vals, IMAGENET_MEAN, atol=1e-4) and np.allclose(std_vals, IMAGENET_STD, atol=1e-4)):
        raise ValueError("Checkpoint normalization does not match expected ImageNet mean/std.")

    _validate_manifest_checksums_subset(meta.get("manifest_checksums"), pv_shas)

    actual_sha = sha256_file(ckpt)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise AssertionError(
            f"Reproduced V1 checkpoint SHA-256 mismatch: {actual_sha} != {expected_sha256}"
        )

    sel_sha_verified: str | None = None
    if v1_selection_json is not None:
        sel_path = Path(v1_selection_json)
        if not sel_path.is_file():
            raise FileNotFoundError(f"V1 selection provenance JSON not found: {sel_path}")
        sel_obj = json.loads(sel_path.read_text(encoding="utf-8"))
        recorded_sel_sha = sel_obj.get("checkpoint_sha256")
        if not recorded_sel_sha or str(recorded_sel_sha) != actual_sha:
            raise AssertionError(
                f"V1 checkpoint SHA-256 ({actual_sha}) does not match provenance file '{sel_path}' ({recorded_sel_sha})."
            )
        sel_sha_verified = str(sel_path)

    return {
        "checkpoint_path": str(ckpt),
        "checkpoint_sha256": actual_sha,
        "architecture": "mobilenet_v3_small",
        "input_size": MOBILENET_IMAGE_SIZE,
        "v1_selection_json_verified": sel_sha_verified,
    }


def verify_domain_adaptation_artifacts(
    reproduction_mode: bool = False,
    parent_v1_checkpoint: Path | str | None = None,
    expected_parent_sha256: str | None = None,
    v1_selection_json: Path | str | None = None,
) -> dict[str, Any]:
    """Verify frozen artifacts in strict original mode OR provenance-validated reproduction mode."""
    if not reproduction_mode:
        orig = verify_phase65b_frozen_artifacts()
        return {"experiment_mode": "original_published", **orig}

    pv_shas, ext_shas = _verify_frozen_manifests_and_splits()
    v1_path = Path(parent_v1_checkpoint) if parent_v1_checkpoint is not None else V1_CHECKPOINT_PATH
    v1_info = validate_reproduction_v1_checkpoint(
        checkpoint_path=v1_path,
        expected_sha256=expected_parent_sha256,
        v1_selection_json=v1_selection_json,
    )
    return {
        "experiment_mode": "reproduction",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "v1_checkpoint_path": v1_info["checkpoint_path"],
        "v1_checkpoint_sha256": v1_info["checkpoint_sha256"],
        "v1_selection_json_verified": v1_info["v1_selection_json_verified"],
        "plantvillage_checksums": pv_shas,
        "plantdoc_checksums": ext_shas,
    }


def _resolve_reproduction_dirs(
    reproduction_run_id: str | None = None,
    output_dir: Path | str | None = None,
) -> tuple[Path, Path, Path, Path, Path]:
    """Resolve completely isolated output & checkpoint directories for reproduction mode."""
    run_id = (reproduction_run_id or "").strip() or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    safe_id = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in run_id)
    da_root = Path(output_dir) if output_dir is not None else (REPRODUCTIONS_OUTPUTS_DIR / safe_id / "domain_adaptation")
    da_train = da_root / "training"
    da_eval = da_root / "evaluation"
    plots_dir = da_root / "plots"
    ckpt_dir = REPRODUCTIONS_MODELS_DIR / safe_id

    for candidate, protected in (
        (da_root, DA_ROOT_DIR),
        (da_train, DA_TRAINING_DIR),
        (da_eval, DA_EVALUATION_DIR),
        (plots_dir, PLOTS_DIR),
    ):
        if candidate.resolve() == protected.resolve():
            raise ValueError(
                f"Reproduction output path '{candidate}' must not collide with original published directory '{protected}'."
            )
    return da_root, da_train, da_eval, plots_dir, ckpt_dir


def prepare_external_train_cache(
    max_edge: int = 1024,
    cache_dir: Path = PLANTDOC_CACHE_1024_DIR,
) -> dict[str, Any]:
    """Create EXIF-corrected RGB <=1024px local cache ONLY for PlantDoc train & val manifests."""
    DA_ROOT_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_resolved = cache_dir.resolve()

    summary_rows: dict[str, dict[str, int]] = {}
    downscaled_count = 0
    copied_unscaled_count = 0
    mapping_by_id: dict[str, str] = {}

    for split_name, manifest_name in (
        ("train", "external_plantdoc_train.csv"),
        ("val", "external_plantdoc_val.csv"),
    ):
        df = pd.read_csv(MANIFESTS_DIR / manifest_name, keep_default_na=False)
        # Double-check zero test entries
        if (df["assigned_split"].astype(str).str.lower() == "test").any():
            raise ValueError(f"Refusing to cache held-out test images from {manifest_name}")

        split_out = cache_dir / split_name
        split_out.mkdir(parents=True, exist_ok=True)
        for _, row in df.iterrows():
            sid = str(row["sample_id"])
            src_path = PROJECT_ROOT / str(row["relative_path"])
            dst_path = (split_out / f"{sid}.jpg").resolve()
            if not dst_path.is_relative_to(cache_resolved):
                raise RuntimeError(f"Cache path traversal blocked: {dst_path}")

            if not dst_path.is_file():
                with Image.open(src_path) as pil_img:
                    transposed = ImageOps.exif_transpose(pil_img)
                    rgb_img = transposed.convert("RGB")
                    w, h = rgb_img.size
                    longest = max(w, h)
                    if longest > max_edge:
                        scale = max_edge / float(longest)
                        nw = max(1, int(round(w * scale)))
                        nh = max(1, int(round(h * scale)))
                        rgb_img = rgb_img.resize((nw, nh), Image.Resampling.LANCZOS)
                        downscaled_count += 1
                    else:
                        copied_unscaled_count += 1
                    rgb_img.save(dst_path, format="JPEG", quality=95)
            mapping_by_id[sid] = dst_path.relative_to(PROJECT_ROOT).as_posix()

        summary_rows[split_name] = {
            "count": int(len(df)),
            "unique_classes": int(df["class_index"].nunique()),
        }

    # Verify external class mapping uncertainty documentation
    ext_map = json.loads(
        (MANIFESTS_DIR / "external_plantdoc_class_mapping.json").read_text(encoding="utf-8")
    )
    uncertain_notes = [
        {
            "external_folder_name": m["external_folder_name"],
            "class_index": m["class_index"],
            "mapping_confidence": m["mapping_confidence"],
            "notes": m["notes"],
        }
        for m in ext_map["mappings"]
        if m["mapping_confidence"] != "direct"
    ]

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "max_edge_px": max_edge,
        "test_set_excluded": True,
        "splits_cached": summary_rows,
        "downscaled_images_written": downscaled_count,
        "unscaled_images_written": copied_unscaled_count,
        "class_mapping_uncertainties": uncertain_notes,
        "sample_cache_paths": mapping_by_id,
    }
    (DA_ROOT_DIR / "external_cache_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def _load_external_cache_lookup() -> dict[str, Path]:
    cache_json = DA_ROOT_DIR / "external_cache_summary.json"
    if not cache_json.is_file():
        prepare_external_train_cache()
    data = json.loads(cache_json.read_text(encoding="utf-8"))
    return {sid: PROJECT_ROOT / rel for sid, rel in data["sample_cache_paths"].items()}


def _replace_pv_background_safe(
    rgb_img: Image.Image,
    rng: np.random.Generator,
) -> Image.Image:
    """Apply conservative foreground mask background diversification preserving lesion areas."""
    arr = np.asarray(rgb_img, dtype=np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Separate studio neutral/dark backdrop from leaf foreground (including pale/yellow/brown lesions)
    fg = ((sat >= 24) & (val >= 22)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)

    fg_frac = float((fg > 0).mean())
    if fg_frac < 0.10 or fg_frac > 0.96:
        return rgb_img

    h, w = fg.shape
    grid = rng.integers(35, 165, size=(12, 12, 3), dtype=np.uint8)
    # Randomize field/soil/sky tint neutrally (independent of label)
    mode = int(rng.integers(0, 3))
    if mode == 0:  # Soil / bark tones
        grid[:, :, 0] = np.clip(grid[:, :, 0] * 0.65 + 40, 0, 255).astype(np.uint8)
        grid[:, :, 1] = np.clip(grid[:, :, 1] * 0.55 + 25, 0, 255).astype(np.uint8)
        grid[:, :, 2] = np.clip(grid[:, :, 2] * 0.40 + 15, 0, 255).astype(np.uint8)
    elif mode == 1:  # Blurred foliage tones
        grid[:, :, 0] = np.clip(grid[:, :, 0] * 0.45 + 20, 0, 255).astype(np.uint8)
        grid[:, :, 1] = np.clip(grid[:, :, 1] * 0.80 + 30, 0, 255).astype(np.uint8)
        grid[:, :, 2] = np.clip(grid[:, :, 2] * 0.35 + 15, 0, 255).astype(np.uint8)
    bg = cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR)
    bg = cv2.GaussianBlur(bg, (9, 9), 0)

    alpha = cv2.GaussianBlur(fg.astype(np.float32) / 255.0, (5, 5), 0)[..., None]
    out = (arr.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)
    return Image.fromarray(out)


def _zoom_out_place(
    rgb_img: Image.Image,
    rng: np.random.Generator,
    scale_range: tuple[float, float] = (0.55, 0.88),
) -> Image.Image:
    """Explicit zoom-out + placement transform simulating smaller leaf occupancy in frame."""
    w, h = rgb_img.size
    scale = float(rng.uniform(scale_range[0], scale_range[1]))
    nw = max(32, int(round(w * scale)))
    nh = max(32, int(round(h * scale)))
    resized = rgb_img.resize((nw, nh), Image.Resampling.BILINEAR)

    bg_type = int(rng.integers(0, 3))
    if bg_type == 0:
        # Cluttered blurred soil/foliage canvas
        grid = rng.integers(35, 160, size=(12, 12, 3), dtype=np.uint8)
        grid[:, :, 1] = np.clip(grid[:, :, 1] * 0.75 + 25, 0, 255).astype(np.uint8)
        canvas_arr = cv2.GaussianBlur(
            cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR), (9, 9), 0
        )
        canvas = Image.fromarray(canvas_arr)
    elif bg_type == 1:
        # Random muted neutral tone
        tone = tuple(int(v) for v in rng.integers(55, 185, size=3))
        canvas = Image.new("RGB", (w, h), tone)
    else:
        # Edge-reflection border padding
        arr = np.asarray(rgb_img, dtype=np.uint8)
        mean_color = tuple(int(round(v)) for v in arr.mean(axis=(0, 1)))
        canvas = Image.new("RGB", (w, h), mean_color)

    max_x = max(0, w - nw)
    max_y = max(0, h - nh)
    ox = int(rng.integers(0, max_x + 1))
    oy = int(rng.integers(0, max_y + 1))
    canvas.paste(resized, (ox, oy))
    return canvas


def _random_jpeg_compress(
    rgb_img: Image.Image,
    rng: np.random.Generator,
    quality_range: tuple[int, int] = (45, 95),
) -> Image.Image:
    q = int(rng.integers(quality_range[0], quality_range[1] + 1))
    buf = io.BytesIO()
    rgb_img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


class PlantVillageRobustTransform:
    """Train-only robustness augmentation for studio PlantVillage images."""

    def __init__(self, image_size: int = MOBILENET_IMAGE_SIZE, seed: int = RANDOM_SEED) -> None:
        self.image_size = int(image_size)
        self.rng = np.random.default_rng(seed)
        self.spatial_photometric = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    size=(self.image_size, self.image_size),
                    scale=(0.65, 1.0),
                    ratio=(0.82, 1.22),
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.3),
                transforms.RandomAffine(degrees=20, translate=(0.06, 0.06)),
                transforms.RandomApply(
                    [transforms.RandomPerspective(distortion_scale=0.12, p=1.0)], p=0.25
                ),
                transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.15, hue=0.02),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.15
                ),
            ]
        )
        self.to_tensor_norm = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
        )

    def apply_pil_only(self, img: Image.Image) -> Image.Image:
        out = img
        if float(self.rng.random()) < 0.35:
            out = _replace_pv_background_safe(out, self.rng)
        if float(self.rng.random()) < 0.45:
            out = _zoom_out_place(out, self.rng, scale_range=(0.55, 0.88))
        out = self.spatial_photometric(out)
        if float(self.rng.random()) < 0.25:
            out = _random_jpeg_compress(out, self.rng, quality_range=(45, 95))
        return out

    def __call__(self, img: Image.Image) -> torch.Tensor:
        return self.to_tensor_norm(self.apply_pil_only(img))


class PlantDocRobustTransform:
    """Train-only moderate augmentation preserving field symptoms on PlantDoc images."""

    def __init__(self, image_size: int = MOBILENET_IMAGE_SIZE, seed: int = RANDOM_SEED + 1) -> None:
        self.image_size = int(image_size)
        self.rng = np.random.default_rng(seed)
        self.spatial_photometric = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    size=(self.image_size, self.image_size),
                    scale=(0.72, 1.0),
                    ratio=(0.82, 1.22),
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=15, translate=(0.05, 0.05)),
                transforms.RandomApply(
                    [transforms.RandomPerspective(distortion_scale=0.10, p=1.0)], p=0.20
                ),
                transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.12, hue=0.015),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))], p=0.10
                ),
            ]
        )
        self.to_tensor_norm = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
        )

    def apply_pil_only(self, img: Image.Image) -> Image.Image:
        out = self.spatial_photometric(img)
        if float(self.rng.random()) < 0.20:
            out = _random_jpeg_compress(out, self.rng, quality_range=(50, 95))
        return out

    def __call__(self, img: Image.Image) -> torch.Tensor:
        return self.to_tensor_norm(self.apply_pil_only(img))


AUGMENTATION_SPEC: dict[str, Any] = {
    "plantvillage_train": {
        "background_diversification_prob": 0.35,
        "zoom_out_placement_prob": 0.45,
        "zoom_out_scale_range": [0.55, 0.88],
        "random_resized_crop_scale": [0.65, 1.0],
        "random_resized_crop_ratio": [0.82, 1.22],
        "hflip_prob": 0.5,
        "vflip_prob": 0.3,
        "affine_degrees": 20,
        "affine_translate": [0.06, 0.06],
        "perspective_distortion_prob": [0.12, 0.25],
        "color_jitter": {"brightness": 0.22, "contrast": 0.22, "saturation": 0.15, "hue": 0.02},
        "gaussian_blur_prob": 0.15,
        "jpeg_compression_quality_prob": [[45, 95], 0.25],
    },
    "plantdoc_train": {
        "random_resized_crop_scale": [0.72, 1.0],
        "random_resized_crop_ratio": [0.82, 1.22],
        "hflip_prob": 0.5,
        "affine_degrees": 15,
        "affine_translate": [0.05, 0.05],
        "perspective_distortion_prob": [0.10, 0.20],
        "color_jitter": {"brightness": 0.18, "contrast": 0.18, "saturation": 0.12, "hue": 0.015},
        "gaussian_blur_prob": 0.10,
        "jpeg_compression_quality_prob": [[50, 95], 0.20],
    },
    "validation_and_test": "Deterministic Resize((224, 224)) + ToTensor + Normalize(IMAGENET_MEAN, IMAGENET_STD)",
}


def build_mixed_domain_epoch_samples(
    epoch: int,
    pv_train_df: pd.DataFrame,
    pd_train_df: pd.DataFrame,
    seed: int = RANDOM_SEED,
    pv_draws_per_class: int = 320,
    pd_repeat_default: int = 6,
    pd_spider_cap: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build reproducible balanced 50% PV / 50% PD training draws for one epoch."""
    if (pv_train_df.get("split", pd.Series(dtype=str)).astype(str).str.lower() == "test").any():
        raise ValueError("Refusing PlantVillage test samples inside mixed-domain training.")
    if (
        pd_train_df.get("assigned_split", pd.Series(dtype=str)).astype(str).str.lower() == "test"
    ).any():
        raise ValueError("Refusing PlantDoc test samples inside mixed-domain training.")

    pv_draws: list[dict[str, Any]] = []
    unique_pv_ids: set[str] = set()

    # Deterministic per-class stratified rotation across all 12,699 PV train images
    for cls_idx in range(EXPECTED_NUM_CLASSES):
        cls_df = (
            pv_train_df[pv_train_df["class_index"] == cls_idx]
            .sort_values("sample_id", kind="mergesort")
            .reset_index(drop=True)
        )
        n_cls = len(cls_df)
        if n_cls == 0:
            raise ValueError(f"PV training split missing class {cls_idx}")
        perm = list(range(n_cls))
        random.Random(seed + cls_idx).shuffle(perm)
        start_offset = ((epoch - 1) * pv_draws_per_class) % n_cls

        for step in range(pv_draws_per_class):
            row = cls_df.iloc[perm[(start_offset + step) % n_cls]]
            sid = str(row["sample_id"])
            unique_pv_ids.add(sid)
            pv_draws.append(
                {
                    "sample_id": sid,
                    "path": str(PROJECT_ROOT / str(row["relative_path"])),
                    "class_index": cls_idx,
                    "domain": "plantvillage",
                }
            )

    # PlantDoc draws: 6x on the 533 images in classes != 5, capped 2x on single Spider Mites image -> 3,200 draws
    cache_lookup = _load_external_cache_lookup()
    pd_draws: list[dict[str, Any]] = []
    unique_pd_ids: set[str] = set()

    pd_sorted = pd_train_df.sort_values("sample_id", kind="mergesort")
    for _, row in pd_sorted.iterrows():
        sid = str(row["sample_id"])
        cls_idx = int(row["class_index"])
        unique_pd_ids.add(sid)
        cached_path = cache_lookup.get(sid, PROJECT_ROOT / str(row["relative_path"]))
        repeats = pd_spider_cap if cls_idx == 5 else pd_repeat_default
        for _ in range(repeats):
            pd_draws.append(
                {
                    "sample_id": sid,
                    "path": str(cached_path),
                    "class_index": cls_idx,
                    "domain": "plantdoc",
                }
            )

    combined = pv_draws + pd_draws
    random.Random(seed + epoch * 1009).shuffle(combined)

    telemetry = {
        "epoch": int(epoch),
        "pv_unique_images": len(unique_pv_ids),
        "pv_effective_draws": len(pv_draws),
        "pd_unique_images": len(unique_pd_ids),
        "pd_effective_draws": len(pd_draws),
        "total_draws": len(combined),
        "domain_share_pv_pct": round(len(pv_draws) / max(len(combined), 1) * 100.0, 2),
        "domain_share_pd_pct": round(len(pd_draws) / max(len(combined), 1) * 100.0, 2),
    }
    return combined, telemetry


def compute_moderated_mixed_weights(
    epoch_samples: list[dict[str, Any]],
    save_path: Path | None = DA_TRAINING_DIR / "v2_class_weights.json",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute moderated sqrt-inverse-frequency weights strictly from mixed training draws."""
    counts = Counter(int(item["class_index"]) for item in epoch_samples)
    total = sum(counts.values())
    raw_weights: list[float] = []
    clipped_weights: list[float] = []
    for c in range(EXPECTED_NUM_CLASSES):
        eff_c = counts.get(c, 0)
        if eff_c <= 0:
            raise ValueError(f"Mixed training epoch has zero draws for class {c}")
        raw_w = total / (EXPECTED_NUM_CLASSES * float(eff_c))
        mod_w = float(np.clip(math.sqrt(raw_w), 0.5, 2.0))
        raw_weights.append(raw_w)
        clipped_weights.append(mod_w)

    mean_w = float(np.mean(clipped_weights))
    norm_weights = [round(w / mean_w, 6) for w in clipped_weights]

    class_map = {int(r["class_index"]): r for r in load_class_mapping(CLASS_MAPPING_PATH)}
    records = []
    for c in range(EXPECTED_NUM_CLASSES):
        pv_c = sum(1 for item in epoch_samples if item["class_index"] == c and item["domain"] == "plantvillage")
        pd_c = sum(1 for item in epoch_samples if item["class_index"] == c and item["domain"] == "plantdoc")
        records.append(
            {
                "class_index": c,
                "canonical_label_en": class_map[c]["canonical_label_en"],
                "pv_draws": pv_c,
                "pd_draws": pd_c,
                "total_effective_draws": counts[c],
                "sampling_prob_pct": round(counts[c] / total * 100.0, 2),
                "raw_inverse_freq_weight": round(raw_weights[c], 6),
                "moderated_weight": norm_weights[c],
            }
        )

    payload = {
        "formula": "moderated_w_c = normalize_mean1(clip(sqrt(N_draws / (K * E_c)), 0.5, 2.0))",
        "rationale": (
            "Prevents double-compensating class imbalance because PV draws are already stratified (320/class) "
            "and PlantDoc Spider Mites (1 train image) is capped at 2 draws."
        ),
        "total_epoch_draws": total,
        "weights": records,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return torch.tensor(norm_weights, dtype=torch.float32), payload


class MixedDomainDataset(Dataset):
    """Dataset serving a pre-built mixed-domain epoch draw list with domain-specific transforms."""

    def __init__(
        self,
        samples: list[dict[str, Any]],
        pv_transform: PlantVillageRobustTransform,
        pd_transform: PlantDocRobustTransform,
    ) -> None:
        self.samples = samples
        self.pv_transform = pv_transform
        self.pd_transform = pd_transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        rec = self.samples[index]
        with Image.open(rec["path"]) as img:
            rgb = img.convert("RGB")
            if rec["domain"] == "plantvillage":
                tensor = self.pv_transform(rgb)
                dom_flag = 0
            else:
                tensor = self.pd_transform(rgb)
                dom_flag = 1
        return tensor, int(rec["class_index"]), dom_flag


class DeterministicPathDataset(Dataset):
    """Deterministic RGB evaluation dataset for validation/test manifests."""

    def __init__(self, df: pd.DataFrame, transform: Any, path_lookup: dict[str, Path] | None = None) -> None:
        self.records: list[tuple[Path, int]] = []
        for _, row in df.iterrows():
            sid = str(row["sample_id"])
            p = path_lookup[sid] if (path_lookup and sid in path_lookup) else (PROJECT_ROOT / str(row["relative_path"]))
            self.records.append((p, int(row["class_index"])))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        p, lbl = self.records[index]
        with Image.open(p) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            tensor = self.transform(rgb)
        return tensor, lbl


def generate_v2_augmentation_grid(
    pv_train_df: pd.DataFrame,
    pd_train_df: pd.DataFrame,
    out_path: Path = PLOTS_DIR / "v2_augmentation_examples.png",
) -> Path:
    """Create local-only augmentation grid from selected training images."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_lookup = _load_external_cache_lookup()
    pv_row = pv_train_df.sort_values("sample_id").iloc[0]
    pd_row = pd_train_df.sort_values("sample_id").iloc[0]

    with Image.open(PROJECT_ROOT / str(pv_row["relative_path"])) as im:
        pv_orig = im.convert("RGB")
    with Image.open(cache_lookup.get(str(pd_row["sample_id"]), PROJECT_ROOT / str(pd_row["relative_path"]))) as im:
        pd_orig = ImageOps.exif_transpose(im).convert("RGB").resize((224, 224))

    pv_tf = PlantVillageRobustTransform(seed=RANDOM_SEED)
    pd_tf = PlantDocRobustTransform(seed=RANDOM_SEED + 10)

    fig, axes = plt.subplots(2, 5, figsize=(13.5, 5.8))
    axes[0, 0].imshow(pv_orig.resize((224, 224)))
    axes[0, 0].set_title(f"PV Original\n({pv_row['sample_id']})", fontsize=9)
    for col in range(1, 5):
        axes[0, col].imshow(pv_tf.apply_pil_only(pv_orig))
        axes[0, col].set_title(f"PV Robust Aug #{col}", fontsize=9)

    axes[1, 0].imshow(pd_orig)
    axes[1, 0].set_title(f"PD Original\n({pd_row['sample_id']})", fontsize=9)
    for col in range(1, 5):
        axes[1, col].imshow(pd_tf.apply_pil_only(pd_orig))
        axes[1, col].set_title(f"PD Moderate Aug #{col}", fontsize=9)

    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("V2 Train-Only Robustness Augmentations (Local Training Reference)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def evaluate_domain_validation(
    model: nn.Module,
    val_df: pd.DataFrame,
    eval_transform: Any,
    class_weights: torch.Tensor | None = None,
    path_lookup: dict[str, Path] | None = None,
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Run deterministic validation pass reporting unmasked 10-class predictions and macro F1s."""
    model.eval()
    ds = DeterministicPathDataset(val_df, transform=eval_transform, path_lookup=path_lookup)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)
    criterion = nn.CrossEntropyLoss(weight=class_weights, reduction="mean") if class_weights is not None else nn.CrossEntropyLoss(reduction="mean")

    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    loss_sum = 0.0
    total_n = 0

    with torch.inference_mode():
        for x, y in loader:
            logits = model(x)
            loss_val = nn.CrossEntropyLoss(reduction="sum")(logits, y)
            loss_sum += float(loss_val.item())
            total_n += int(y.shape[0])
            all_logits.append(logits.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    logits_np = np.vstack(all_logits)
    y_true = np.concatenate(all_targets)
    y_pred = np.argmax(logits_np, axis=1)

    present_classes = sorted(set(y_true.tolist()))
    report_present = classification_report(
        y_true, y_pred, labels=present_classes, output_dict=True, zero_division=0
    )
    all10 = compute_classification_metrics(y_true, y_pred, num_classes=EXPECTED_NUM_CLASSES)

    # Also compute 8-class stable macro F1 (excluding single-sample class 5 if present with support==1)
    classes_ge2 = [c for c in present_classes if int((y_true == c).sum()) >= 2]
    report_ge2 = (
        classification_report(y_true, y_pred, labels=classes_ge2, output_dict=True, zero_division=0)
        if classes_ge2
        else report_present
    )

    per_class = {
        str(c): {
            "support": int((y_true == c).sum()),
            "predicted_count": int((y_pred == c).sum()),
            "precision": round(float(report_present[str(c)]["precision"]), 6) if c in present_classes else 0.0,
            "recall": round(float(report_present[str(c)]["recall"]), 6) if c in present_classes else 0.0,
            "f1": round(float(report_present[str(c)]["f1-score"]), 6) if c in present_classes else 0.0,
        }
        for c in range(EXPECTED_NUM_CLASSES)
    }

    return {
        "n_samples": int(total_n),
        "supported_class_indices": present_classes,
        "unweighted_loss": round(loss_sum / max(total_n, 1), 6),
        "accuracy": round(float((y_true == y_pred).mean()), 6),
        "supported_macro_precision": round(float(report_present["macro avg"]["precision"]), 6),
        "supported_macro_recall": round(float(report_present["macro avg"]["recall"]), 6),
        "supported_macro_f1": round(float(report_present["macro avg"]["f1-score"]), 6),
        "weighted_f1": round(float(report_present["weighted avg"]["f1-score"]), 6),
        "all10_macro_f1": all10["macro_f1"],
        "ge2_support_macro_f1": round(float(report_ge2["macro avg"]["f1-score"]), 6),
        "per_class": per_class,
    }


def evaluate_and_freeze_v1_val_baseline(
    reproduction_mode: bool = False,
    parent_v1_checkpoint: Path | str | None = None,
    expected_parent_sha256: str | None = None,
    v1_selection_json: Path | str | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Compute and freeze V1 validation baseline on PlantVillage Val and PlantDoc Val."""
    check = verify_domain_adaptation_artifacts(
        reproduction_mode=reproduction_mode,
        parent_v1_checkpoint=parent_v1_checkpoint,
        expected_parent_sha256=expected_parent_sha256,
        v1_selection_json=v1_selection_json,
    )
    target_out = out_path or (DA_TRAINING_DIR / "v1_validation_baseline.json")
    target_out.parent.mkdir(parents=True, exist_ok=True)
    cache_lookup = _load_external_cache_lookup()

    v1_ckpt = Path(parent_v1_checkpoint) if (reproduction_mode and parent_v1_checkpoint is not None) else V1_CHECKPOINT_PATH
    v1_model, _ = load_model_from_checkpoint(v1_ckpt, map_location="cpu")
    eval_tf = get_eval_transforms(MOBILENET_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD)

    pv_val_df = pd.read_csv(MANIFESTS_DIR / "val.csv", keep_default_na=False)
    pd_val_df = pd.read_csv(MANIFESTS_DIR / "external_plantdoc_val.csv", keep_default_na=False)

    pv_metrics = evaluate_domain_validation(v1_model, pv_val_df, eval_tf, batch_size=32, num_workers=0)
    pd_metrics = evaluate_domain_validation(
        v1_model, pd_val_df, eval_tf, path_lookup=cache_lookup, batch_size=32, num_workers=0
    )

    s_v1 = 0.5 * pv_metrics["supported_macro_f1"] + 0.5 * pd_metrics["supported_macro_f1"]
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_mode": check["experiment_mode"],
        "v1_checkpoint_sha256": check["v1_checkpoint_sha256"],
        "plantvillage_val": pv_metrics,
        "plantdoc_val": pd_metrics,
        "combined_selection_score_S_v1": round(s_v1, 6),
        "formula": "S = 0.5 * PV_Val_MacroF1 + 0.5 * PD_Val_MacroF1 (PD_Val_MacroF1 uses 9 supported classes)",
        "note": "PlantDoc Val includes 1 Spider Mites sample (class 5) which makes 9-class macro F1 sensitive by ~0.111 per single sample.",
    }
    target_out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def benchmark_v2_cpu_training(
    threads: int = 8,
    batch_size: int = 32,
    num_batches: int = 20,
    warmup_batches: int = 4,
    parent_v1_checkpoint: Path | str | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run short bounded mixed-domain CPU benchmark (workers=2 vs 0) using a disposable copy."""
    target_out = out_path or (DA_TRAINING_DIR / "v2_training_benchmark.json")
    target_out.parent.mkdir(parents=True, exist_ok=True)
    configure_cpu_threads(threads)
    set_seed(RANDOM_SEED)
    prepare_external_train_cache()

    pv_tr = pd.read_csv(MANIFESTS_DIR / "train.csv", keep_default_na=False)
    pd_tr = pd.read_csv(MANIFESTS_DIR / "external_plantdoc_train.csv", keep_default_na=False)
    samples, _ = build_mixed_domain_epoch_samples(1, pv_tr, pd_tr, seed=RANDOM_SEED)
    class_weights, _ = compute_moderated_mixed_weights(samples, save_path=None)

    ds = MixedDomainDataset(
        samples[: (num_batches + warmup_batches) * batch_size],
        PlantVillageRobustTransform(seed=RANDOM_SEED),
        PlantDocRobustTransform(seed=RANDOM_SEED + 1),
    )

    v1_ckpt = Path(parent_v1_checkpoint) if parent_v1_checkpoint is not None else V1_CHECKPOINT_PATH
    worker_results: list[dict[str, Any]] = []
    for workers in (0, 2):
        # Disposable model initialized from V1
        model, _ = load_model_from_checkpoint(v1_ckpt, map_location="cpu")
        assert isinstance(model, MobileNetV3SmallClassifier)
        model.set_training_stage("finetune")
        optimizer = torch.optim.AdamW(
            model.get_parameter_groups(backbone_lr=5e-5, classifier_lr=1.5e-4), weight_decay=1e-4
        )
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            persistent_workers=(workers > 0),
        )

        timed_batch_s: list[float] = []
        for b_idx, (x, y, _) in enumerate(loader):
            t0 = time.perf_counter()
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            dt = time.perf_counter() - t0
            if b_idx >= warmup_batches:
                timed_batch_s.append(dt)
            if b_idx + 1 >= warmup_batches + num_batches:
                break

        mean_batch = float(np.mean(timed_batch_s))
        total_train_batches = 6400 / batch_size  # 200 batches
        est_train_s = mean_batch * total_train_batches
        est_val_s = 12.0  # ~2,858 val eval images (~12s measured in Phase 3)
        worker_results.append(
            {
                "num_workers": workers,
                "measured_batches": len(timed_batch_s),
                "mean_batch_s": round(mean_batch, 4),
                "throughput_img_per_s": round(batch_size / mean_batch, 2),
                "estimated_epoch_train_s": round(est_train_s, 1),
                "estimated_epoch_total_s": round(est_train_s + est_val_s, 1),
                "estimated_10_epochs_min": round((est_train_s + est_val_s) * 10.0 / 60.0, 2),
            }
        )

    best_cfg = min(worker_results, key=lambda r: r["estimated_epoch_total_s"])
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": "cpu",
        "cpu_threads": int(torch.get_num_threads()),
        "batch_size": batch_size,
        "epoch_draws": 6400,
        "worker_benchmarks": worker_results,
        "recommended_num_workers": int(best_cfg["num_workers"]),
    }
    target_out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def _save_atomic_pt(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target_path)


def evaluate_deployment_acceptance(
    v1_baseline: dict[str, Any],
    best_eligible_record: dict[str, Any] | None,
    checkpoint_path: Path,
    v1_checkpoint_path: Path = V1_CHECKPOINT_PATH,
    v1_checkpoint_sha256: str = EXPECTED_V1_SHA256,
    reproduction_mode: bool = False,
) -> dict[str, Any]:
    """Apply predefined Section 13 deployment acceptance rules BEFORE touching either test set."""
    mode_tag = "reproduction" if reproduction_mode else "original_published"
    v1_rel = (
        v1_checkpoint_path.relative_to(PROJECT_ROOT).as_posix()
        if v1_checkpoint_path.is_relative_to(PROJECT_ROOT)
        else str(v1_checkpoint_path)
    )
    v2_rel = (
        checkpoint_path.relative_to(PROJECT_ROOT).as_posix()
        if checkpoint_path.is_relative_to(PROJECT_ROOT)
        else str(checkpoint_path)
    )
    if best_eligible_record is None or not checkpoint_path.is_file():
        return {
            "decision_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "experiment_mode": mode_tag,
            "selected_deployment_version": "v1_reproduced" if reproduction_mode else "v1",
            "selected_architecture": "mobilenet_v3_small",
            "selected_checkpoint": v1_rel,
            "selected_checkpoint_sha256": v1_checkpoint_sha256,
            "v2_accepted": False,
            "v2_candidate_exists": best_eligible_record is not None,
            "rules_checked": {
                "pv_val_floor_ge_094": False,
                "pd_val_macro_f1_gt_v1": False,
                "combined_score_S_gt_v1": False,
                "checkpoint_reload_and_safety_ok": False,
            },
            "rationale": "No V2 checkpoint satisfied the original-domain validation floor (PV_Val_MacroF1 >= 0.94); retained V1.",
        }

    pv_floor_ok = float(best_eligible_record["pv_val_macro_f1"]) >= PV_VAL_FLOOR
    pd_improved = float(best_eligible_record["pd_val_macro_f1"]) > float(
        v1_baseline["plantdoc_val"]["supported_macro_f1"]
    )
    s_improved = float(best_eligible_record["combined_score_S"]) > float(
        v1_baseline["combined_selection_score_S_v1"]
    )

    # Verify V2 checkpoint offline reload + inference + Grad-CAM safety
    safety_ok = False
    v2_sha = sha256_file(checkpoint_path)
    try:
        from src.gradcam import GradCAMExplainer

        reloaded, meta = load_model_from_checkpoint(checkpoint_path, map_location="cpu")
        reloaded.eval()
        dummy = torch.randn(1, 3, MOBILENET_IMAGE_SIZE, MOBILENET_IMAGE_SIZE)
        with torch.inference_mode():
            logits1 = reloaded(dummy)
        explainer = GradCAMExplainer(reloaded, num_classes=EXPECTED_NUM_CLASSES)
        gcam = explainer.explain(dummy)
        with torch.inference_mode():
            logits2 = reloaded(dummy)
        hooks_left = len(explainer.target_layer._forward_hooks)
        safety_ok = (
            torch.isfinite(logits1).all().item()
            and np.allclose(logits1.numpy(), logits2.numpy(), atol=1e-6)
            and bool(gcam.heatmap_finite)
            and hooks_left == 0
            and str(meta.get("architecture")) == "mobilenet_v3_small"
        )
    except Exception:  # noqa: BLE001
        safety_ok = False

    accepted = bool(pv_floor_ok and pd_improved and s_improved and safety_ok)
    if accepted:
        return {
            "decision_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "experiment_mode": mode_tag,
            "selected_deployment_version": "v2_reproduced" if reproduction_mode else "v2",
            "selected_architecture": "mobilenet_v3_small",
            "selected_checkpoint": v2_rel,
            "selected_checkpoint_sha256": v2_sha,
            "parent_v1_checkpoint_sha256": v1_checkpoint_sha256,
            "v2_accepted": True,
            "v2_candidate_exists": True,
            "rules_checked": {
                "pv_val_floor_ge_094": pv_floor_ok,
                "pd_val_macro_f1_gt_v1": pd_improved,
                "combined_score_S_gt_v1": s_improved,
                "checkpoint_reload_and_safety_ok": safety_ok,
            },
            "v1_validation_summary": {
                "pv_val_macro_f1": v1_baseline["plantvillage_val"]["supported_macro_f1"],
                "pd_val_macro_f1": v1_baseline["plantdoc_val"]["supported_macro_f1"],
                "combined_score_S": v1_baseline["combined_selection_score_S_v1"],
            },
            "v2_validation_summary": {
                "best_epoch": int(best_eligible_record["epoch"]),
                "pv_val_macro_f1": float(best_eligible_record["pv_val_macro_f1"]),
                "pd_val_macro_f1": float(best_eligible_record["pd_val_macro_f1"]),
                "combined_score_S": float(best_eligible_record["combined_score_S"]),
            },
            "rationale": (
                f"V2 Epoch {best_eligible_record['epoch']} satisfied PV_Val_MacroF1={best_eligible_record['pv_val_macro_f1']:.6f} >= 0.94, "
                f"improved PD_Val_MacroF1 ({v1_baseline['plantdoc_val']['supported_macro_f1']:.6f} -> {best_eligible_record['pd_val_macro_f1']:.6f}), "
                f"and improved combined score S ({v1_baseline['combined_selection_score_S_v1']:.6f} -> {best_eligible_record['combined_score_S']:.6f}) "
                "with all reload & Grad-CAM safety checks passed."
            ),
        }

    return {
        "decision_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_mode": mode_tag,
        "selected_deployment_version": "v1_reproduced" if reproduction_mode else "v1",
        "selected_architecture": "mobilenet_v3_small",
        "selected_checkpoint": v1_rel,
        "selected_checkpoint_sha256": v1_checkpoint_sha256,
        "v2_accepted": False,
        "v2_candidate_exists": True,
        "v2_candidate_checkpoint": v2_rel,
        "v2_candidate_checkpoint_sha256": v2_sha,
        "rules_checked": {
            "pv_val_floor_ge_094": pv_floor_ok,
            "pd_val_macro_f1_gt_v1": pd_improved,
            "combined_score_S_gt_v1": s_improved,
            "checkpoint_reload_and_safety_ok": safety_ok,
        },
        "rationale": "V2 did not satisfy all predefined validation acceptance criteria; retained V1 as default deployment model.",
    }


def _plot_v2_learning_curves(history_df: pd.DataFrame, best_epoch: int | None, out_path: Path) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    ep = history_df["epoch"].astype(int)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))

    # 1. Loss
    axes[0, 0].plot(ep, history_df["train_loss"], marker="o", label="Mixed Train Loss", color="#0D9488")
    axes[0, 0].plot(ep, history_df["pv_val_loss"], marker="s", label="PV Val Loss", color="#14532D")
    axes[0, 0].plot(ep, history_df["pd_val_loss"], marker="^", label="PlantDoc Val Loss", color="#B45309")
    axes[0, 0].set_title("Loss theo Epoch")
    axes[0, 0].set_ylabel("Cross-Entropy Loss")
    axes[0, 0].legend(fontsize=8.5)
    axes[0, 0].grid(alpha=0.25)

    # 2. Macro F1 across domains & Combined S
    axes[0, 1].plot(ep, history_df["pv_val_macro_f1"], marker="s", label="PV Val Macro F1 (floor=0.94)", color="#14532D")
    axes[0, 1].plot(ep, history_df["pd_val_macro_f1"], marker="^", label="PlantDoc Val Macro F1 (9 cls)", color="#B45309")
    axes[0, 1].plot(ep, history_df["combined_score_S"], marker="D", linewidth=2.2, label="Combined S", color="#16A34A")
    axes[0, 1].axhline(PV_VAL_FLOOR, color="#64748B", linestyle="--", linewidth=1.1, label="PV Floor (0.94)")
    if best_epoch is not None:
        sel_row = history_df[history_df["epoch"] == best_epoch].iloc[0]
        axes[0, 1].scatter([best_epoch], [sel_row["combined_score_S"]], s=140, marker="*", color="#DC2626", zorder=5, label=f"Selected Ep {best_epoch}")
    axes[0, 1].set_title("Validation Macro F1 & Combined Objective S")
    axes[0, 1].set_ylim(0.0, 1.05)
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.25)

    # 3. Accuracy
    axes[1, 0].plot(ep, history_df["pv_train_accuracy"], marker="o", linestyle=":", label="PV Train Acc", color="#047857")
    axes[1, 0].plot(ep, history_df["pd_train_accuracy"], marker="o", linestyle=":", label="PD Train Acc", color="#D97706")
    axes[1, 0].plot(ep, history_df["pv_val_accuracy"], marker="s", label="PV Val Acc", color="#14532D")
    axes[1, 0].plot(ep, history_df["pd_val_accuracy"], marker="^", label="PD Val Acc", color="#B45309")
    axes[1, 0].set_title("Accuracy theo Domain")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylim(0.0, 1.05)
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)

    # 4. LR
    axes[1, 1].plot(ep, history_df["lr_backbone"], marker="o", label="LR Backbone", color="#14532D")
    axes[1, 1].plot(ep, history_df["lr_classifier"], marker="s", label="LR Classifier", color="#16A34A")
    axes[1, 1].set_title("Learning Rate Schedule")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].ticklabel_format(axis="y", style="sci", scilimits=(-4, -4))
    axes[1, 1].legend(fontsize=8.5)
    axes[1, 1].grid(alpha=0.25)

    fig.suptitle("MobileNetV3-Small V2 — Mixed-Domain Fine-Tuning Learning Curves", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_v2_domain_adaptation(
    epochs: int = 10,
    batch_size: int = 32,
    threads: int = 8,
    num_workers: int = 2,
    seed: int = RANDOM_SEED,
    backbone_lr: float = 5e-5,
    classifier_lr: float = 1.5e-4,
    weight_decay: float = 1e-4,
    patience: int = 3,
    resume: bool = False,
    cli_command: str = "",
    reproduction_mode: bool = False,
    parent_v1_checkpoint: Path | str | None = None,
    expected_parent_sha256: str | None = None,
    v1_selection_json: Path | str | None = None,
    reproduction_run_id: str | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Train MobileNetV3-Small V2 from frozen or reproduced V1 on mixed PV + PlantDoc training splits."""
    configure_cpu_threads(threads)
    set_seed(seed)

    frozen_check = verify_domain_adaptation_artifacts(
        reproduction_mode=reproduction_mode,
        parent_v1_checkpoint=parent_v1_checkpoint,
        expected_parent_sha256=expected_parent_sha256,
        v1_selection_json=v1_selection_json,
    )
    if reproduction_mode:
        da_root, da_train_dir, _, plots_dir, ckpt_dir = _resolve_reproduction_dirs(
            reproduction_run_id=reproduction_run_id,
            output_dir=output_dir,
        )
        v1_ckpt_path = Path(parent_v1_checkpoint) if parent_v1_checkpoint is not None else V1_CHECKPOINT_PATH
        v2_best_path = ckpt_dir / "mobilenet_v3_small_v2_reproduced_best.pt"
        v2_model_version = "v2_reproduced"
        exp_mode = "reproduction"
    else:
        da_root = DA_ROOT_DIR
        da_train_dir = DA_TRAINING_DIR
        plots_dir = PLOTS_DIR
        ckpt_dir = V2_CHECKPOINTS_DIR
        v1_ckpt_path = V1_CHECKPOINT_PATH
        v2_best_path = V2_BEST_CHECKPOINT_PATH
        v2_model_version = "v2"
        exp_mode = "original_published"

    da_root.mkdir(parents=True, exist_ok=True)
    da_train_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    prepare_external_train_cache()
    cache_lookup = _load_external_cache_lookup()

    v1_baseline_path = da_train_dir / "v1_validation_baseline.json"
    if not v1_baseline_path.is_file():
        v1_baseline = evaluate_and_freeze_v1_val_baseline(
            reproduction_mode=reproduction_mode,
            parent_v1_checkpoint=v1_ckpt_path,
            expected_parent_sha256=expected_parent_sha256,
            v1_selection_json=v1_selection_json,
            out_path=v1_baseline_path,
        )
    else:
        v1_baseline = json.loads(v1_baseline_path.read_text(encoding="utf-8"))

    pv_train_df = pd.read_csv(MANIFESTS_DIR / "train.csv", keep_default_na=False)
    pd_train_df = pd.read_csv(MANIFESTS_DIR / "external_plantdoc_train.csv", keep_default_na=False)
    pv_val_df = pd.read_csv(MANIFESTS_DIR / "val.csv", keep_default_na=False)
    pd_val_df = pd.read_csv(MANIFESTS_DIR / "external_plantdoc_val.csv", keep_default_na=False)

    generate_v2_augmentation_grid(
        pv_train_df,
        pd_train_df,
        out_path=plots_dir / "v2_augmentation_examples.png",
    )

    # Preview epoch 1 draws to compute & save static moderated class weights
    ep1_samples, _ = build_mixed_domain_epoch_samples(1, pv_train_df, pd_train_df, seed=seed)
    class_weights, cw_payload = compute_moderated_mixed_weights(
        ep1_samples, save_path=da_train_dir / "v2_class_weights.json"
    )
    class_mapping = sorted(load_class_mapping(CLASS_MAPPING_PATH), key=lambda r: int(r["class_index"]))

    # Initialize V2 directly from V1 trained checkpoint without touching V1
    model, v1_meta = load_model_from_checkpoint(v1_ckpt_path, map_location="cpu")
    assert isinstance(model, MobileNetV3SmallClassifier)
    model.set_training_stage("finetune")
    arch_info = describe_architecture(model)

    criterion = nn.CrossEntropyLoss(weight=class_weights, reduction="mean")
    optimizer = torch.optim.AdamW(
        model.get_parameter_groups(backbone_lr=backbone_lr, classifier_lr=classifier_lr),
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1, threshold=1e-4
    )

    eval_tf = get_eval_transforms(MOBILENET_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD)
    history_path = da_train_dir / "v2_training_history.csv"
    last_ckpt_path = ckpt_dir / "mobilenet_v3_small_v2_last.pt"
    unconstrained_ckpt_path = ckpt_dir / "mobilenet_v3_small_v2_unconstrained.pt"

    history_rows: list[dict[str, Any]] = []
    start_epoch = 1
    best_eligible_S = -1.0
    best_eligible_record: dict[str, Any] | None = None
    best_unconstrained_S = -1.0
    best_unconstrained_record: dict[str, Any] | None = None
    no_improve_epochs = 0

    if resume and last_ckpt_path.is_file():
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            state = torch.load(last_ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        best_eligible_S = float(state.get("best_eligible_S", -1.0))
        best_eligible_record = state.get("best_eligible_record")
        best_unconstrained_S = float(state.get("best_unconstrained_S", -1.0))
        best_unconstrained_record = state.get("best_unconstrained_record")
        no_improve_epochs = int(state.get("no_improve_epochs", 0))
        if history_path.is_file():
            history_rows = pd.read_csv(history_path).to_dict("records")

    parent_sha = str(frozen_check["v1_checkpoint_sha256"])
    parent_rel = (
        v1_ckpt_path.relative_to(PROJECT_ROOT).as_posix()
        if v1_ckpt_path.is_relative_to(PROJECT_ROOT)
        else str(v1_ckpt_path)
    )
    resolved_config = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_mode": exp_mode,
        "cli_command": cli_command,
        "model_version": v2_model_version,
        "parent_checkpoint": parent_rel,
        "parent_checkpoint_sha256": parent_sha,
        "architecture_info": arch_info,
        "frozen_blocks": "backbone.features[0..9] (requires_grad=False, BatchNorm locked in eval())",
        "unfrozen_blocks": "backbone.features[10..12] + backbone.classifier",
        "epochs_max": epochs,
        "batch_size": batch_size,
        "cpu_threads": int(torch.get_num_threads()),
        "num_workers": num_workers,
        "seed": seed,
        "optimizer": "AdamW",
        "backbone_lr": backbone_lr,
        "classifier_lr": classifier_lr,
        "weight_decay": weight_decay,
        "early_stopping_patience": patience,
        "pv_val_floor": PV_VAL_FLOOR,
        "selection_formula": "S = 0.5 * PV_Val_MacroF1 + 0.5 * PD_Val_MacroF1 (eligible if PV_Val_MacroF1 >= 0.94)",
        "sampling_policy": {
            "pv_draws_per_epoch": 3200,
            "pd_draws_per_epoch": 3200,
            "pv_total_pool": int(len(pv_train_df)),
            "pd_total_pool": int(len(pd_train_df)),
        },
        "class_weights": cw_payload,
        "augmentations": AUGMENTATION_SPEC,
        "frozen_artifact_checksums": frozen_check,
    }
    (da_train_dir / "v2_training_config.json").write_text(
        json.dumps(resolved_config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    pv_tf = PlantVillageRobustTransform(image_size=MOBILENET_IMAGE_SIZE, seed=seed)
    pd_tf = PlantDocRobustTransform(image_size=MOBILENET_IMAGE_SIZE, seed=seed + 1)

    for epoch in range(start_epoch, epochs + 1):
        t_ep0 = time.perf_counter()
        ep_samples, dom_tel = build_mixed_domain_epoch_samples(
            epoch, pv_train_df, pd_train_df, seed=seed
        )
        ep_ds = MixedDomainDataset(ep_samples, pv_tf, pd_tf)
        g = torch.Generator()
        g.manual_seed(seed + epoch)
        ep_loader = DataLoader(
            ep_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            persistent_workers=(num_workers > 0),
            pin_memory=False,
            generator=g,
        )

        # Ensure frozen features[0..9] BN layers stay locked in eval()
        model.train(True)
        for idx_block in range(len(model.backbone.features) - 3):
            assert not model.backbone.features[idx_block].training

        train_loss_num = 0.0
        train_weight_den = 0.0
        pv_preds, pv_trues = [], []
        pd_preds, pd_trues = [], []

        for x, y, dom_flag in ep_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            batch_w = float(class_weights[y].sum().item())
            train_loss_num += float(loss.item()) * batch_w
            train_weight_den += batch_w

            preds = logits.detach().argmax(dim=1).cpu().numpy()
            trues = y.cpu().numpy()
            dom_np = dom_flag.cpu().numpy()
            for p_v, t_v, d_v in zip(preds.tolist(), trues.tolist(), dom_np.tolist()):
                if d_v == 0:
                    pv_preds.append(p_v)
                    pv_trues.append(t_v)
                else:
                    pd_preds.append(p_v)
                    pd_trues.append(t_v)

        train_loss_mean = train_loss_num / max(train_weight_den, 1e-8)
        pv_tr_m = compute_classification_metrics(
            np.array(pv_trues, dtype=np.int64), np.array(pv_preds, dtype=np.int64), EXPECTED_NUM_CLASSES
        )
        pd_tr_present = sorted(set(pd_trues))
        pd_tr_rep = classification_report(
            np.array(pd_trues), np.array(pd_preds), labels=pd_tr_present, output_dict=True, zero_division=0
        )

        # Validation on both domains (deterministic, untouched test sets)
        pv_val_m = evaluate_domain_validation(
            model, pv_val_df, eval_tf, batch_size=batch_size, num_workers=num_workers
        )
        pd_val_m = evaluate_domain_validation(
            model, pd_val_df, eval_tf, path_lookup=cache_lookup, batch_size=batch_size, num_workers=num_workers
        )

        s_val = 0.5 * pv_val_m["supported_macro_f1"] + 0.5 * pd_val_m["supported_macro_f1"]
        eligible = pv_val_m["supported_macro_f1"] >= PV_VAL_FLOOR

        lr_bb = float(optimizer.param_groups[0]["lr"])
        lr_cl = float(optimizer.param_groups[1]["lr"])
        scheduler.step(s_val)
        ep_dur = round(time.perf_counter() - t_ep0, 2)

        row_rec = {
            "epoch": epoch,
            "train_loss": round(train_loss_mean, 6),
            "pv_train_accuracy": pv_tr_m["accuracy"],
            "pv_train_macro_f1": pv_tr_m["macro_f1"],
            "pd_train_accuracy": round(float(np.mean(np.array(pd_trues) == np.array(pd_preds))), 6),
            "pd_train_macro_f1": round(float(pd_tr_rep["macro avg"]["f1-score"]), 6),
            "pv_val_loss": pv_val_m["unweighted_loss"],
            "pv_val_accuracy": pv_val_m["accuracy"],
            "pv_val_macro_f1": pv_val_m["supported_macro_f1"],
            "pd_val_loss": pd_val_m["unweighted_loss"],
            "pd_val_accuracy": pd_val_m["accuracy"],
            "pd_val_macro_f1": pd_val_m["supported_macro_f1"],
            "pd_val_macro_f1_8cls": pd_val_m["ge2_support_macro_f1"],
            "pd_val_macro_f1_10cls": pd_val_m["all10_macro_f1"],
            "combined_score_S": round(s_val, 6),
            "eligible_pv_floor": bool(eligible),
            "lr_backbone": lr_bb,
            "lr_classifier": lr_cl,
            "pv_unique_images": dom_tel["pv_unique_images"],
            "pv_draws": dom_tel["pv_effective_draws"],
            "pd_unique_images": dom_tel["pd_unique_images"],
            "pd_draws": dom_tel["pd_effective_draws"],
            "epoch_duration_s": ep_dur,
        }
        history_rows.append(row_rec)
        pd.DataFrame(history_rows).to_csv(history_path, index=False, encoding="utf-8")

        portable_payload = {
            "architecture": "mobilenet_v3_small",
            "model_version": v2_model_version,
            "experiment_mode": exp_mode,
            "parent_v1_checkpoint_sha256": parent_sha,
            "model_state_dict": model.state_dict(),
            "input_size": MOBILENET_IMAGE_SIZE,
            "normalization": {
                "source": MOBILENET_PRETRAINED_WEIGHTS_ID,
                "mean": list(IMAGENET_MEAN),
                "std": list(IMAGENET_STD),
            },
            "class_mapping": class_mapping,
            "best_epoch": epoch,
            "training_stage": "domain_adaptation_finetune",
            "best_val_macro_f1": pv_val_m["supported_macro_f1"],
            "pd_val_macro_f1": pd_val_m["supported_macro_f1"],
            "combined_score_S": round(s_val, 6),
            "val_accuracy": pv_val_m["accuracy"],
            "pd_val_accuracy": pd_val_m["accuracy"],
            "gradcam_target_layer": "backbone.features.12",
            "manifest_checksums": {
                "pv_train": frozen_check["plantvillage_checksums"]["train.csv"],
                "pv_val": frozen_check["plantvillage_checksums"]["val.csv"],
                "pd_train": frozen_check["plantdoc_checksums"]["external_plantdoc_train.csv"],
                "pd_val": frozen_check["plantdoc_checksums"]["external_plantdoc_val.csv"],
            },
        }

        improved_S = False
        if s_val > best_unconstrained_S + 1e-4:
            best_unconstrained_S = s_val
            best_unconstrained_record = dict(row_rec)
            _save_atomic_pt(portable_payload, unconstrained_ckpt_path)

        if eligible and s_val > best_eligible_S:
            if s_val > best_eligible_S + 1e-4:
                improved_S = True
            best_eligible_S = s_val
            best_eligible_record = dict(row_rec)
            _save_atomic_pt(portable_payload, v2_best_path)
        elif not eligible and s_val > best_unconstrained_S - 1e-6:
            pass

        if improved_S:
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        _save_atomic_pt(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_eligible_S": best_eligible_S,
                "best_eligible_record": best_eligible_record,
                "best_unconstrained_S": best_unconstrained_S,
                "best_unconstrained_record": best_unconstrained_record,
                "no_improve_epochs": no_improve_epochs,
            },
            last_ckpt_path,
        )

        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] loss={train_loss_mean:.4f} | "
            f"PV_Val F1={pv_val_m['supported_macro_f1']:.4f} (acc={pv_val_m['accuracy']:.4f}) | "
            f"PD_Val F1={pd_val_m['supported_macro_f1']:.4f} (acc={pd_val_m['accuracy']:.4f}) | "
            f"S={s_val:.4f} | elig={eligible} | {ep_dur:.1f}s",
            flush=True,
        )

        if no_improve_epochs >= patience:
            print(f"Early stopping triggered after {epoch} epochs (patience={patience}).", flush=True)
            break

    hist_df = pd.DataFrame(history_rows)
    sel_ep = int(best_eligible_record["epoch"]) if best_eligible_record else None
    _plot_v2_learning_curves(hist_df, best_epoch=sel_ep, out_path=plots_dir / "v2_learning_curves.png")

    v2_best_rel = (
        v2_best_path.relative_to(PROJECT_ROOT).as_posix()
        if v2_best_path.is_relative_to(PROJECT_ROOT)
        else str(v2_best_path)
    )
    ckpt_sel = {
        "selected_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_mode": exp_mode,
        "selection_metric": "0.5 * PV_Val_MacroF1 + 0.5 * PD_Val_MacroF1 (with PV_Val_MacroF1 >= 0.94)",
        "v1_baseline": {
            "pv_val_macro_f1": v1_baseline["plantvillage_val"]["supported_macro_f1"],
            "pd_val_macro_f1": v1_baseline["plantdoc_val"]["supported_macro_f1"],
            "combined_score_S": v1_baseline["combined_selection_score_S_v1"],
        },
        "best_eligible_epoch": best_eligible_record,
        "best_unconstrained_epoch": best_unconstrained_record,
        "v2_best_checkpoint": (
            {
                "path": v2_best_rel,
                "sha256": sha256_file(v2_best_path),
                "size_mb": round(v2_best_path.stat().st_size / (1024 * 1024), 4),
            }
            if v2_best_path.is_file()
            else None
        ),
        "completed_epochs": int(len(hist_df)),
        "total_training_duration_s": round(float(hist_df["epoch_duration_s"].sum()), 2),
    }
    (da_train_dir / "v2_checkpoint_selection.json").write_text(
        json.dumps(ckpt_sel, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    deployment_decision = evaluate_deployment_acceptance(
        v1_baseline=v1_baseline,
        best_eligible_record=best_eligible_record,
        checkpoint_path=v2_best_path,
        v1_checkpoint_path=v1_ckpt_path,
        v1_checkpoint_sha256=parent_sha,
        reproduction_mode=reproduction_mode,
    )
    (da_root / "deployment_selection.json").write_text(
        json.dumps(deployment_decision, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "checkpoint_selection": ckpt_sel,
        "deployment_decision": deployment_decision,
    }
