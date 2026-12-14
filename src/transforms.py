"""Image preprocessing and online data augmentation transforms.

Training transforms apply stochastic augmentations online in memory without
creating augmented image copies on disk. Validation and test transforms are
strictly deterministic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from torchvision import transforms

from src.config import (
    CUSTOM_CNN_IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MOBILENET_IMAGE_SIZE,
    OUTPUTS_DIR,
)


def get_visual_augmentation_transform(image_size: int) -> transforms.Compose:
    """Return conservative online training augmentations without tensor normalization."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                size=(image_size, image_size),
                scale=(0.82, 1.0),
                ratio=(0.90, 1.10),
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.10,
                hue=0.02,
            ),
        ]
    )


def get_train_transforms(
    image_size: int,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Return train-only stochastic augmentation + tensor normalization pipeline."""
    return transforms.Compose(
        [
            get_visual_augmentation_transform(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def get_eval_transforms(
    image_size: int,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Return deterministic resize + normalization pipeline for validation and test splits."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def load_train_normalization_stats(
    stats_path: Path = OUTPUTS_DIR / "dataset_statistics.json",
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Load RGB mean and std computed exclusively on the training split, if available."""
    if stats_path.is_file():
        payload = json.loads(stats_path.read_text(encoding="utf-8"))
        rgb_stats = payload.get("train_rgb_normalization_stats")
        if rgb_stats and len(rgb_stats.get("rgb_mean", [])) == 3 and len(rgb_stats.get("rgb_std", [])) == 3:
            mean = tuple(float(x) for x in rgb_stats["rgb_mean"])
            std = tuple(float(x) for x in rgb_stats["rgb_std"])
            return mean, std  # type: ignore[return-value]
    return IMAGENET_MEAN, IMAGENET_STD


def get_transforms_for_model(
    model_name: str,
    split: str,
    train_norm_stats: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
) -> Callable:
    """Build model-specific and split-specific transforms.

    - ``custom_cnn`` uses ``160x160`` with training-split RGB normalization stats.
    - ``mobilenet_v3_small`` uses ``224x224`` with official ImageNet normalization.
    """
    normalized_model = model_name.strip().lower()
    normalized_split = split.strip().lower()
    if normalized_split not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split '{split}'. Expected 'train', 'val', or 'test'.")

    if normalized_model == "custom_cnn":
        image_size = CUSTOM_CNN_IMAGE_SIZE
        mean, std = train_norm_stats if train_norm_stats is not None else load_train_normalization_stats()
    elif normalized_model in {"mobilenet_v3_small", "mobilenetv3_small"}:
        image_size = MOBILENET_IMAGE_SIZE
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    else:
        raise ValueError(
            f"Unsupported model_name '{model_name}'. Expected 'custom_cnn' or 'mobilenet_v3_small'."
        )

    if normalized_split == "train":
        return get_train_transforms(image_size=image_size, mean=mean, std=std)
    return get_eval_transforms(image_size=image_size, mean=mean, std=std)
