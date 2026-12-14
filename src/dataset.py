"""PyTorch Dataset and DataLoader utilities reading from frozen split manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (
    BATCH_SIZE,
    EXPECTED_NUM_CLASSES,
    NUM_WORKERS,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
)


class TomatoLeafDataset(Dataset):
    """Lazy-loading RGB Dataset backed by a frozen manifest CSV or DataFrame."""

    def __init__(
        self,
        manifest: Path | str | pd.DataFrame,
        transform: Callable | None = None,
        project_root: Path = PROJECT_ROOT,
        num_classes: int = EXPECTED_NUM_CLASSES,
    ) -> None:
        if isinstance(manifest, (Path, str)):
            manifest_path = Path(manifest)
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Manifest CSV not found: {manifest_path}")
            self.df = pd.read_csv(manifest_path)
        else:
            self.df = manifest.copy().reset_index(drop=True)

        required_cols = {"relative_path", "class_index"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

        self.project_root = Path(project_root)
        self.num_classes = int(num_classes)
        self.transform = transform if transform is not None else transforms.ToTensor()

        self.relative_paths: list[str] = self.df["relative_path"].astype(str).tolist()
        self.labels: list[int] = [int(x) for x in self.df["class_index"].tolist()]

        for lbl in self.labels:
            if not (0 <= lbl < self.num_classes):
                raise ValueError(f"Class index {lbl} out of valid range [0, {self.num_classes - 1}]")

    def __len__(self) -> int:
        return len(self.relative_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        rel_path = self.relative_paths[index]
        img_path = self.project_root / rel_path
        label = self.labels[index]

        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            tensor = self.transform(rgb_img)

        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Transform must return torch.Tensor, got {type(tensor).__name__}")
        return tensor, label


def load_class_weights_tensor(path: Path = OUTPUTS_DIR / "class_weights.json") -> torch.Tensor:
    """Load training-derived class weights ordered strictly by class_index 0..K-1."""
    if not path.is_file():
        raise FileNotFoundError(f"Class weights JSON not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = sorted(payload["weights"], key=lambda r: int(r["class_index"]))
    weights = [float(r["class_weight"]) for r in rows]
    return torch.tensor(weights, dtype=torch.float32)


def create_dataloader(
    dataset: Dataset,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = False,
    num_workers: int = NUM_WORKERS,
    seed: int = RANDOM_SEED,
) -> DataLoader:
    """Create a Windows-compatible PyTorch DataLoader."""
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=(num_workers > 0),
        generator=generator,
    )
