"""Phase 2 augmentation visualization and real DataLoader smoke/benchmark script."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BATCH_SIZE,
    CUSTOM_CNN_IMAGE_SIZE,
    MANIFESTS_DIR,
    MOBILENET_IMAGE_SIZE,
    OUTPUTS_DIR,
    PLOTS_DIR,
    RANDOM_SEED,
)
from src.dataset import TomatoLeafDataset, create_dataloader, load_class_weights_tensor
from src.transforms import get_transforms_for_model, get_visual_augmentation_transform


def generate_augmentation_examples(out_path: Path) -> None:
    """Render original + 4 stochastic online augmented views from training images only."""
    import pandas as pd

    train_df = pd.read_csv(MANIFESTS_DIR / "train.csv")
    selected_classes = [
        "Tomato___Bacterial_spot",
        "Tomato___Early_blight",
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "Tomato___healthy",
    ]
    samples = []
    for cls_name in selected_classes:
        row = train_df[train_df["original_class_dir"] == cls_name].sort_values("sample_id").iloc[0]
        samples.append(row)

    torch.manual_seed(RANDOM_SEED)
    aug_transform = get_visual_augmentation_transform(MOBILENET_IMAGE_SIZE)

    fig, axes = plt.subplots(len(samples), 5, figsize=(13.5, 10.5), dpi=140)
    for r_idx, row in enumerate(samples):
        img_path = PROJECT_ROOT / str(row["relative_path"])
        with Image.open(img_path) as im:
            orig = im.convert("RGB").resize((MOBILENET_IMAGE_SIZE, MOBILENET_IMAGE_SIZE))

        axes[r_idx, 0].imshow(orig)
        axes[r_idx, 0].set_title(
            f"Original ({row['sample_id']})\n{row['class_label']}",
            fontsize=8.5,
            fontweight="bold",
            color="#1B4332",
        )
        axes[r_idx, 0].axis("off")

        for c_idx in range(1, 5):
            aug_img = aug_transform(orig)
            axes[r_idx, c_idx].imshow(aug_img)
            axes[r_idx, c_idx].set_title(f"Online Aug #{c_idx}", fontsize=8.5, color="#2D6A4F")
            axes[r_idx, c_idx].axis("off")

    fig.suptitle(
        "Train-Only Online Data Augmentation Examples (224x224, Train Split Only)\n"
        "Note: Augmented views are synthetic perturbations for training regularization, not independent observations.\n"
        "Source: PlantVillage Dataset (Mohanty et al., 2016, CC BY-SA 3.0)",
        fontsize=10.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_dataloader_smoke_and_benchmark() -> dict[str, Any]:
    """Verify real manifest DataLoaders and benchmark CPU I/O + transform throughput."""
    train_manifest = MANIFESTS_DIR / "train.csv"
    val_manifest = MANIFESTS_DIR / "val.csv"
    test_manifest = MANIFESTS_DIR / "test.csv"

    # 1. Verify datasets, stochastic train augmentation, deterministic eval transforms, and weighted CE
    train_ds_cnn = TomatoLeafDataset(train_manifest, transform=get_transforms_for_model("custom_cnn", "train"))
    val_ds_cnn = TomatoLeafDataset(val_manifest, transform=get_transforms_for_model("custom_cnn", "val"))
    test_ds_cnn = TomatoLeafDataset(test_manifest, transform=get_transforms_for_model("custom_cnn", "test"))

    train_ds_mnv3 = TomatoLeafDataset(train_manifest, transform=get_transforms_for_model("mobilenet_v3_small", "train"))
    val_ds_mnv3 = TomatoLeafDataset(val_manifest, transform=get_transforms_for_model("mobilenet_v3_small", "val"))
    test_ds_mnv3 = TomatoLeafDataset(test_manifest, transform=get_transforms_for_model("mobilenet_v3_small", "test"))

    # Eval determinism check
    v1, l1 = val_ds_mnv3[0]
    v2, l2 = val_ds_mnv3[0]
    eval_deterministic = bool(torch.equal(v1, v2) and l1 == l2)

    # Train stochasticity check (across 3 draws at least one differs)
    torch.manual_seed(RANDOM_SEED)
    t1, _ = train_ds_mnv3[0]
    t2, _ = train_ds_mnv3[0]
    train_stochastic = not bool(torch.equal(t1, t2))

    # Single-batch shape, dtype, label range, and weighted CrossEntropyLoss check
    cnn_loader_check = create_dataloader(train_ds_cnn, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    mnv3_loader_check = create_dataloader(train_ds_mnv3, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    x_cnn, y_cnn = next(iter(cnn_loader_check))
    x_mnv3, y_mnv3 = next(iter(mnv3_loader_check))

    weights_tensor = load_class_weights_tensor()
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    dummy_logits = torch.zeros((len(y_cnn), 10), dtype=torch.float32, requires_grad=True)
    ce_loss = criterion(dummy_logits, y_cnn)
    ce_loss.backward()

    smoke_summary = {
        "train_len": len(train_ds_cnn),
        "val_len": len(val_ds_cnn),
        "test_len": len(test_ds_cnn),
        "custom_cnn_batch_shape": list(x_cnn.shape),
        "custom_cnn_dtype": str(x_cnn.dtype),
        "mobilenet_batch_shape": list(x_mnv3.shape),
        "mobilenet_dtype": str(x_mnv3.dtype),
        "labels_min_max": [int(min(y_cnn.min(), y_mnv3.min())), int(max(y_cnn.max(), y_mnv3.max()))],
        "eval_transform_deterministic": eval_deterministic,
        "train_augmentation_stochastic": train_stochastic,
        "class_weights_shape": list(weights_tensor.shape),
        "weighted_ce_loss_smoke_value": round(float(ce_loss.item()), 6),
    }

    # 2. Bounded DataLoader I/O + transform benchmark (2 warmup + 20 timed batches)
    benchmarks = []
    configs = [
        ("custom_cnn_train_160", train_ds_cnn, CUSTOM_CNN_IMAGE_SIZE, 0),
        ("custom_cnn_train_160", train_ds_cnn, CUSTOM_CNN_IMAGE_SIZE, 2),
        ("mobilenet_train_224", train_ds_mnv3, MOBILENET_IMAGE_SIZE, 0),
        ("mobilenet_train_224", train_ds_mnv3, MOBILENET_IMAGE_SIZE, 2),
        ("mobilenet_val_224", val_ds_mnv3, MOBILENET_IMAGE_SIZE, 0),
    ]

    warmup_batches = 2
    timed_batches = 20

    for label, ds, img_size, nw in configs:
        loader = create_dataloader(ds, batch_size=BATCH_SIZE, shuffle=("train" in label), num_workers=nw)
        it = iter(loader)
        for _ in range(warmup_batches):
            _ = next(it)

        batch_times = []
        total_imgs = 0
        for _ in range(timed_batches):
            t0 = time.perf_counter()
            imgs, _ = next(it)
            batch_times.append(time.perf_counter() - t0)
            total_imgs += int(imgs.shape[0])

        total_s = sum(batch_times)
        avg_ms = (total_s / len(batch_times)) * 1000.0
        throughput = total_imgs / total_s
        est_train_epoch_io_s = (len(train_ds_cnn) / throughput)
        benchmarks.append(
            {
                "config": label,
                "image_size": img_size,
                "batch_size": BATCH_SIZE,
                "num_workers": nw,
                "warmup_batches": warmup_batches,
                "timed_batches": timed_batches,
                "avg_batch_ms": round(avg_ms, 2),
                "throughput_img_per_s": round(throughput, 2),
                "est_12699_epoch_dataloader_only_s": round(est_train_epoch_io_s, 2),
            }
        )

    return {
        "smoke_checks": smoke_summary,
        "dataloader_benchmarks": benchmarks,
        "note": (
            "Measures real PIL JPEG decode + torchvision transform + batch collation time only "
            "(separate from model forward/backward compute time)."
        ),
    }


def main() -> None:
    aug_plot_path = PLOTS_DIR / "augmentation_examples.png"
    generate_augmentation_examples(aug_plot_path)
    print(f"Saved augmentation examples -> {aug_plot_path}")

    result = run_dataloader_smoke_and_benchmark()
    out_json = OUTPUTS_DIR / "dataloader_benchmark.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved DataLoader benchmark -> {out_json}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
