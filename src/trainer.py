"""Reproducible PyTorch CPU training engine, checkpointing, benchmarking, and selection."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
import os
import random
import sys
import time
import tracemalloc
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision

from src.config import (
    CLASS_MAPPING_PATH,
    CUSTOM_CNN_IMAGE_SIZE,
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
from src.dataset import TomatoLeafDataset, create_dataloader, load_class_weights_tensor
from src.metrics import compute_classification_metrics
from src.models import (
    MOBILENET_PRETRAINED_WEIGHTS_ID,
    CustomTomatoCNN,
    MobileNetV3SmallClassifier,
    build_model,
    count_parameters,
    describe_architecture,
    load_model_from_checkpoint,
)
from src.transforms import get_transforms_for_model, load_train_normalization_stats

TRAINING_OUTPUTS_DIR: Path = OUTPUTS_DIR / "training"
RESUMABLE_CHECKPOINTS_DIR: Path = MODELS_DIR / "checkpoints"


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set deterministic Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def configure_cpu_threads(num_threads: int = 8) -> int:
    """Configure intra-op PyTorch CPU threads safely."""
    threads = max(1, int(num_threads))
    torch.set_num_threads(threads)
    return int(torch.get_num_threads())


def _get_process_peak_rss_mb() -> float | None:
    """Return peak process working set in MiB on Windows if available."""
    if sys.platform != "win32":
        return None
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024 * 1024), 2)
    except Exception:  # noqa: BLE001
        return None
    return None


def assert_not_test_manifest(manifest_path: Path | str) -> None:
    """Guard against accidental use of held-out test data during training or model selection."""
    path = Path(manifest_path)
    if path.name.lower() == "test.csv":
        raise ValueError(f"Held-out test manifest cannot be used during Phase 3: {path}")
    if path.is_file():
        df_head = pd.read_csv(path, nrows=50)
        if "split" in df_head.columns and (df_head["split"].astype(str).str.lower() == "test").any():
            raise ValueError(f"Manifest contains held-out test split samples: {path}")


def verify_frozen_protocol(
    manifests_dir: Path = MANIFESTS_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict[str, Any]:
    """Verify SHA-256 checksums of frozen Phase 2 manifests, class weights, and RGB stats."""
    split_summary_path = manifests_dir / "split_summary.json"
    if not split_summary_path.is_file():
        raise FileNotFoundError(f"Frozen split_summary.json missing: {split_summary_path}")

    split_summary = json.loads(split_summary_path.read_text(encoding="utf-8"))
    recorded_checksums: dict[str, str] = split_summary["checksums_sha256"]

    verified_checksums: dict[str, str] = {}
    for filename in ("class_mapping.json", "train.csv", "val.csv", "test.csv"):
        fpath = manifests_dir / filename
        if not fpath.is_file():
            raise FileNotFoundError(f"Frozen manifest file missing: {fpath}")
        actual_sha = sha256_file(fpath)
        expected_sha = recorded_checksums.get(filename)
        if actual_sha != expected_sha:
            raise AssertionError(
                f"Checksum mismatch for {filename}: actual={actual_sha}, expected={expected_sha}"
            )
        verified_checksums[filename] = actual_sha

    # Verify class weights artifact
    cw_path = outputs_dir / "class_weights.json"
    cw_payload = json.loads(cw_path.read_text(encoding="utf-8"))
    if cw_payload.get("train_manifest_sha256") != verified_checksums["train.csv"]:
        raise AssertionError("class_weights.json train_manifest_sha256 does not match frozen train.csv")
    weights_rows = sorted(cw_payload["weights"], key=lambda r: int(r["class_index"]))
    if [int(r["class_index"]) for r in weights_rows] != list(range(EXPECTED_NUM_CLASSES)):
        raise AssertionError("class_weights.json class indices do not match 0..9")
    for row in weights_rows:
        w_val = float(row["class_weight"])
        if not (np.isfinite(w_val) and w_val > 0.0):
            raise AssertionError(f"Invalid class weight value: {row}")

    # Verify train-only normalization stats
    stats_path = outputs_dir / "dataset_statistics.json"
    stats_payload = json.loads(stats_path.read_text(encoding="utf-8"))
    rgb_stats = stats_payload.get("train_rgb_normalization_stats", {})
    if rgb_stats.get("computed_on_split") != "train_only":
        raise AssertionError("dataset_statistics.json normalization stats are not marked train_only")

    return {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_checksums": verified_checksums,
        "class_weights_sha256": sha256_file(cw_path),
        "dataset_statistics_sha256": sha256_file(stats_path),
        "split_counts": split_summary["splits"],
        "train_rgb_normalization_stats": rgb_stats,
    }


@dataclass(slots=True)
class EarlyStoppingTracker:
    """Track best checkpoint by val_macro_f1 (tie-break: lower val_loss) and patience."""

    patience: int = 3
    min_delta: float = 0.001
    best_macro_f1: float = -1.0
    best_val_loss: float = float("inf")
    best_epoch: int = 0
    best_patience_f1: float = -1.0
    epochs_no_meaningful_improve: int = 0

    def is_better(self, val_macro_f1: float, val_loss: float) -> bool:
        if val_macro_f1 > self.best_macro_f1:
            return True
        if val_macro_f1 == self.best_macro_f1 and val_loss < self.best_val_loss:
            return True
        return False

    def step(self, epoch: int, val_macro_f1: float, val_loss: float) -> tuple[bool, bool]:
        """Update tracker for a completed epoch; returns (is_new_best, should_stop)."""
        is_new_best = self.is_better(val_macro_f1, val_loss)
        if is_new_best:
            self.best_macro_f1 = float(val_macro_f1)
            self.best_val_loss = float(val_loss)
            self.best_epoch = int(epoch)

        if val_macro_f1 >= self.best_patience_f1 + self.min_delta:
            self.best_patience_f1 = float(val_macro_f1)
            self.epochs_no_meaningful_improve = 0
        else:
            self.epochs_no_meaningful_improve += 1

        should_stop = self.epochs_no_meaningful_improve >= self.patience
        return is_new_best, should_stop

    def to_dict(self) -> dict[str, Any]:
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "best_macro_f1": self.best_macro_f1,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "best_patience_f1": self.best_patience_f1,
            "epochs_no_meaningful_improve": self.epochs_no_meaningful_improve,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EarlyStoppingTracker:
        return cls(
            patience=int(data["patience"]),
            min_delta=float(data["min_delta"]),
            best_macro_f1=float(data["best_macro_f1"]),
            best_val_loss=float(data["best_val_loss"]),
            best_epoch=int(data["best_epoch"]),
            best_patience_f1=float(data["best_patience_f1"]),
            epochs_no_meaningful_improve=int(data["epochs_no_meaningful_improve"]),
        )


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def _atomic_write_text(text: str, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, target_path)


def _get_normalization_info(model_name: str) -> dict[str, Any]:
    if model_name == "custom_cnn":
        mean, std = load_train_normalization_stats()
        return {"source": "train_only_rgb_stats", "mean": list(mean), "std": list(std)}
    return {"source": "imagenet_official", "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)}


def run_train_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.CrossEntropyLoss,
    optimizer: torch.optim.Optimizer,
    class_weights: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Execute one training epoch with exact weighted cross-entropy aggregation."""
    model.train(True)
    weighted_loss_sum = 0.0
    total_weight = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device, dtype=torch.long)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_w_sum = float(class_weights[targets].sum().item())
        weighted_loss_sum += float(loss.item()) * batch_w_sum
        total_weight += batch_w_sum

        preds = logits.detach().argmax(dim=1).cpu().tolist()
        all_preds.extend(preds)
        all_targets.extend(targets.detach().cpu().tolist())

    epoch_loss = weighted_loss_sum / max(total_weight, 1e-12)
    metrics = compute_classification_metrics(all_targets, all_preds, num_classes=EXPECTED_NUM_CLASSES)
    return {"loss": round(float(epoch_loss), 6), **metrics}


def run_eval_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.CrossEntropyLoss,
    class_weights: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Execute one deterministic evaluation epoch under torch.inference_mode()."""
    model.eval()
    weighted_loss_sum = 0.0
    total_weight = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.inference_mode():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device, dtype=torch.long)

            logits = model(inputs)
            loss = criterion(logits, targets)

            batch_w_sum = float(class_weights[targets].sum().item())
            weighted_loss_sum += float(loss.item()) * batch_w_sum
            total_weight += batch_w_sum

            preds = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().tolist())

    epoch_loss = weighted_loss_sum / max(total_weight, 1e-12)
    metrics = compute_classification_metrics(all_targets, all_preds, num_classes=EXPECTED_NUM_CLASSES)
    return {"loss": round(float(epoch_loss), 6), **metrics}


@dataclass(slots=True)
class TrainRunConfig:
    model_name: str
    stage: str
    run_name: str
    epochs: int
    batch_size: int = 32
    num_workers: int = 2
    num_threads: int = 8
    backbone_lr: float = 1e-4
    classifier_lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 3
    min_delta: float = 0.001
    lr_factor: float = 0.5
    lr_patience: int = 1
    seed: int = RANDOM_SEED
    init_from: str | None = None
    cli_command: str = ""


def _build_portable_checkpoint_payload(
    model: nn.Module,
    cfg: TrainRunConfig,
    epoch: int,
    val_metrics: dict[str, Any],
    manifest_checksums: dict[str, str],
    class_mapping: list[dict[str, Any]],
) -> dict[str, Any]:
    input_size = CUSTOM_CNN_IMAGE_SIZE if cfg.model_name == "custom_cnn" else MOBILENET_IMAGE_SIZE
    gradcam_layer = (
        model.gradcam_target_layer_name
        if hasattr(model, "gradcam_target_layer_name")
        else ""
    )
    return {
        "architecture": cfg.model_name,
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "class_mapping": class_mapping,
        "input_size": int(input_size),
        "normalization": _get_normalization_info(cfg.model_name),
        "pretrained_weights_id": (
            MOBILENET_PRETRAINED_WEIGHTS_ID if cfg.model_name == "mobilenet_v3_small" else None
        ),
        "training_stage": cfg.stage,
        "best_epoch": int(epoch),
        "best_val_macro_f1": float(val_metrics["macro_f1"]),
        "best_val_accuracy": float(val_metrics["accuracy"]),
        "best_val_macro_precision": float(val_metrics["macro_precision"]),
        "best_val_macro_recall": float(val_metrics["macro_recall"]),
        "best_val_weighted_f1": float(val_metrics["weighted_f1"]),
        "best_val_loss": float(val_metrics["loss"]),
        "gradcam_target_layer": gradcam_layer,
        "parameter_counts": count_parameters(model),
        "training_config": {
            "epochs_budget": cfg.epochs,
            "batch_size": cfg.batch_size,
            "backbone_lr": cfg.backbone_lr,
            "classifier_lr": cfg.classifier_lr,
            "weight_decay": cfg.weight_decay,
            "seed": cfg.seed,
        },
        "manifest_checksums": manifest_checksums,
        "software_versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
        },
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _extract_lrs(optimizer: torch.optim.Optimizer, cfg: TrainRunConfig) -> tuple[float, float]:
    if len(optimizer.param_groups) == 2:
        return float(optimizer.param_groups[0]["lr"]), float(optimizer.param_groups[1]["lr"])
    single_lr = float(optimizer.param_groups[0]["lr"])
    if cfg.model_name == "mobilenet_v3_small" and cfg.stage == "frozen":
        return 0.0, single_lr
    return single_lr, single_lr


def train_model_run(
    cfg: TrainRunConfig,
    best_checkpoint_path: Path,
    history_csv_path: Path,
    config_json_path: Path,
    resume: bool = False,
    train_manifest: Path = MANIFESTS_DIR / "train.csv",
    val_manifest: Path = MANIFESTS_DIR / "val.csv",
) -> dict[str, Any]:
    """Run (or resume) a complete training stage and persist history and checkpoints."""
    assert_not_test_manifest(train_manifest)
    assert_not_test_manifest(val_manifest)

    protocol_info = verify_frozen_protocol()
    manifest_checksums = protocol_info["manifest_checksums"]
    class_mapping = load_class_mapping(CLASS_MAPPING_PATH)

    set_seed(cfg.seed)
    actual_threads = configure_cpu_threads(cfg.num_threads)
    device = torch.device("cpu")

    # Datasets & DataLoaders
    train_transform = get_transforms_for_model(cfg.model_name, "train")
    val_transform = get_transforms_for_model(cfg.model_name, "val")
    train_ds = TomatoLeafDataset(train_manifest, transform=train_transform, project_root=PROJECT_ROOT)
    val_ds = TomatoLeafDataset(val_manifest, transform=val_transform, project_root=PROJECT_ROOT)

    train_loader = create_dataloader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
    )
    val_loader = create_dataloader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
    )

    class_weights = load_class_weights_tensor(OUTPUTS_DIR / "class_weights.json").to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, reduction="mean")

    # Model construction
    if cfg.model_name == "mobilenet_v3_small":
        if cfg.stage == "finetune" and cfg.init_from:
            model, _ = load_model_from_checkpoint(Path(cfg.init_from), map_location=device)
            assert isinstance(model, MobileNetV3SmallClassifier)
            model.set_training_stage("finetune")
        else:
            model = build_model(
                "mobilenet_v3_small",
                num_classes=EXPECTED_NUM_CLASSES,
                pretrained=True,
                stage=cfg.stage,
            ).to(device)
        assert isinstance(model, MobileNetV3SmallClassifier)
        param_groups = model.get_parameter_groups(
            backbone_lr=cfg.backbone_lr,
            classifier_lr=cfg.classifier_lr,
        )
    elif cfg.model_name == "custom_cnn":
        model = build_model(
            "custom_cnn",
            num_classes=EXPECTED_NUM_CLASSES,
            pretrained=False,
            stage="scratch",
        ).to(device)
        param_groups = [{"name": "all", "params": list(model.parameters()), "lr": cfg.classifier_lr}]
    else:
        raise ValueError(f"Unsupported model_name for training: {cfg.model_name}")

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=cfg.lr_factor,
        patience=cfg.lr_patience,
        min_lr=1e-6,
    )
    tracker = EarlyStoppingTracker(patience=cfg.patience, min_delta=cfg.min_delta)

    resumable_ckpt_path = RESUMABLE_CHECKPOINTS_DIR / f"{cfg.run_name}_last.pt"
    history_rows: list[dict[str, Any]] = []
    start_epoch = 1
    prior_elapsed_s = 0.0
    best_val_metrics: dict[str, Any] = {}

    if resume and resumable_ckpt_path.is_file():
        ckpt = torch.load(resumable_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        tracker = EarlyStoppingTracker.from_dict(ckpt["patience_state"])
        history_rows = list(ckpt["history"])
        start_epoch = int(ckpt["completed_epoch"]) + 1
        prior_elapsed_s = float(ckpt.get("elapsed_duration_s", 0.0))
        best_val_metrics = dict(ckpt.get("best_val_metrics", {}))
        print(f"Resumed '{cfg.run_name}' from epoch {start_epoch - 1} ({resumable_ckpt_path})")

    arch_meta = describe_architecture(model)
    config_payload = {
        "run_name": cfg.run_name,
        "model_name": cfg.model_name,
        "stage": cfg.stage,
        "cli_command": cfg.cli_command,
        "device": str(device),
        "cpu_threads": actual_threads,
        "num_workers": cfg.num_workers,
        "batch_size": cfg.batch_size,
        "epochs_budget": cfg.epochs,
        "backbone_lr": cfg.backbone_lr,
        "classifier_lr": cfg.classifier_lr,
        "weight_decay": cfg.weight_decay,
        "patience": cfg.patience,
        "min_delta": cfg.min_delta,
        "lr_scheduler": f"ReduceLROnPlateau(mode='max', factor={cfg.lr_factor}, patience={cfg.lr_patience})",
        "loss_function": "Weighted CrossEntropyLoss(reduction='mean') aggregated with exact batch weight sums",
        "seed": cfg.seed,
        "init_from": cfg.init_from,
        "architecture_metadata": arch_meta,
        "normalization": _get_normalization_info(cfg.model_name),
        "manifest_checksums": manifest_checksums,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_text(json.dumps(config_payload, indent=2, ensure_ascii=False), config_json_path)

    print(
        f"=== Starting {cfg.run_name} | epochs={cfg.epochs} | bs={cfg.batch_size} | "
        f"workers={cfg.num_workers} | threads={actual_threads} | trainable_params={arch_meta['trainable_params']:,} ===",
        flush=True,
    )

    run_t0 = time.perf_counter()
    early_stopped = False

    for epoch in range(start_epoch, cfg.epochs + 1):
        ep_t0 = time.perf_counter()
        lr_backbone, lr_classifier = _extract_lrs(optimizer, cfg)

        train_metrics = run_train_epoch(model, train_loader, criterion, optimizer, class_weights, device)
        val_metrics = run_eval_epoch(model, val_loader, criterion, class_weights, device)
        scheduler.step(val_metrics["macro_f1"])

        ep_duration = time.perf_counter() - ep_t0
        elapsed_total = prior_elapsed_s + (time.perf_counter() - run_t0)

        is_new_best, should_stop = tracker.step(epoch, val_metrics["macro_f1"], val_metrics["loss"])

        row = {
            "epoch": epoch,
            "stage": cfg.stage,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_precision": train_metrics["macro_precision"],
            "train_macro_recall": train_metrics["macro_recall"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_precision": val_metrics["macro_precision"],
            "val_macro_recall": val_metrics["macro_recall"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "lr_backbone": lr_backbone,
            "lr_classifier": lr_classifier,
            "epoch_duration_s": round(ep_duration, 2),
            "elapsed_duration_s": round(elapsed_total, 2),
            "is_best_epoch": is_new_best,
        }
        history_rows.append(row)
        _atomic_write_text(pd.DataFrame(history_rows).to_csv(index=False), history_csv_path)

        if is_new_best:
            best_val_metrics = dict(val_metrics)
            best_payload = _build_portable_checkpoint_payload(
                model=model,
                cfg=cfg,
                epoch=epoch,
                val_metrics=val_metrics,
                manifest_checksums=manifest_checksums,
                class_mapping=class_mapping,
            )
            _atomic_torch_save(best_payload, best_checkpoint_path)

        last_payload = {
            "run_name": cfg.run_name,
            "model_name": cfg.model_name,
            "stage": cfg.stage,
            "completed_epoch": epoch,
            "elapsed_duration_s": round(elapsed_total, 2),
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "patience_state": tracker.to_dict(),
            "best_val_metrics": best_val_metrics,
            "history": history_rows,
        }
        _atomic_torch_save(last_payload, resumable_ckpt_path)

        best_marker = " *BEST*" if is_new_best else ""
        print(
            f"[{cfg.run_name}] Ep {epoch:02d}/{cfg.epochs:02d} | "
            f"tr_loss={train_metrics['loss']:.4f} tr_f1={train_metrics['macro_f1']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['macro_f1']:.4f} | "
            f"lr=({lr_backbone:.2e},{lr_classifier:.2e}) | {ep_duration:.1f}s{best_marker}",
            flush=True,
        )

        if should_stop:
            early_stopped = True
            print(f"[{cfg.run_name}] Early stopping triggered at epoch {epoch} (patience={cfg.patience}).", flush=True)
            break

    total_duration = prior_elapsed_s + (time.perf_counter() - run_t0)
    summary = {
        "run_name": cfg.run_name,
        "model_name": cfg.model_name,
        "stage": cfg.stage,
        "completed_epochs": len(history_rows),
        "early_stopped": early_stopped,
        "best_epoch": tracker.best_epoch,
        "best_val_macro_f1": tracker.best_macro_f1,
        "best_val_loss": tracker.best_val_loss,
        "best_val_metrics": best_val_metrics,
        "total_duration_s": round(total_duration, 2),
        "best_checkpoint_path": best_checkpoint_path.relative_to(PROJECT_ROOT).as_posix(),
        "best_checkpoint_size_mb": round(best_checkpoint_path.stat().st_size / (1024 * 1024), 4),
        "history_csv_path": history_csv_path.relative_to(PROJECT_ROOT).as_posix(),
    }
    config_payload["completed_summary"] = summary
    _atomic_write_text(json.dumps(config_payload, indent=2, ensure_ascii=False), config_json_path)
    return summary


def run_real_training_benchmark(
    train_manifest: Path = MANIFESTS_DIR / "train.csv",
    val_manifest: Path = MANIFESTS_DIR / "val.csv",
    warmup_batches: int = 2,
    timed_batches: int = 8,
) -> dict[str, Any]:
    """Benchmark real end-to-end training and validation throughput using disposable models."""
    assert_not_test_manifest(train_manifest)
    assert_not_test_manifest(val_manifest)
    verify_frozen_protocol()

    device = torch.device("cpu")
    class_weights = load_class_weights_tensor(OUTPUTS_DIR / "class_weights.json").to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, reduction="mean")

    benchmark_cases = [
        ("mobilenet_v3_small", "frozen", 8, 0),
        ("mobilenet_v3_small", "frozen", 8, 2),
        ("mobilenet_v3_small", "finetune", 8, 2),
        ("mobilenet_v3_small", "finetune", 6, 2),
        ("custom_cnn", "scratch", 8, 0),
        ("custom_cnn", "scratch", 8, 2),
        ("custom_cnn", "scratch", 6, 2),
    ]

    results: list[dict[str, Any]] = []
    tracemalloc.start()

    for model_name, stage, threads, nw in benchmark_cases:
        set_seed(RANDOM_SEED)
        actual_threads = configure_cpu_threads(threads)

        tr_ds = TomatoLeafDataset(train_manifest, transform=get_transforms_for_model(model_name, "train"))
        va_ds = TomatoLeafDataset(val_manifest, transform=get_transforms_for_model(model_name, "val"))
        tr_loader = create_dataloader(tr_ds, batch_size=32, shuffle=True, num_workers=nw, seed=RANDOM_SEED)
        va_loader = create_dataloader(va_ds, batch_size=32, shuffle=False, num_workers=nw, seed=RANDOM_SEED)

        # Use pretrained=False for disposable benchmark to avoid repeated weight loads; graph compute is identical
        model = build_model(model_name, num_classes=EXPECTED_NUM_CLASSES, pretrained=False, stage=stage).to(device)
        if isinstance(model, MobileNetV3SmallClassifier):
            opt_groups = model.get_parameter_groups(1e-4, 3e-4)
        else:
            opt_groups = [{"params": list(model.parameters()), "lr": 1e-3}]
        optimizer = torch.optim.AdamW(opt_groups, weight_decay=1e-4)

        tr_iter = iter(tr_loader)
        model.train(True)
        for _ in range(warmup_batches):
            x, y = next(tr_iter)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x.to(device)), y.to(device, dtype=torch.long))
            loss.backward()
            optimizer.step()

        load_times, step_times = [], []
        tr_imgs = 0
        for _ in range(timed_batches):
            t0 = time.perf_counter()
            x, y = next(tr_iter)
            t1 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            logits = model(x.to(device))
            loss = criterion(logits, y.to(device, dtype=torch.long))
            loss.backward()
            optimizer.step()
            t2 = time.perf_counter()
            load_times.append(t1 - t0)
            step_times.append(t2 - t1)
            tr_imgs += int(x.shape[0])

        va_iter = iter(va_loader)
        model.eval()
        with torch.inference_mode():
            for _ in range(warmup_batches):
                vx, _ = next(va_iter)
                _ = model(vx.to(device))
            val_times = []
            va_imgs = 0
            for _ in range(timed_batches):
                t0 = time.perf_counter()
                vx, _ = next(va_iter)
                _ = model(vx.to(device))
                val_times.append(time.perf_counter() - t0)
                va_imgs += int(vx.shape[0])

        total_tr_s = sum(load_times) + sum(step_times)
        total_va_s = sum(val_times)
        tr_throughput = tr_imgs / total_tr_s
        va_throughput = va_imgs / total_va_s
        est_epoch_s = (len(tr_ds) / tr_throughput) + (len(va_ds) / va_throughput) + 1.0

        _, py_peak_bytes = tracemalloc.get_traced_memory()
        results.append(
            {
                "model_name": model_name,
                "stage": stage,
                "cpu_threads": actual_threads,
                "num_workers": nw,
                "batch_size": 32,
                "avg_train_load_ms": round(sum(load_times) / len(load_times) * 1000.0, 2),
                "avg_train_compute_ms": round(sum(step_times) / len(step_times) * 1000.0, 2),
                "avg_train_total_ms": round((sum(load_times) + sum(step_times)) / len(load_times) * 1000.0, 2),
                "train_throughput_img_s": round(tr_throughput, 2),
                "avg_val_total_ms": round(sum(val_times) / len(val_times) * 1000.0, 2),
                "val_throughput_img_s": round(va_throughput, 2),
                "estimated_full_epoch_s": round(est_epoch_s, 1),
                "estimated_full_epoch_min": round(est_epoch_s / 60.0, 2),
                "peak_python_traced_mb": round(py_peak_bytes / (1024 * 1024), 2),
                "peak_process_rss_mb": _get_process_peak_rss_mb(),
            }
        )
        print(
            f"[BENCH] {model_name} ({stage}) threads={actual_threads} nw={nw}: "
            f"load={results[-1]['avg_train_load_ms']}ms step={results[-1]['avg_train_compute_ms']}ms "
            f"({tr_throughput:.1f} img/s) | est_epoch={results[-1]['estimated_full_epoch_min']:.2f}m",
            flush=True,
        )

    tracemalloc.stop()
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "warmup_batches": warmup_batches,
        "timed_batches": timed_batches,
        "train_samples": 12699,
        "val_samples": 2724,
        "benchmarks": results,
        "note": (
            "Measured on real train.csv/val.csv images with disposable model instances. "
            "Estimates include DataLoader I/O, train computation, validation pass, and ~1s checkpoint overhead."
        ),
    }
    out_path = TRAINING_OUTPUTS_DIR / "training_benchmark.json"
    _atomic_write_text(json.dumps(payload, indent=2, ensure_ascii=False), out_path)
    return payload


def _pick_better_record(rec_a: dict[str, Any], rec_b: dict[str, Any]) -> dict[str, Any]:
    if rec_b["val_macro_f1"] > rec_a["val_macro_f1"]:
        return rec_b
    if rec_b["val_macro_f1"] == rec_a["val_macro_f1"] and rec_b["val_loss"] < rec_a["val_loss"]:
        return rec_b
    return rec_a


def _plot_learning_curves_single(
    history_df: pd.DataFrame,
    title: str,
    best_epoch_global: int,
    out_path: Path,
    stage_transition_x: float | None = None,
) -> None:
    epochs = history_df["global_epoch"] if "global_epoch" in history_df.columns else history_df["epoch"]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), dpi=160)
    palette_tr = "#1B4332"
    palette_va = "#52B788"
    palette_best = "#D97706"

    # 1. Loss
    ax = axes[0, 0]
    ax.plot(epochs, history_df["train_loss"], marker="o", markersize=4, color=palette_tr, label="Train Loss")
    ax.plot(epochs, history_df["val_loss"], marker="s", markersize=4, color=palette_va, label="Validation Loss")
    ax.axvline(best_epoch_global, color=palette_best, linestyle="--", linewidth=1.4, label=f"Best Ep {best_epoch_global}")
    if stage_transition_x is not None:
        ax.axvline(stage_transition_x, color="#475569", linestyle=":", linewidth=1.5, label="Stage 1 -> Stage 2")
    ax.set_title("Weighted Cross-Entropy Loss")
    ax.set_xlabel("Completed Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8.5)

    # 2. Accuracy
    ax = axes[0, 1]
    ax.plot(epochs, history_df["train_accuracy"] * 100.0, marker="o", markersize=4, color=palette_tr, label="Train Acc")
    ax.plot(epochs, history_df["val_accuracy"] * 100.0, marker="s", markersize=4, color=palette_va, label="Val Acc")
    ax.axvline(best_epoch_global, color=palette_best, linestyle="--", linewidth=1.4)
    if stage_transition_x is not None:
        ax.axvline(stage_transition_x, color="#475569", linestyle=":", linewidth=1.5)
    ax.set_title("Classification Accuracy (%)")
    ax.set_xlabel("Completed Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8.5)

    # 3. Macro F1
    ax = axes[1, 0]
    ax.plot(epochs, history_df["train_macro_f1"] * 100.0, marker="o", markersize=4, color=palette_tr, label="Train Macro F1")
    ax.plot(epochs, history_df["val_macro_f1"] * 100.0, marker="s", markersize=4, color=palette_va, label="Val Macro F1")
    ax.axvline(best_epoch_global, color=palette_best, linestyle="--", linewidth=1.4, label=f"Best Ep {best_epoch_global}")
    if stage_transition_x is not None:
        ax.axvline(stage_transition_x, color="#475569", linestyle=":", linewidth=1.5)
    ax.set_title("Macro F1-Score (%) — Primary Selection Metric")
    ax.set_xlabel("Completed Epoch")
    ax.set_ylabel("Macro F1 (%)")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8.5)

    # 4. Learning Rate Progression
    ax = axes[1, 1]
    ax.plot(epochs, history_df["lr_classifier"], marker="o", markersize=4, color="#2D6A4F", label="Classifier LR")
    if (history_df["lr_backbone"] != history_df["lr_classifier"]).any():
        ax.plot(epochs, history_df["lr_backbone"], marker="^", markersize=4, color="#D97706", label="Backbone LR")
    if stage_transition_x is not None:
        ax.axvline(stage_transition_x, color="#475569", linestyle=":", linewidth=1.5, label="Stage 1 -> Stage 2")
    ax.set_yscale("log")
    ax.set_title("Optimizer Learning Rate Schedule")
    ax.set_xlabel("Completed Epoch")
    ax.set_ylabel("Learning Rate (log)")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8.5)

    for a in axes.flat:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    fig.suptitle(title, fontsize=13, fontweight="bold", color="#1B4332", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_model_comparison(comp_df: pd.DataFrame, out_path: Path) -> None:
    models = comp_df["display_name"].tolist()
    metrics = [
        ("val_accuracy", "Accuracy", "#1B4332"),
        ("val_macro_precision", "Macro Precision", "#2D6A4F"),
        ("val_macro_recall", "Macro Recall", "#52B788"),
        ("val_macro_f1", "Macro F1", "#95D5B2"),
    ]

    x = np.arange(len(models))
    width = 0.19

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=160)
    for idx, (col, label, color) in enumerate(metrics):
        vals = (comp_df[col].to_numpy(dtype=np.float64)) * 100.0
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=color, edgecolor="#1B4332")
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.2,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#1B4332",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Validation Score (%)")
    ax.set_title(
        "Validation Performance Comparison (Frozen Split, n=2,724)\n"
        "Note: Practical pipeline comparison — Custom CNN (160x160) vs MobileNetV3-Small (224x224)"
    )
    ax.legend(loc="upper left", ncol=4, frameon=True, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def verify_saved_checkpoints(
    checkpoint_paths: list[Path],
    val_manifest: Path = MANIFESTS_DIR / "val.csv",
) -> dict[str, Any]:
    """Reload best checkpoints offline and verify outputs and determinism on real validation samples."""
    assert_not_test_manifest(val_manifest)
    results: list[dict[str, Any]] = []

    for ckpt_path in checkpoint_paths:
        model_a, meta_a = load_model_from_checkpoint(ckpt_path, map_location="cpu")
        model_b, _ = load_model_from_checkpoint(ckpt_path, map_location="cpu")

        arch = str(meta_a["architecture"])
        val_ds = TomatoLeafDataset(val_manifest, transform=get_transforms_for_model(arch, "val"))
        val_loader = create_dataloader(val_ds, batch_size=8, shuffle=False, num_workers=0)
        x_batch, _ = next(iter(val_loader))

        with torch.inference_mode():
            out_a = model_a(x_batch)
            out_b = model_b(x_batch)

        max_diff = float((out_a - out_b).abs().max().item())
        all_finite = bool(torch.isfinite(out_a).all().item())
        in_eval_mode = not model_a.training
        shape_ok = list(out_a.shape) == [len(x_batch), EXPECTED_NUM_CLASSES]

        if not (all_finite and in_eval_mode and shape_ok and max_diff == 0.0):
            raise AssertionError(f"Checkpoint reload verification failed for {ckpt_path}")

        results.append(
            {
                "checkpoint_path": ckpt_path.relative_to(PROJECT_ROOT).as_posix(),
                "checkpoint_sha256": sha256_file(ckpt_path),
                "architecture": arch,
                "input_size": int(meta_a["input_size"]),
                "training_stage": meta_a["training_stage"],
                "best_epoch": int(meta_a["best_epoch"]),
                "best_val_macro_f1": float(meta_a["best_val_macro_f1"]),
                "eval_mode_verified": in_eval_mode,
                "output_shape": list(out_a.shape),
                "all_logits_finite": all_finite,
                "reload_max_abs_diff": max_diff,
                "class_mapping_len": len(meta_a["class_mapping"]),
            }
        )

    payload = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "verification_split": "val_only_batch_8",
        "checkpoints": results,
        "all_verified": True,
    }
    _atomic_write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        TRAINING_OUTPUTS_DIR / "checkpoint_reload_verification.json",
    )
    return payload


def finalize_phase3_comparison_and_selection() -> dict[str, Any]:
    """Combine MobileNet stages, compare all 3 models on validation, freeze selection, and plot curves."""
    protocol_info = verify_frozen_protocol()
    manifest_checksums = protocol_info["manifest_checksums"]

    # Load required artifacts
    baseline_path = TRAINING_OUTPUTS_DIR / "majority_baseline_validation.json"
    baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))

    s1_hist_path = TRAINING_OUTPUTS_DIR / "mobilenet_frozen_history.csv"
    s2_hist_path = TRAINING_OUTPUTS_DIR / "mobilenet_finetune_history.csv"
    cnn_hist_path = TRAINING_OUTPUTS_DIR / "custom_cnn_history.csv"

    s1_df = pd.read_csv(s1_hist_path)
    s2_df = pd.read_csv(s2_hist_path)
    cnn_df = pd.read_csv(cnn_hist_path)

    s1_df["global_epoch"] = s1_df["epoch"]
    s2_df["global_epoch"] = len(s1_df) + s2_df["epoch"]
    mnv3_combined = pd.concat([s1_df, s2_df], ignore_index=True)
    _atomic_write_text(
        mnv3_combined.to_csv(index=False),
        TRAINING_OUTPUTS_DIR / "mobilenet_combined_history.csv",
    )

    # Select best MobileNet checkpoint across Stage 1 and Stage 2
    s1_ckpt_path = MODELS_DIR / "mobilenet_v3_small_stage1_best.pt"
    s2_ckpt_path = MODELS_DIR / "mobilenet_v3_small_stage2_best.pt"
    mnv3_final_ckpt = MODELS_DIR / "mobilenet_v3_small_best.pt"
    cnn_final_ckpt = MODELS_DIR / "custom_cnn_best.pt"

    s1_meta = torch.load(s1_ckpt_path, map_location="cpu", weights_only=False)
    s2_meta = torch.load(s2_ckpt_path, map_location="cpu", weights_only=False)

    s1_rec = {"stage": "frozen", "val_macro_f1": s1_meta["best_val_macro_f1"], "val_loss": s1_meta["best_val_loss"], "ckpt": s1_ckpt_path, "meta": s1_meta}
    s2_rec = {"stage": "finetune", "val_macro_f1": s2_meta["best_val_macro_f1"], "val_loss": s2_meta["best_val_loss"], "ckpt": s2_ckpt_path, "meta": s2_meta}
    chosen_mnv3 = _pick_better_record(s1_rec, s2_rec)
    _atomic_torch_save(chosen_mnv3["meta"], mnv3_final_ckpt)

    mnv3_best_global_ep = (
        int(chosen_mnv3["meta"]["best_epoch"])
        if chosen_mnv3["stage"] == "frozen"
        else int(len(s1_df) + int(chosen_mnv3["meta"]["best_epoch"]))
    )

    cnn_meta = torch.load(cnn_final_ckpt, map_location="cpu", weights_only=False)

    # Plot training curves
    _plot_learning_curves_single(
        cnn_df,
        title=f"Custom CNN (160x160) Training & Validation Curves ({len(cnn_df)} Completed Epochs)",
        best_epoch_global=int(cnn_meta["best_epoch"]),
        out_path=PLOTS_DIR / "custom_cnn_learning_curves.png",
    )
    _plot_learning_curves_single(
        mnv3_combined,
        title=f"MobileNetV3-Small (224x224) Stage 1 & Stage 2 Curves ({len(mnv3_combined)} Completed Epochs)",
        best_epoch_global=mnv3_best_global_ep,
        out_path=PLOTS_DIR / "mobilenet_learning_curves.png",
        stage_transition_x=float(len(s1_df)) + 0.5,
    )

    # Build Validation Comparison Table
    mnv3_total_dur = round(float(s1_df["epoch_duration_s"].sum() + s2_df["epoch_duration_s"].sum()), 2)
    cnn_total_dur = round(float(cnn_df["epoch_duration_s"].sum()), 2)

    bm = baseline_data["validation_metrics"]
    comp_rows = [
        {
            "model_id": "majority_baseline",
            "display_name": "Majority Baseline",
            "input_resolution": "N/A",
            "val_accuracy": bm["accuracy"],
            "val_macro_precision": bm["macro_precision"],
            "val_macro_recall": bm["macro_recall"],
            "val_macro_f1": bm["macro_f1"],
            "val_weighted_f1": bm["weighted_f1"],
            "best_epoch": "N/A",
            "completed_epochs": 0,
            "training_duration_s": 0.0,
            "total_params": 0,
            "trainable_params": 0,
            "checkpoint_size_mb": 0.0,
        },
        {
            "model_id": "custom_cnn",
            "display_name": "Custom CNN (160x160)",
            "input_resolution": "160x160",
            "val_accuracy": cnn_meta["best_val_accuracy"],
            "val_macro_precision": cnn_meta["best_val_macro_precision"],
            "val_macro_recall": cnn_meta["best_val_macro_recall"],
            "val_macro_f1": cnn_meta["best_val_macro_f1"],
            "val_weighted_f1": cnn_meta["best_val_weighted_f1"],
            "best_epoch": int(cnn_meta["best_epoch"]),
            "completed_epochs": int(len(cnn_df)),
            "training_duration_s": cnn_total_dur,
            "total_params": int(cnn_meta["parameter_counts"]["total_params"]),
            "trainable_params": int(cnn_meta["parameter_counts"]["trainable_params"]),
            "checkpoint_size_mb": round(cnn_final_ckpt.stat().st_size / (1024 * 1024), 4),
        },
        {
            "model_id": "mobilenet_v3_small",
            "display_name": "MobileNetV3-Small (224x224)",
            "input_resolution": "224x224",
            "val_accuracy": chosen_mnv3["meta"]["best_val_accuracy"],
            "val_macro_precision": chosen_mnv3["meta"]["best_val_macro_precision"],
            "val_macro_recall": chosen_mnv3["meta"]["best_val_macro_recall"],
            "val_macro_f1": chosen_mnv3["meta"]["best_val_macro_f1"],
            "val_weighted_f1": chosen_mnv3["meta"]["best_val_weighted_f1"],
            "best_epoch": f"{chosen_mnv3['stage']}:ep{int(chosen_mnv3['meta']['best_epoch'])}",
            "completed_epochs": int(len(mnv3_combined)),
            "training_duration_s": mnv3_total_dur,
            "total_params": int(chosen_mnv3["meta"]["parameter_counts"]["total_params"]),
            "trainable_params": int(chosen_mnv3["meta"]["parameter_counts"]["trainable_params"]),
            "checkpoint_size_mb": round(mnv3_final_ckpt.stat().st_size / (1024 * 1024), 4),
        },
    ]
    comp_df = pd.DataFrame(comp_rows)
    _atomic_write_text(comp_df.to_csv(index=False), TRAINING_OUTPUTS_DIR / "model_comparison_validation.csv")
    _plot_model_comparison(comp_df, PLOTS_DIR / "model_validation_comparison.png")

    # Select final model strictly by highest validation macro F1 (tie-break: lower val_loss)
    cnn_sel = {
        "architecture": "custom_cnn",
        "ckpt": cnn_final_ckpt,
        "meta": cnn_meta,
        "val_macro_f1": float(cnn_meta["best_val_macro_f1"]),
        "val_loss": float(cnn_meta["best_val_loss"]),
    }
    mnv3_sel = {
        "architecture": "mobilenet_v3_small",
        "ckpt": mnv3_final_ckpt,
        "meta": chosen_mnv3["meta"],
        "val_macro_f1": float(chosen_mnv3["meta"]["best_val_macro_f1"]),
        "val_loss": float(chosen_mnv3["meta"]["best_val_loss"]),
    }
    winner = _pick_better_record(cnn_sel, mnv3_sel)
    winner_meta = winner["meta"]
    winner_ckpt: Path = winner["ckpt"]

    selection_payload = {
        "selected_architecture": winner["architecture"],
        "selected_checkpoint": winner_ckpt.relative_to(PROJECT_ROOT).as_posix(),
        "checkpoint_sha256": sha256_file(winner_ckpt),
        "selection_metric": "validation_macro_f1",
        "best_val_macro_f1": float(winner_meta["best_val_macro_f1"]),
        "validation_accuracy": float(winner_meta["best_val_accuracy"]),
        "validation_macro_precision": float(winner_meta["best_val_macro_precision"]),
        "validation_macro_recall": float(winner_meta["best_val_macro_recall"]),
        "validation_weighted_f1": float(winner_meta["best_val_weighted_f1"]),
        "best_val_loss": float(winner_meta["best_val_loss"]),
        "best_epoch": int(winner_meta["best_epoch"]),
        "training_stage": str(winner_meta["training_stage"]),
        "input_size": int(winner_meta["input_size"]),
        "normalization": winner_meta["normalization"],
        "gradcam_target_layer": winner_meta["gradcam_target_layer"],
        "class_mapping": winner_meta["class_mapping"],
        "manifest_checksums": manifest_checksums,
        "selection_rationale": (
            f"Selected '{winner['architecture']}' (stage='{winner_meta['training_stage']}', "
            f"epoch={int(winner_meta['best_epoch'])}) because it achieved the highest validation macro F1 "
            f"({winner_meta['best_val_macro_f1']:.6f}) on the frozen validation split (n=2,724), "
            f"compared against the competing trainable model and majority-class baseline."
        ),
        "selection_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_text(
        json.dumps(selection_payload, indent=2, ensure_ascii=False),
        TRAINING_OUTPUTS_DIR / "model_selection.json",
    )

    # Verify offline checkpoint reloads
    reload_verification = verify_saved_checkpoints([mnv3_final_ckpt, cnn_final_ckpt])

    training_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_verification": protocol_info,
        "validation_comparison": comp_rows,
        "final_model_selection": selection_payload,
        "checkpoint_reload_verification": reload_verification,
    }
    _atomic_write_text(
        json.dumps(training_summary, indent=2, ensure_ascii=False),
        TRAINING_OUTPUTS_DIR / "training_summary.json",
    )
    return training_summary
