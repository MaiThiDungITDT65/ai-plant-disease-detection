"""Held-out test evaluation, calibration, error analysis, Grad-CAM verification, and CPU benchmark."""

from __future__ import annotations

import json
import time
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
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

from src.config import (
    CLASS_MAPPING_PATH,
    EXPECTED_CLASS_NAMES,
    EXPECTED_NUM_CLASSES,
    MANIFESTS_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    PLOTS_DIR,
    PROJECT_ROOT,
    load_class_mapping,
)
from src.data_processing import sha256_file
from src.dataset import TomatoLeafDataset, create_dataloader, load_class_weights_tensor
from src.gradcam import GradCAMExplainer
from src.inference import PlantDiseasePredictor, validate_and_load_image
from src.metrics import compute_classification_metrics
from src.models import count_parameters, load_model_from_checkpoint
from src.transforms import get_eval_transforms

EVAL_OUTPUTS_DIR: Path = OUTPUTS_DIR / "evaluation"
GRADCAM_OUTPUTS_DIR: Path = OUTPUTS_DIR / "gradcam"
TRAINING_OUTPUTS_DIR: Path = OUTPUTS_DIR / "training"

PALETTE_DARK = "#1B4332"
PALETTE_PRIMARY = "#2D6A4F"
PALETTE_MED = "#40916C"
PALETTE_LIGHT = "#52B788"
PALETTE_SOFT = "#74C69D"
PALETTE_PALE = "#D8F3DC"
PALETTE_AMBER = "#D97706"
PALETTE_RED = "#B91C1C"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": PALETTE_DARK,
        "text.color": PALETTE_DARK,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)


def _short_labels_list(class_mapping: list[dict[str, Any]]) -> list[str]:
    short_overrides = {
        "Tomato Yellow Leaf Curl Virus": "TYLCV",
        "Tomato Mosaic Virus": "Mosaic Virus",
        "Septoria Leaf Spot": "Septoria Spot",
        "Bacterial Spot": "Bacterial Spot",
    }
    out = []
    for rec in sorted(class_mapping, key=lambda r: int(r["class_index"])):
        en = str(rec["canonical_label_en"])
        out.append(short_overrides.get(en, en))
    return out


def verify_phase4_frozen_artifacts() -> dict[str, Any]:
    """Verify integrity of frozen Phase 2 manifests and Phase 3 checkpoints & selection."""
    split_summary = json.loads((MANIFESTS_DIR / "split_summary.json").read_text(encoding="utf-8"))
    recorded_manifest_shas = split_summary["checksums_sha256"]

    manifest_shas: dict[str, str] = {}
    for fname in ("class_mapping.json", "train.csv", "val.csv", "test.csv"):
        fpath = MANIFESTS_DIR / fname
        actual = sha256_file(fpath)
        expected = recorded_manifest_shas.get(fname)
        if actual != expected:
            raise AssertionError(f"Frozen manifest checksum mismatch for {fname}: {actual} != {expected}")
        manifest_shas[fname] = actual

    cw_path = OUTPUTS_DIR / "class_weights.json"
    cw_payload = json.loads(cw_path.read_text(encoding="utf-8"))
    if cw_payload.get("train_manifest_sha256") != manifest_shas["train.csv"]:
        raise AssertionError("class_weights.json train_manifest_sha256 mismatch.")

    stats_path = OUTPUTS_DIR / "dataset_statistics.json"
    stats_payload = json.loads(stats_path.read_text(encoding="utf-8"))
    if stats_payload.get("train_rgb_normalization_stats", {}).get("computed_on_split") != "train_only":
        raise AssertionError("dataset_statistics.json normalization stats must be train_only.")

    selection_path = TRAINING_OUTPUTS_DIR / "model_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("selected_architecture") != "mobilenet_v3_small":
        raise AssertionError(f"Expected selected_architecture='mobilenet_v3_small', got {selection.get('selected_architecture')}")
    if selection.get("selection_metric") != "validation_macro_f1":
        raise AssertionError("model_selection.json selection_metric must be validation_macro_f1.")

    mnv3_ckpt = MODELS_DIR / "mobilenet_v3_small_best.pt"
    cnn_ckpt = MODELS_DIR / "custom_cnn_best.pt"
    mnv3_sha = sha256_file(mnv3_ckpt)
    cnn_sha = sha256_file(cnn_ckpt)

    if mnv3_sha != selection.get("checkpoint_sha256"):
        raise AssertionError(
            f"MobileNetV3-Small checkpoint SHA mismatch: {mnv3_sha} != {selection.get('checkpoint_sha256')}"
        )

    reload_ver = json.loads((TRAINING_OUTPUTS_DIR / "checkpoint_reload_verification.json").read_text(encoding="utf-8"))
    recorded_cnn_sha = next(
        c["checkpoint_sha256"] for c in reload_ver["checkpoints"] if c["architecture"] == "custom_cnn"
    )
    if cnn_sha != recorded_cnn_sha:
        raise AssertionError(f"Custom CNN checkpoint SHA mismatch: {cnn_sha} != {recorded_cnn_sha}")

    return {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_checksums": manifest_shas,
        "class_weights_sha256": sha256_file(cw_path),
        "dataset_statistics_sha256": sha256_file(stats_path),
        "model_selection_sha256": sha256_file(selection_path),
        "checkpoint_checksums": {
            "mobilenet_v3_small_best.pt": mnv3_sha,
            "custom_cnn_best.pt": cnn_sha,
        },
        "selection_verified": {
            "selected_architecture": selection["selected_architecture"],
            "selection_metric": selection["selection_metric"],
            "best_val_macro_f1": selection["best_val_macro_f1"],
        },
    }


def evaluate_majority_baseline_test(
    train_manifest: Path = MANIFESTS_DIR / "train.csv",
    test_manifest: Path = MANIFESTS_DIR / "test.csv",
    class_mapping_path: Path = CLASS_MAPPING_PATH,
) -> dict[str, Any]:
    """Evaluate fixed training-majority prediction on held-out test split."""
    train_df = pd.read_csv(train_manifest, usecols=["class_index"])
    test_df = pd.read_csv(test_manifest, usecols=["class_index"])
    mapping = load_class_mapping(class_mapping_path)
    mapping_by_idx = {int(r["class_index"]): r for r in mapping}

    maj_idx = int(train_df["class_index"].value_counts().index[0])
    y_true = test_df["class_index"].to_numpy(dtype=np.int64)
    y_pred = np.full(shape=len(y_true), fill_value=maj_idx, dtype=np.int64)

    metrics = compute_classification_metrics(y_true, y_pred, num_classes=len(mapping))
    correct_count = int((y_true == y_pred).sum())
    incorrect_count = int(len(y_true) - correct_count)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(mapping))),
        output_dict=True,
        zero_division=0,
    )
    per_class = []
    for idx in range(len(mapping)):
        rec = mapping_by_idx[idx]
        r_m = report[str(idx)]
        per_class.append(
            {
                "class_index": idx,
                "raw_dir_name": rec["raw_dir_name"],
                "canonical_label_en": rec["canonical_label_en"],
                "display_label_vi": rec["display_label_vi"],
                "precision": round(float(r_m["precision"]), 6),
                "recall": round(float(r_m["recall"]), 6),
                "f1_score": round(float(r_m["f1-score"]), 6),
                "support": int(r_m["support"]),
            }
        )

    return {
        "model_name": "majority_class_baseline",
        "evaluated_split": "test",
        "n_test": int(len(y_true)),
        "total_correct": correct_count,
        "total_incorrect": incorrect_count,
        "majority_class": {
            "class_index": maj_idx,
            "raw_dir_name": mapping_by_idx[maj_idx]["raw_dir_name"],
            "canonical_label_en": mapping_by_idx[maj_idx]["canonical_label_en"],
            "display_label_vi": mapping_by_idx[maj_idx]["display_label_vi"],
        },
        "test_metrics": metrics,
        "per_class_metrics": per_class,
    }


def compute_top_k_accuracy(scores: np.ndarray, y_true: np.ndarray, k: int = 3) -> float:
    """Compute exact Top-k classification accuracy from score matrix (N, C)."""
    topk_preds = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    hits = (topk_preds == y_true[:, None]).any(axis=1)
    return float(hits.mean())


def compute_expected_calibration_error(
    scores: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute 15-bin ECE, mean scores (all/correct/incorrect), and bin telemetry."""
    confidences = scores.max(axis=1)
    predictions = scores.argmax(axis=1)
    correctness = (predictions == y_true).astype(np.float64)

    n_total = len(y_true)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins_list: list[dict[str, Any]] = []
    ece = 0.0

    for b_idx in range(n_bins):
        low = float(bin_edges[b_idx])
        high = float(bin_edges[b_idx + 1])
        if b_idx == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)

        count = int(in_bin.sum())
        if count == 0:
            bins_list.append(
                {
                    "bin_index": b_idx,
                    "bin_lower": round(low, 6),
                    "bin_upper": round(high, 6),
                    "bin_midpoint": round((low + high) / 2.0, 6),
                    "count": 0,
                    "accuracy": None,
                    "mean_score": None,
                    "abs_gap": None,
                }
            )
            continue

        acc_b = float(correctness[in_bin].mean())
        conf_b = float(confidences[in_bin].mean())
        gap_b = abs(acc_b - conf_b)
        ece += (count / n_total) * gap_b

        bins_list.append(
            {
                "bin_index": b_idx,
                "bin_lower": round(low, 6),
                "bin_upper": round(high, 6),
                "bin_midpoint": round((low + high) / 2.0, 6),
                "count": count,
                "accuracy": round(acc_b, 6),
                "mean_score": round(conf_b, 6),
                "abs_gap": round(gap_b, 6),
            }
        )

    correct_mask = correctness == 1.0
    incorrect_mask = ~correct_mask
    return {
        "num_bins": n_bins,
        "n_samples": int(n_total),
        "ece": round(float(ece), 6),
        "mean_top1_score_all": round(float(confidences.mean()), 6),
        "mean_top1_score_correct": (
            round(float(confidences[correct_mask].mean()), 6) if correct_mask.any() else None
        ),
        "mean_top1_score_incorrect": (
            round(float(confidences[incorrect_mask].mean()), 6) if incorrect_mask.any() else None
        ),
        "bins": bins_list,
    }


def evaluate_checkpoint_on_test(
    checkpoint_path: Path,
    test_manifest: Path = MANIFESTS_DIR / "test.csv",
    class_weights_path: Path = OUTPUTS_DIR / "class_weights.json",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate a frozen checkpoint on the held-out test manifest without modifying anything."""
    device = torch.device("cpu")
    model, ckpt_meta = load_model_from_checkpoint(checkpoint_path, map_location=device)
    arch = str(ckpt_meta["architecture"])
    input_size = int(ckpt_meta["input_size"])
    class_mapping = sorted(ckpt_meta["class_mapping"], key=lambda r: int(r["class_index"]))
    mapping_by_idx = {int(r["class_index"]): r for r in class_mapping}
    num_classes = len(class_mapping)

    norm = ckpt_meta["normalization"]
    eval_transform = get_eval_transforms(
        image_size=input_size,
        mean=tuple(float(x) for x in norm["mean"]),  # type: ignore[arg-type]
        std=tuple(float(x) for x in norm["std"]),    # type: ignore[arg-type]
    )

    test_df = pd.read_csv(test_manifest, keep_default_na=False)
    test_ds = TomatoLeafDataset(test_df, transform=eval_transform, project_root=PROJECT_ROOT)
    test_loader = create_dataloader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    class_weights = load_class_weights_tensor(class_weights_path).to(device)
    criterion_weighted = nn.CrossEntropyLoss(weight=class_weights, reduction="mean")
    criterion_unweighted = nn.CrossEntropyLoss(reduction="sum")

    weighted_loss_sum = 0.0
    total_weight = 0.0
    unweighted_loss_sum = 0.0
    total_samples = 0

    all_probs_chunks: list[np.ndarray] = []
    all_targets_chunks: list[np.ndarray] = []

    model.eval()
    with torch.inference_mode():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            targets = targets.to(device, dtype=torch.long)
            logits = model(inputs)

            w_loss = criterion_weighted(logits, targets)
            u_loss = criterion_unweighted(logits, targets)
            b_w_sum = float(class_weights[targets].sum().item())

            weighted_loss_sum += float(w_loss.item()) * b_w_sum
            total_weight += b_w_sum
            unweighted_loss_sum += float(u_loss.item())
            total_samples += int(targets.shape[0])

            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs_chunks.append(probs)
            all_targets_chunks.append(targets.cpu().numpy())

    scores = np.concatenate(all_probs_chunks, axis=0)
    y_true = np.concatenate(all_targets_chunks, axis=0)
    y_pred = scores.argmax(axis=1)

    if len(y_true) != len(test_df):
        raise AssertionError(f"Prediction count {len(y_true)} != test manifest count {len(test_df)}")

    cls_metrics = compute_classification_metrics(y_true, y_pred, num_classes=num_classes)
    top3_acc = compute_top_k_accuracy(scores, y_true, k=3)
    weighted_ce = weighted_loss_sum / max(total_weight, 1e-12)
    unweighted_ce = unweighted_loss_sum / max(total_samples, 1)

    correct_mask = y_true == y_pred
    total_correct = int(correct_mask.sum())
    total_incorrect = int(total_samples - total_correct)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    rep_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        output_dict=True,
        zero_division=0,
    )
    per_class_rows = []
    for idx in range(num_classes):
        rec = mapping_by_idx[idx]
        r_m = rep_dict[str(idx)]
        per_class_rows.append(
            {
                "class_index": idx,
                "raw_dir_name": rec["raw_dir_name"],
                "canonical_label_en": rec["canonical_label_en"],
                "display_label_vi": rec["display_label_vi"],
                "precision": round(float(r_m["precision"]), 6),
                "recall": round(float(r_m["recall"]), 6),
                "f1_score": round(float(r_m["f1-score"]), 6),
                "support": int(r_m["support"]),
                "predicted_count": int((y_pred == idx).sum()),
            }
        )

    # Most frequent confusion pairs (off-diagonal > 0)
    confusion_pairs = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and cm[i, j] > 0:
                confusion_pairs.append(
                    {
                        "true_class_index": i,
                        "true_label_en": mapping_by_idx[i]["canonical_label_en"],
                        "true_label_vi": mapping_by_idx[i]["display_label_vi"],
                        "pred_class_index": j,
                        "pred_label_en": mapping_by_idx[j]["canonical_label_en"],
                        "pred_label_vi": mapping_by_idx[j]["display_label_vi"],
                        "count": int(cm[i, j]),
                    }
                )
    confusion_pairs.sort(key=lambda x: (-x["count"], x["true_class_index"], x["pred_class_index"]))

    # Per-sample prediction table preserving frozen test manifest order
    top3_idx = np.argsort(-scores, axis=1, kind="stable")[:, :3]
    pred_rows = []
    for pos in range(total_samples):
        t_row = test_df.iloc[pos]
        t_idx = int(y_true[pos])
        p_idx = int(y_pred[pos])
        k1, k2, k3 = int(top3_idx[pos, 0]), int(top3_idx[pos, 1]), int(top3_idx[pos, 2])
        row_dict: dict[str, Any] = {
            "sample_id": str(t_row["sample_id"]),
            "relative_path": str(t_row["relative_path"]),
            "true_class_index": t_idx,
            "true_label_en": mapping_by_idx[t_idx]["canonical_label_en"],
            "true_label_vi": mapping_by_idx[t_idx]["display_label_vi"],
            "pred_class_index": p_idx,
            "pred_label_en": mapping_by_idx[p_idx]["canonical_label_en"],
            "pred_label_vi": mapping_by_idx[p_idx]["display_label_vi"],
            "is_correct": bool(t_idx == p_idx),
            "top1_score": round(float(scores[pos, k1]), 6),
            "top2_class_index": k2,
            "top2_label_en": mapping_by_idx[k2]["canonical_label_en"],
            "top2_score": round(float(scores[pos, k2]), 6),
            "top3_class_index": k3,
            "top3_label_en": mapping_by_idx[k3]["canonical_label_en"],
            "top3_score": round(float(scores[pos, k3]), 6),
            "in_top3": bool(t_idx in (k1, k2, k3)),
        }
        for c_i in range(num_classes):
            row_dict[f"score_{c_i}"] = round(float(scores[pos, c_i]), 6)
        pred_rows.append(row_dict)

    calibration = compute_expected_calibration_error(scores, y_true, n_bins=15)

    return {
        "architecture": arch,
        "checkpoint_path": checkpoint_path.relative_to(PROJECT_ROOT).as_posix(),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_size_mb": round(checkpoint_path.stat().st_size / (1024 * 1024), 4),
        "parameter_counts": count_parameters(model),
        "input_size": input_size,
        "training_stage": ckpt_meta.get("training_stage"),
        "best_epoch": ckpt_meta.get("best_epoch"),
        "evaluated_split": "test",
        "n_test": total_samples,
        "total_correct": total_correct,
        "total_incorrect": total_incorrect,
        "test_metrics": {
            **cls_metrics,
            "top3_accuracy": round(float(top3_acc), 6),
            "unweighted_cross_entropy_nll": round(float(unweighted_ce), 6),
            "weighted_cross_entropy": round(float(weighted_ce), 6),
        },
        "per_class_metrics": per_class_rows,
        "confusion_matrix_raw": cm.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 6).tolist(),
        "top_confusion_pairs": confusion_pairs[:15],
        "calibration": calibration,
        "predictions_df": pd.DataFrame(pred_rows),
        "scores": scores,
        "y_true": y_true,
    }


def _plot_confusion_matrix(
    cm: np.ndarray,
    short_labels: list[str],
    title: str,
    out_path: Path,
    normalized: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 8.0), dpi=160)
    im = ax.imshow(cm, interpolation="nearest", cmap="Greens", vmin=0.0, vmax=(1.0 if normalized else None))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(short_labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(short_labels, fontsize=8.5)
    ax.set_xlabel("Predicted Class", fontweight="bold")
    ax.set_ylabel("True Class", fontweight="bold")
    ax.set_title(title, pad=12)

    thresh = (cm.max() / 2.0) if cm.size > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            text = f"{val:.2f}" if normalized else f"{int(val)}"
            color = "white" if val > thresh else PALETTE_DARK
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=7.8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_test_comparison(comp_df: pd.DataFrame, out_path: Path) -> None:
    models = comp_df["display_name"].tolist()
    x = np.arange(len(models))
    width = 0.19
    specs = [
        ("val_macro_f1", "Val Macro F1", "#74C69D"),
        ("test_macro_f1", "Test Macro F1", "#1B4332"),
        ("val_accuracy", "Val Accuracy", "#52B788"),
        ("test_accuracy", "Test Accuracy", "#2D6A4F"),
    ]
    fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=160)
    for idx, (col, label, color) in enumerate(specs):
        vals = comp_df[col].to_numpy(dtype=np.float64) * 100.0
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=label, color=color, edgecolor=PALETTE_DARK)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=7.8)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)")
    ax.set_title("Validation vs. Held-Out Test Comparison (n_val=2,724 | n_test=2,723)")
    ax.legend(loc="upper left", ncol=4, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_per_class_f1(
    cnn_report: pd.DataFrame,
    mnv3_report: pd.DataFrame,
    short_labels: list[str],
    out_path: Path,
) -> None:
    x = np.arange(len(short_labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=160)
    b1 = ax.bar(x - w / 2, cnn_report["f1_score"] * 100.0, w, label="Custom CNN (160x160)", color=PALETTE_SOFT, edgecolor=PALETTE_DARK)
    b2 = ax.bar(x + w / 2, mnv3_report["f1_score"] * 100.0, w, label="MobileNetV3-Small (224x224)", color=PALETTE_DARK, edgecolor=PALETTE_DARK)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=8.8)
    ax.set_ylim(70, 106)
    ax.set_ylabel("Held-Out Test F1-Score (%)")
    ax.set_title("Per-Class Test F1-Score Comparison: Custom CNN vs. MobileNetV3-Small")
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_reliability_and_scores(
    mnv3_cal: dict[str, Any],
    cnn_cal: dict[str, Any],
    mnv3_preds_df: pd.DataFrame,
    out_rel_path: Path,
    out_dist_path: Path,
) -> None:
    # 1. Reliability Diagram (15 bins)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), dpi=160)
    for ax, cal, title in [
        (axes[0], mnv3_cal, f"MobileNetV3-Small Reliability (ECE = {mnv3_cal['ece']:.4f})"),
        (axes[1], cnn_cal, f"Custom CNN Reliability (ECE = {cnn_cal['ece']:.4f})"),
    ]:
        non_empty = [b for b in cal["bins"] if b["count"] > 0]
        mids = [b["bin_midpoint"] for b in non_empty]
        accs = [b["accuracy"] for b in non_empty]
        confs = [b["mean_score"] for b in non_empty]
        width = 1.0 / cal["num_bins"] * 0.85

        ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", label="Perfect Calibration")
        ax.bar(mids, accs, width=width, color=PALETTE_LIGHT, edgecolor=PALETTE_DARK, alpha=0.85, label="Observed Accuracy")
        ax.plot(mids, confs, marker="o", markersize=4, color=PALETTE_AMBER, linewidth=1.3, label="Mean Model Score")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Model Prediction Score Bin")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(alpha=0.3, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_rel_path, bbox_inches="tight")
    plt.close(fig)

    # 2. Score distribution: correct vs incorrect (MobileNetV3-Small)
    corr_scores = mnv3_preds_df.loc[mnv3_preds_df["is_correct"], "top1_score"].to_numpy()
    err_scores = mnv3_preds_df.loc[~mnv3_preds_df["is_correct"], "top1_score"].to_numpy()

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    bins = np.linspace(0.0, 1.0, 26)
    ax.hist(corr_scores, bins=bins, alpha=0.8, color=PALETTE_MED, edgecolor=PALETTE_DARK, label=f"Correct (n={len(corr_scores):,})")
    if len(err_scores) > 0:
        ax.hist(err_scores, bins=bins, alpha=0.85, color=PALETTE_RED, edgecolor="#7F1D1D", label=f"Incorrect (n={len(err_scores):,})")
    ax.set_yscale("log")
    ax.set_xlabel("Top-1 Model Prediction Score (Điểm dự đoán của mô hình)")
    ax.set_ylabel("Sample Count (log scale)")
    ax.set_title("MobileNetV3-Small Held-Out Test Score Distribution: Correct vs. Incorrect")
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_dist_path, bbox_inches="tight")
    plt.close(fig)


def run_error_analysis(mnv3_preds_df: pd.DataFrame) -> dict[str, Any]:
    """Select deterministic representative correct/incorrect test examples and render error grid."""
    correct_high = (
        mnv3_preds_df[mnv3_preds_df["is_correct"]]
        .sort_values(by=["top1_score", "sample_id"], ascending=[False, True])
        .head(4)
    )
    incorrect_df = mnv3_preds_df[~mnv3_preds_df["is_correct"]]
    incorrect_high = (
        incorrect_df.sort_values(by=["top1_score", "sample_id"], ascending=[False, True]).head(4)
    )
    incorrect_low = (
        incorrect_df.sort_values(by=["top1_score", "sample_id"], ascending=[True, True]).head(4)
    )
    minority_errors = (
        incorrect_df[incorrect_df["true_class_index"] == 8]
        .sort_values(by=["top1_score", "sample_id"], ascending=[False, True])
        .head(4)
    )

    def _to_records(df_sub: pd.DataFrame) -> list[dict[str, Any]]:
        recs = []
        for r in df_sub.itertuples(index=False):
            recs.append(
                {
                    "sample_id": r.sample_id,
                    "relative_path": r.relative_path,
                    "true_class_index": int(r.true_class_index),
                    "true_label_en": r.true_label_en,
                    "true_label_vi": r.true_label_vi,
                    "pred_class_index": int(r.pred_class_index),
                    "pred_label_en": r.pred_label_en,
                    "pred_label_vi": r.pred_label_vi,
                    "is_correct": bool(r.is_correct),
                    "top1_score": float(r.top1_score),
                    "top3_classes": [
                        {"label_en": r.pred_label_en, "score": float(r.top1_score)},
                        {"label_en": r.top2_label_en, "score": float(r.top2_score)},
                        {"label_en": r.top3_label_en, "score": float(r.top3_score)},
                    ],
                }
            )
        return recs

    # Render up to 8 representative misclassifications (high-score + low-score unique)
    combined_err = pd.concat([incorrect_high, incorrect_low]).drop_duplicates(subset=["sample_id"]).head(8)
    if len(combined_err) > 0:
        n_items = len(combined_err)
        ncols = 4 if n_items >= 4 else n_items
        nrows = int(np.ceil(n_items / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.6 * nrows), dpi=140)
        axes_flat = np.atleast_1d(axes).ravel()
        for ax in axes_flat:
            ax.axis("off")
        for idx, row in enumerate(combined_err.itertuples(index=False)):
            ax = axes_flat[idx]
            with Image.open(PROJECT_ROOT / row.relative_path) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(
                f"{row.sample_id} | score={row.top1_score:.3f}\n"
                f"True: {row.true_label_en}\nPred: {row.pred_label_en}",
                fontsize=8.2,
                color=PALETTE_RED,
                pad=4,
            )
        fig.suptitle(
            "Representative Held-Out Misclassifications — MobileNetV3-Small (Test Split)\n"
            "Source: PlantVillage Dataset (Mohanty et al., 2016, CC BY-SA 3.0) — Local Audit Only",
            fontsize=10.5,
            fontweight="bold",
            y=0.995,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93], h_pad=1.6)
        fig.savefig(PLOTS_DIR / "misclassification_examples.png", bbox_inches="tight")
        plt.close(fig)

    payload = {
        "model": "mobilenet_v3_small",
        "total_test_samples": int(len(mnv3_preds_df)),
        "total_errors": int(len(incorrect_df)),
        "correct_high_score": _to_records(correct_high),
        "incorrect_high_score": _to_records(incorrect_high),
        "incorrect_low_score": _to_records(incorrect_low),
        "minority_class_errors": _to_records(minority_errors),
    }
    (EVAL_OUTPUTS_DIR / "error_analysis.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def run_gradcam_verification_and_examples(mnv3_preds_df: pd.DataFrame) -> dict[str, Any]:
    """Verify Grad-CAM correctness checks and generate deterministic explanation panels."""
    GRADCAM_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    predictor = PlantDiseasePredictor(MODELS_DIR / "mobilenet_v3_small_best.pt", device="cpu")
    model = predictor.model
    explainer = predictor.gradcam_explainer

    # Snapshot weights before Grad-CAM
    weight_snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # 1. Select deterministic test examples
    correct_diseased = (
        mnv3_preds_df[(mnv3_preds_df["is_correct"]) & (mnv3_preds_df["true_class_index"] != 9)]
        .sort_values(by=["top1_score", "sample_id"], ascending=[False, True])
        .iloc[0]
    )
    incorrect_rows = mnv3_preds_df[~mnv3_preds_df["is_correct"]].sort_values(
        by=["top1_score", "sample_id"], ascending=[False, True]
    )
    minority_rows = mnv3_preds_df[mnv3_preds_df["true_class_index"] == 8].sort_values(
        by=["is_correct", "top1_score", "sample_id"], ascending=[False, False, True]
    )
    healthy_rows = mnv3_preds_df[
        (mnv3_preds_df["true_class_index"] == 9) & (mnv3_preds_df["is_correct"])
    ].sort_values(by=["top1_score", "sample_id"], ascending=[False, True])

    selected_examples: list[tuple[str, Any]] = [
        ("correct_diseased", correct_diseased),
        ("minority_mosaic_virus", minority_rows.iloc[0]),
        ("correct_healthy", healthy_rows.iloc[0]),
    ]
    if len(incorrect_rows) > 0:
        selected_examples.insert(1, ("incorrect_prediction", incorrect_rows.iloc[0]))

    example_records = []
    for tag, row in selected_examples:
        img_path = PROJECT_ROOT / str(row["relative_path"])
        res_plain = predictor.predict(img_path, include_gradcam=False)
        res_gcam = predictor.predict(img_path, include_gradcam=True)

        pred_unchanged = res_plain["predicted_class_index"] == res_gcam["predicted_class_index"]
        score_unchanged = abs(res_plain["top1_score"] - res_gcam["top1_score"]) < 1e-6

        gc = res_gcam["gradcam"]
        # Render 4-panel comparison figure
        fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.6), dpi=140)
        with Image.open(img_path) as orig_im:
            axes[0].imshow(orig_im.convert("RGB"))
        axes[0].set_title(f"Original ({row['sample_id']})\nTrue: {row['true_label_en']}", fontsize=8.5)

        axes[1].imshow(gc["model_input_rgb"])
        axes[1].set_title(f"Model Input (224x224)\nPred: {res_gcam['predicted_label_en']}", fontsize=8.5)

        axes[2].imshow(gc["heatmap_rgb"])
        axes[2].set_title(f"Grad-CAM Heatmap\n({gc['target_layer_name']})", fontsize=8.5)

        axes[3].imshow(gc["overlay_rgb"])
        axes[3].set_title(f"Overlay (score={res_gcam['top1_score']:.3f})\nTarget: {gc['target_label_en']}", fontsize=8.5)

        for ax in axes:
            ax.axis("off")

        fig.suptitle(
            f"Grad-CAM Explanation [{tag}] — {row['sample_id']} (Correct={bool(row['is_correct'])})\n"
            "Note: Highlights regions influencing model output; NOT segmentation or pathology diagnosis. (PlantVillage CC BY-SA 3.0)",
            fontsize=9.5,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()
        panel_path = GRADCAM_OUTPUTS_DIR / f"gradcam_{tag}_{row['sample_id']}.png"
        fig.savefig(panel_path, bbox_inches="tight")
        plt.close(fig)

        example_records.append(
            {
                "category": tag,
                "sample_id": str(row["sample_id"]),
                "relative_path": str(row["relative_path"]),
                "true_label_en": str(row["true_label_en"]),
                "predicted_label_en": str(res_gcam["predicted_label_en"]),
                "is_correct": bool(row["is_correct"]),
                "top1_score": round(float(res_gcam["top1_score"]), 6),
                "target_layer_name": gc["target_layer_name"],
                "activation_shape": gc["activation_shape"],
                "gradients_finite": gc["gradients_finite"],
                "heatmap_finite": gc["heatmap_finite"],
                "is_nonzero_map": gc["is_nonzero_map"],
                "heatmap_range": [gc["heatmap_min"], gc["heatmap_max"]],
                "prediction_unchanged": bool(pred_unchanged and score_unchanged),
                "panel_path": panel_path.relative_to(PROJECT_ROOT).as_posix(),
            }
        )

    # 2. Edge-case & immutability checks
    # Hook accumulation check across repeated runs
    target_layer = model.get_gradcam_target_layer()
    hooks_after_runs = len(target_layer._forward_hooks)

    # Invalid target class check
    dummy_inp = torch.randn(1, 3, 224, 224)
    invalid_cls_raised = False
    try:
        explainer.explain(dummy_inp, target_class=99)
    except ValueError:
        invalid_cls_raised = True

    # Zero-activation/zero-gradient safety check using a dummy linear-conv module producing zero grads
    class _ZeroGradCNN(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
            self.fc = torch.nn.Linear(1, 10)

        def get_gradcam_target_layer(self) -> torch.nn.Module:
            return self.conv

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _ = self.conv(x)
            # Disconnected constant branch -> grad w.r.t. conv activations is None/zero
            return self.fc(torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device))

    zero_res = GradCAMExplainer(_ZeroGradCNN()).explain(torch.zeros(1, 3, 32, 32))
    zero_map_safe = bool(zero_res.heatmap_finite and not zero_res.is_nonzero_map and zero_res.heatmap_max == 0.0)

    # Model weights unchanged check
    weights_unchanged = all(
        torch.equal(weight_snapshot[k], v) for k, v in model.state_dict().items()
    )
    no_param_grads = all(p.grad is None for p in model.parameters())

    if not (hooks_after_runs == 0 and invalid_cls_raised and zero_map_safe and weights_unchanged and no_param_grads):
        raise AssertionError("Grad-CAM verification assertions failed!")

    payload = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_layer": explainer.target_layer_name,
        "checks": {
            "hooks_left_on_target_layer": hooks_after_runs,
            "invalid_target_class_raises_value_error": invalid_cls_raised,
            "zero_map_handled_safely": zero_map_safe,
            "model_weights_unchanged": weights_unchanged,
            "no_parameter_grad_accumulation": no_param_grads,
        },
        "examples": example_records,
    }
    (EVAL_OUTPUTS_DIR / "gradcam_verification.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def _latency_stats(times_ms: list[float], batch_size: int = 1) -> dict[str, Any]:
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "iterations": int(len(arr)),
        "batch_size": int(batch_size),
        "mean_ms": round(mean_ms, 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "throughput_img_per_s": round((batch_size * 1000.0) / max(mean_ms, 1e-9), 2),
    }


def run_cpu_inference_benchmark(
    test_manifest: Path = MANIFESTS_DIR / "test.csv",
    cpu_threads: int = 8,
) -> dict[str, Any]:
    """Benchmark cold load, BS=1/BS=32 forward, preprocess, end-to-end, and Grad-CAM CPU latency."""
    torch.set_num_threads(cpu_threads)
    test_df = pd.read_csv(test_manifest, keep_default_na=False)
    sample_paths = [PROJECT_ROOT / str(p) for p in test_df["relative_path"].head(32).tolist()]

    # Cold load timings
    tc0 = time.perf_counter()
    mnv3_pred = PlantDiseasePredictor(MODELS_DIR / "mobilenet_v3_small_best.pt", device="cpu")
    mnv3_cold_ms = (time.perf_counter() - tc0) * 1000.0

    tc1 = time.perf_counter()
    cnn_pred = PlantDiseasePredictor(MODELS_DIR / "custom_cnn_best.pt", device="cpu")
    cnn_cold_ms = (time.perf_counter() - tc1) * 1000.0

    # Prepare warm tensors
    mnv3_bs1_tensors = []
    cnn_bs1_tensors = []
    decode_224_ms = []
    decode_160_ms = []

    for p in sample_paths[:10]:
        rgb_im, _ = validate_and_load_image(p)
        mnv3_bs1_tensors.append(mnv3_pred.transform(rgb_im).unsqueeze(0))
        cnn_bs1_tensors.append(cnn_pred.transform(rgb_im).unsqueeze(0))

    # Measure decode+preprocess BS=1 (10 warmup + 50 timed)
    for i in range(10):
        im, _ = validate_and_load_image(sample_paths[i % 10])
        _ = mnv3_pred.transform(im).unsqueeze(0)
    for i in range(50):
        t0 = time.perf_counter()
        im, _ = validate_and_load_image(sample_paths[i % 10])
        _ = mnv3_pred.transform(im).unsqueeze(0)
        decode_224_ms.append((time.perf_counter() - t0) * 1000.0)

    for i in range(10):
        im, _ = validate_and_load_image(sample_paths[i % 10])
        _ = cnn_pred.transform(im).unsqueeze(0)
    for i in range(50):
        t0 = time.perf_counter()
        im, _ = validate_and_load_image(sample_paths[i % 10])
        _ = cnn_pred.transform(im).unsqueeze(0)
        decode_160_ms.append((time.perf_counter() - t0) * 1000.0)

    # Model-only BS=1 (10 warmup + 50 timed)
    mnv3_fwd_bs1_ms, cnn_fwd_bs1_ms = [], []
    with torch.inference_mode():
        for i in range(10):
            _ = mnv3_pred.model(mnv3_bs1_tensors[i % 10])
            _ = cnn_pred.model(cnn_bs1_tensors[i % 10])
        for i in range(50):
            t0 = time.perf_counter()
            _ = mnv3_pred.model(mnv3_bs1_tensors[i % 10])
            mnv3_fwd_bs1_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            _ = cnn_pred.model(cnn_bs1_tensors[i % 10])
            cnn_fwd_bs1_ms.append((time.perf_counter() - t1) * 1000.0)

    # End-to-end BS=1 classification (10 warmup + 50 timed)
    mnv3_e2e_bs1_ms, cnn_e2e_bs1_ms = [], []
    for i in range(10):
        _ = mnv3_pred.predict(sample_paths[i % 10], include_gradcam=False)
        _ = cnn_pred.predict(sample_paths[i % 10], include_gradcam=False)
    for i in range(50):
        t0 = time.perf_counter()
        _ = mnv3_pred.predict(sample_paths[i % 10], include_gradcam=False)
        mnv3_e2e_bs1_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        _ = cnn_pred.predict(sample_paths[i % 10], include_gradcam=False)
        cnn_e2e_bs1_ms.append((time.perf_counter() - t1) * 1000.0)

    # Grad-CAM BS=1 for MobileNetV3-Small (5 warmup + 30 timed)
    mnv3_gcam_e2e_ms, mnv3_gcam_only_ms = [], []
    for i in range(5):
        _ = mnv3_pred.predict(sample_paths[i % 10], include_gradcam=True)
    for i in range(30):
        t0 = time.perf_counter()
        res_gc = mnv3_pred.predict(sample_paths[i % 10], include_gradcam=True)
        mnv3_gcam_e2e_ms.append((time.perf_counter() - t0) * 1000.0)
        mnv3_gcam_only_ms.append(float(res_gc["latency_ms"]["gradcam_ms"]))

    # Model-only BS=32 (5 warmup + 15 timed)
    bs32_224 = torch.cat([mnv3_bs1_tensors[i % 10] for i in range(32)], dim=0)
    bs32_160 = torch.cat([cnn_bs1_tensors[i % 10] for i in range(32)], dim=0)
    mnv3_fwd_bs32_ms, cnn_fwd_bs32_ms = [], []
    with torch.inference_mode():
        for _ in range(5):
            _ = mnv3_pred.model(bs32_224)
            _ = cnn_pred.model(bs32_160)
        for _ in range(15):
            t0 = time.perf_counter()
            _ = mnv3_pred.model(bs32_224)
            mnv3_fwd_bs32_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            _ = cnn_pred.model(bs32_160)
            cnn_fwd_bs32_ms.append((time.perf_counter() - t1) * 1000.0)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": "cpu",
        "cpu_threads": int(torch.get_num_threads()),
        "warmup_iterations": {"bs1_cls": 10, "bs1_gradcam": 5, "bs32_fwd": 5},
        "cold_checkpoint_load_ms": {
            "mobilenet_v3_small": round(mnv3_cold_ms, 2),
            "custom_cnn": round(cnn_cold_ms, 2),
        },
        "mobilenet_v3_small": {
            "decode_preprocess_bs1": _latency_stats(decode_224_ms, 1),
            "model_forward_bs1": _latency_stats(mnv3_fwd_bs1_ms, 1),
            "end_to_end_classification_bs1": _latency_stats(mnv3_e2e_bs1_ms, 1),
            "gradcam_explain_only_bs1": _latency_stats(mnv3_gcam_only_ms, 1),
            "end_to_end_with_gradcam_bs1": _latency_stats(mnv3_gcam_e2e_ms, 1),
            "model_forward_bs32": _latency_stats(mnv3_fwd_bs32_ms, 32),
        },
        "custom_cnn": {
            "decode_preprocess_bs1": _latency_stats(decode_160_ms, 1),
            "model_forward_bs1": _latency_stats(cnn_fwd_bs1_ms, 1),
            "end_to_end_classification_bs1": _latency_stats(cnn_e2e_bs1_ms, 1),
            "model_forward_bs32": _latency_stats(cnn_fwd_bs32_ms, 32),
        },
    }
    (EVAL_OUTPUTS_DIR / "inference_benchmark.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def _plot_latency_comparison(bench: dict[str, Any], out_path: Path) -> None:
    labels = [
        "Decode +\nPreprocess",
        "Model Forward\n(BS=1)",
        "End-to-End\nClassification",
        "End-to-End +\nGrad-CAM",
    ]
    mnv3_means = [
        bench["mobilenet_v3_small"]["decode_preprocess_bs1"]["mean_ms"],
        bench["mobilenet_v3_small"]["model_forward_bs1"]["mean_ms"],
        bench["mobilenet_v3_small"]["end_to_end_classification_bs1"]["mean_ms"],
        bench["mobilenet_v3_small"]["end_to_end_with_gradcam_bs1"]["mean_ms"],
    ]
    cnn_means = [
        bench["custom_cnn"]["decode_preprocess_bs1"]["mean_ms"],
        bench["custom_cnn"]["model_forward_bs1"]["mean_ms"],
        bench["custom_cnn"]["end_to_end_classification_bs1"]["mean_ms"],
        0.0,
    ]
    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=160)
    b1 = ax.bar(x[:3] - w / 2, cnn_means[:3], w, label="Custom CNN (160x160)", color=PALETTE_SOFT, edgecolor=PALETTE_DARK)
    b2 = ax.bar(x + np.array([w / 2, w / 2, w / 2, 0.0]), mnv3_means, w, label="MobileNetV3-Small (224x224)", color=PALETTE_DARK, edgecolor=PALETTE_DARK)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f} ms", ha="center", fontsize=8.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylabel("Mean CPU Latency (ms, BS=1)")
    ax.set_title(f"Warm-Start CPU Inference Latency (threads={bench['cpu_threads']})")
    ax.set_ylim(0, max(mnv3_means + cnn_means) * 1.2)
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_phase4_evaluation() -> dict[str, Any]:
    """Execute complete Phase 4 held-out evaluation, calibration, Grad-CAM, and benchmark."""
    EVAL_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    GRADCAM_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(8)

    # 1. Verify frozen Phase 2 & 3 artifacts
    verification = verify_phase4_frozen_artifacts()
    class_mapping = load_class_mapping(CLASS_MAPPING_PATH)
    short_labels = _short_labels_list(class_mapping)

    # 2. Evaluate all 3 frozen candidates on held-out test.csv (n=2,723)
    maj_test = evaluate_majority_baseline_test()
    (EVAL_OUTPUTS_DIR / "majority_baseline_test.json").write_text(
        json.dumps(maj_test, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    cnn_eval = evaluate_checkpoint_on_test(MODELS_DIR / "custom_cnn_best.pt")
    mnv3_eval = evaluate_checkpoint_on_test(MODELS_DIR / "mobilenet_v3_small_best.pt")

    # Persist predictions, classification reports, confusion matrices, and test metrics
    for prefix, res in [("custom_cnn", cnn_eval), ("mobilenet", mnv3_eval)]:
        res["predictions_df"].to_csv(EVAL_OUTPUTS_DIR / f"{prefix}_test_predictions.csv", index=False, encoding="utf-8")
        pd.DataFrame(res["per_class_metrics"]).to_csv(
            EVAL_OUTPUTS_DIR / f"{prefix}_classification_report.csv", index=False, encoding="utf-8"
        )
        cm_df = pd.DataFrame(
            res["confusion_matrix_raw"],
            index=[r["raw_dir_name"] for r in class_mapping],
            columns=[r["raw_dir_name"] for r in class_mapping],
        )
        cm_df.to_csv(EVAL_OUTPUTS_DIR / f"{prefix}_confusion_matrix.csv", encoding="utf-8")

        metrics_payload = {
            k: v
            for k, v in res.items()
            if k not in {"predictions_df", "scores", "y_true"}
        }
        (EVAL_OUTPUTS_DIR / f"{prefix}_test_metrics.json").write_text(
            json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # Confusion matrix & per-class F1 plots
    _plot_confusion_matrix(
        np.array(cnn_eval["confusion_matrix_raw"]),
        short_labels,
        "Custom CNN (160x160) — Test Confusion Matrix (Counts, n=2,723)",
        PLOTS_DIR / "custom_cnn_confusion_matrix.png",
        normalized=False,
    )
    _plot_confusion_matrix(
        np.array(cnn_eval["confusion_matrix_normalized"]),
        short_labels,
        "Custom CNN (160x160) — Test Confusion Matrix (Row-Normalized)",
        PLOTS_DIR / "custom_cnn_confusion_matrix_normalized.png",
        normalized=True,
    )
    _plot_confusion_matrix(
        np.array(mnv3_eval["confusion_matrix_raw"]),
        short_labels,
        "MobileNetV3-Small (224x224) — Test Confusion Matrix (Counts, n=2,723)",
        PLOTS_DIR / "mobilenet_confusion_matrix.png",
        normalized=False,
    )
    _plot_confusion_matrix(
        np.array(mnv3_eval["confusion_matrix_normalized"]),
        short_labels,
        "MobileNetV3-Small (224x224) — Test Confusion Matrix (Row-Normalized)",
        PLOTS_DIR / "mobilenet_confusion_matrix_normalized.png",
        normalized=True,
    )
    _plot_per_class_f1(
        pd.DataFrame(cnn_eval["per_class_metrics"]),
        pd.DataFrame(mnv3_eval["per_class_metrics"]),
        short_labels,
        PLOTS_DIR / "per_class_f1_comparison.png",
    )

    # 3. Calibration reporting (no test-set fitting)
    calibration_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Raw Softmax scores ('Điểm dự đoán của mô hình') evaluated without fitting "
            "post-hoc calibration on held-out test data. High scores do not guarantee correctness."
        ),
        "mobilenet_v3_small": {
            "unweighted_nll": mnv3_eval["test_metrics"]["unweighted_cross_entropy_nll"],
            **mnv3_eval["calibration"],
        },
        "custom_cnn": {
            "unweighted_nll": cnn_eval["test_metrics"]["unweighted_cross_entropy_nll"],
            **cnn_eval["calibration"],
        },
    }
    (EVAL_OUTPUTS_DIR / "calibration_summary.json").write_text(
        json.dumps(calibration_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _plot_reliability_and_scores(
        mnv3_eval["calibration"],
        cnn_eval["calibration"],
        mnv3_eval["predictions_df"],
        PLOTS_DIR / "reliability_diagram.png",
        PLOTS_DIR / "prediction_score_distribution.png",
    )

    # 4. Error analysis & Grad-CAM verification + examples
    error_analysis = run_error_analysis(mnv3_eval["predictions_df"])
    gradcam_verification = run_gradcam_verification_and_examples(mnv3_eval["predictions_df"])

    # 5. CPU inference benchmark
    inference_benchmark = run_cpu_inference_benchmark(cpu_threads=8)
    _plot_latency_comparison(inference_benchmark, PLOTS_DIR / "inference_latency_comparison.png")

    # 6. Combine Validation (from Phase 3) + Held-Out Test Comparison
    val_comp_df = pd.read_csv(
        TRAINING_OUTPUTS_DIR / "model_comparison_validation.csv", keep_default_na=False
    ).set_index("model_id")
    comp_rows = []
    for model_id, display_name, test_metrics_dict, top3_val, params_total, ckpt_mb, bs1_ms in [
        (
            "majority_baseline",
            "Majority Baseline",
            maj_test["test_metrics"],
            None,
            0,
            0.0,
            0.0,
        ),
        (
            "custom_cnn",
            "Custom CNN (160x160)",
            cnn_eval["test_metrics"],
            cnn_eval["test_metrics"]["top3_accuracy"],
            cnn_eval["parameter_counts"]["total_params"],
            cnn_eval["checkpoint_size_mb"],
            inference_benchmark["custom_cnn"]["end_to_end_classification_bs1"]["mean_ms"],
        ),
        (
            "mobilenet_v3_small",
            "MobileNetV3-Small (224x224)",
            mnv3_eval["test_metrics"],
            mnv3_eval["test_metrics"]["top3_accuracy"],
            mnv3_eval["parameter_counts"]["total_params"],
            mnv3_eval["checkpoint_size_mb"],
            inference_benchmark["mobilenet_v3_small"]["end_to_end_classification_bs1"]["mean_ms"],
        ),
    ]:
        v_row = val_comp_df.loc[model_id]
        val_acc = float(v_row["val_accuracy"])
        val_f1 = float(v_row["val_macro_f1"])
        test_acc = float(test_metrics_dict["accuracy"])
        test_f1 = float(test_metrics_dict["macro_f1"])

        comp_rows.append(
            {
                "model_id": model_id,
                "display_name": display_name,
                "input_resolution": str(v_row["input_resolution"]),
                "val_accuracy": round(val_acc, 6),
                "val_macro_f1": round(val_f1, 6),
                "test_accuracy": round(test_acc, 6),
                "test_macro_precision": round(float(test_metrics_dict["macro_precision"]), 6),
                "test_macro_recall": round(float(test_metrics_dict["macro_recall"]), 6),
                "test_macro_f1": round(test_f1, 6),
                "test_weighted_f1": round(float(test_metrics_dict["weighted_f1"]), 6),
                "test_top3_accuracy": round(float(top3_val), 6) if top3_val is not None else None,
                "gap_acc_test_minus_val": round(test_acc - val_acc, 6),
                "gap_f1_test_minus_val": round(test_f1 - val_f1, 6),
                "total_params": int(params_total),
                "checkpoint_size_mb": float(ckpt_mb),
                "training_duration_s": float(v_row["training_duration_s"]),
                "cpu_e2e_bs1_mean_ms": float(bs1_ms),
            }
        )

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(EVAL_OUTPUTS_DIR / "model_comparison_test.csv", index=False, encoding="utf-8")
    _plot_test_comparison(comp_df, PLOTS_DIR / "test_model_comparison.png")

    # 7. Unified Streamlit-ready evaluation summary
    dataset_stats = json.loads((OUTPUTS_DIR / "dataset_statistics.json").read_text(encoding="utf-8"))
    model_selection = json.loads((TRAINING_OUTPUTS_DIR / "model_selection.json").read_text(encoding="utf-8"))

    evaluation_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "verification": verification,
        "dataset": {
            "original_total_images": dataset_stats["original_total_images"],
            "clean_retained_images": dataset_stats["clean_retained_images"],
            "num_classes": dataset_stats["num_classes"],
            "split_counts": dataset_stats["split_summary"],
        },
        "selected_model": {
            "architecture": model_selection["selected_architecture"],
            "checkpoint": model_selection["selected_checkpoint"],
            "checkpoint_sha256": model_selection["checkpoint_sha256"],
            "selection_metric": model_selection["selection_metric"],
            "selection_preserved_unchanged": True,
            "input_size": model_selection["input_size"],
            "gradcam_target_layer": model_selection["gradcam_target_layer"],
        },
        "model_comparison": comp_rows,
        "selected_model_test_metrics": mnv3_eval["test_metrics"],
        "selected_model_per_class": mnv3_eval["per_class_metrics"],
        "selected_model_top_confusions": mnv3_eval["top_confusion_pairs"],
        "custom_cnn_test_metrics": cnn_eval["test_metrics"],
        "majority_baseline_test": maj_test["test_metrics"],
        "calibration_summary": calibration_summary,
        "inference_benchmark": inference_benchmark,
        "error_analysis_summary": {
            "total_test_samples": error_analysis["total_test_samples"],
            "total_errors": error_analysis["total_errors"],
        },
        "gradcam_verification": gradcam_verification,
        "artifact_references": {
            "mobilenet_combined_history": "outputs/training/mobilenet_combined_history.csv",
            "custom_cnn_history": "outputs/training/custom_cnn_history.csv",
            "mobilenet_confusion_matrix": "outputs/evaluation/mobilenet_confusion_matrix.csv",
            "custom_cnn_confusion_matrix": "outputs/evaluation/custom_cnn_confusion_matrix.csv",
            "mobilenet_classification_report": "outputs/evaluation/mobilenet_classification_report.csv",
            "custom_cnn_classification_report": "outputs/evaluation/custom_cnn_classification_report.csv",
        },
        "limitations": [
            "Incomplete physical-leaf identity metadata (20.73% unresolved) and 149 ambiguous pHash<=6 cross-split pairs mean residual same-leaf correlation cannot be ruled out.",
            "PlantVillage laboratory/studio backgrounds do not generalize directly to uncontrolled field environments.",
            "Closed-set 10-class tomato classifier: unrelated plants or unseen diseases may receive high prediction scores.",
            "Raw Softmax scores ('Điểm dự đoán của mô hình') are not calibrated clinical/agricultural probabilities.",
        ],
    }
    (EVAL_OUTPUTS_DIR / "evaluation_summary.json").write_text(
        json.dumps(evaluation_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return evaluation_summary
