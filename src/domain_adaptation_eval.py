"""Final retrospective V2 evaluation, statistical uncertainty, calibration, robustness, Grad-CAM, and benchmark."""

from __future__ import annotations

import io
import json
import math
import time
from collections import defaultdict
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
from PIL import Image, ImageEnhance, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from src.config import (
    CLASS_MAPPING_PATH,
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
from src.domain_adaptation import (
    DA_EVALUATION_DIR,
    DA_ROOT_DIR,
    DA_TRAINING_DIR,
    EXPECTED_V1_SHA256,
    V1_CHECKPOINT_PATH,
    V2_BEST_CHECKPOINT_PATH,
    _resolve_reproduction_dirs,
    _verify_frozen_manifests_and_splits,
    verify_domain_adaptation_artifacts,
    verify_phase65b_frozen_artifacts,
)
from src.evaluation import (
    GRADCAM_OUTPUTS_DIR,
    compute_expected_calibration_error,
    compute_top_k_accuracy,
)
from src.external_evaluation import EXTERNAL_EVAL_DIR, _replace_studio_background
from src.gradcam import GradCAMExplainer, overlay_heatmap_on_rgb
from src.inference import PlantDiseasePredictor
from src.metrics import compute_classification_metrics
from src.models import count_parameters, load_model_from_checkpoint
from src.trainer import configure_cpu_threads
from src.transforms import get_eval_transforms


def _wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (lower, upper) in [0, 1]."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)


def _predict_manifest(
    model: nn.Module,
    manifest_df: pd.DataFrame,
    eval_transform: Any,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run deterministic inference on manifest DataFrame returning (y_true, logits, scores)."""
    model.eval()
    tensors: list[torch.Tensor] = []
    targets: list[int] = []
    logits_batches: list[np.ndarray] = []

    with torch.inference_mode():
        for _, row in manifest_df.iterrows():
            img_path = PROJECT_ROOT / str(row["relative_path"])
            with Image.open(img_path) as pil_img:
                rgb_img = ImageOps.exif_transpose(pil_img).convert("RGB")
            tensors.append(eval_transform(rgb_img))
            targets.append(int(row["class_index"]))
            if len(tensors) == batch_size:
                batch_x = torch.stack(tensors, dim=0)
                logits_batches.append(model(batch_x).cpu().numpy())
                tensors.clear()
        if tensors:
            batch_x = torch.stack(tensors, dim=0)
            logits_batches.append(model(batch_x).cpu().numpy())

    logits_np = np.vstack(logits_batches)
    scores_np = torch.softmax(torch.from_numpy(logits_np), dim=1).numpy()
    y_true = np.array(targets, dtype=np.int64)
    return y_true, logits_np, scores_np


def _compute_threshold_stats(
    y_true: np.ndarray,
    scores_np: np.ndarray,
    thresholds: tuple[float, ...] = (0.70, 0.85, 0.90, 0.95, 0.99),
) -> dict[str, Any]:
    y_pred = np.argmax(scores_np, axis=1)
    top1 = np.max(scores_np, axis=1)
    correct_mask = y_pred == y_true
    err_scores = top1[~correct_mask]
    ok_scores = top1[correct_mask]

    auroc = (
        round(float(roc_auc_score(correct_mask.astype(int), top1)), 6)
        if len(np.unique(correct_mask)) == 2
        else None
    )
    rows = []
    n_total = len(y_true)
    for thr in thresholds:
        accepted_mask = top1 >= thr
        acc_count = int(accepted_mask.sum())
        acc_correct = int((accepted_mask & correct_mask).sum())
        rows.append(
            {
                "threshold": thr,
                "incorrect_above_or_equal": int((err_scores >= thr).sum()),
                "incorrect_missed_pct": round(float((err_scores >= thr).mean() * 100.0), 2) if len(err_scores) else 0.0,
                "correct_below": int((ok_scores < thr).sum()),
                "coverage_pct": round((acc_count / max(n_total, 1)) * 100.0, 2),
                "accepted_count": acc_count,
                "accepted_accuracy": round(acc_correct / acc_count, 6) if acc_count > 0 else None,
            }
        )
    return {
        "n_samples": int(n_total),
        "n_correct": int(correct_mask.sum()),
        "n_incorrect": int((~correct_mask).sum()),
        "score_correctness_auroc": auroc,
        "thresholds": rows,
    }


def _evaluate_domain_test_suite(
    model: nn.Module,
    manifest_path: Path,
    class_mapping: list[dict[str, Any]],
    eval_transform: Any,
    domain_tag: str,
) -> tuple[dict[str, Any], pd.DataFrame, np.ndarray, np.ndarray]:
    """Evaluate frozen V2 checkpoint on one held-out test manifest."""
    map_by_idx = {int(r["class_index"]): r for r in class_mapping}
    df = pd.read_csv(manifest_path, keep_default_na=False)
    y_true, logits_np, scores_np = _predict_manifest(model, df, eval_transform)
    y_pred = np.argmax(scores_np, axis=1)

    present_classes = sorted(set(y_true.tolist()))
    absent_classes = [c for c in range(EXPECTED_NUM_CLASSES) if c not in present_classes]

    rep_present = classification_report(
        y_true, y_pred, labels=present_classes, output_dict=True, zero_division=0
    )
    rep_all10 = classification_report(
        y_true, y_pred, labels=list(range(EXPECTED_NUM_CLASSES)), output_dict=True, zero_division=0
    )

    n_total = len(y_true)
    n_correct = int((y_true == y_pred).sum())
    n_incorrect = int(n_total - n_correct)
    acc = float(n_correct / n_total)
    ci_low, ci_high = _wilson_ci_95(n_correct, n_total)
    top3_acc = compute_top_k_accuracy(scores_np, y_true, k=3)
    cal = compute_expected_calibration_error(scores_np, y_true, n_bins=15)
    nll = float(
        nn.CrossEntropyLoss(reduction="mean")(
            torch.from_numpy(logits_np), torch.from_numpy(y_true)
        ).item()
    )
    thr_stats = _compute_threshold_stats(y_true, scores_np)

    absent_spill = {
        map_by_idx[c]["canonical_label_en"]: int((y_pred == c).sum()) for c in absent_classes
    }

    per_class_rows = []
    for c in range(EXPECTED_NUM_CLASSES):
        rec_c = map_by_idx[c]
        r_m = rep_all10[str(c)]
        per_class_rows.append(
            {
                "class_index": c,
                "canonical_label_en": rec_c["canonical_label_en"],
                "display_label_vi": rec_c["display_label_vi"],
                "in_ground_truth": c in present_classes,
                "precision": round(float(r_m["precision"]), 6),
                "recall": round(float(r_m["recall"]), 6),
                "f1_score": round(float(r_m["f1-score"]), 6),
                "support": int(r_m["support"]),
                "predicted_count": int((y_pred == c).sum()),
            }
        )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(EXPECTED_NUM_CLASSES)))
    raw_names = [map_by_idx[c]["raw_dir_name"] for c in range(EXPECTED_NUM_CLASSES)]
    cm_df = pd.DataFrame(cm, index=raw_names, columns=raw_names)

    pred_rows = []
    for i, row in df.iterrows():
        sc = scores_np[i]
        top3 = np.argsort(-sc, kind="stable")[:3]
        p_i = int(y_pred[i])
        t_i = int(y_true[i])
        pred_rows.append(
            {
                "sample_id": row["sample_id"],
                "relative_path": row["relative_path"],
                "group_id": row.get("ext_group_id", row.get("unified_group_id", row["sample_id"])),
                "true_class_index": t_i,
                "true_label_en": map_by_idx[t_i]["canonical_label_en"],
                "pred_class_index": p_i,
                "pred_label_en": map_by_idx[p_i]["canonical_label_en"],
                "pred_label_vi": map_by_idx[p_i]["display_label_vi"],
                "is_correct": bool(p_i == t_i),
                "top1_score": round(float(sc[p_i]), 6),
                "top2_label_en": map_by_idx[int(top3[1])]["canonical_label_en"],
                "top2_score": round(float(sc[int(top3[1])]), 6),
                "top3_label_en": map_by_idx[int(top3[2])]["canonical_label_en"],
                "top3_score": round(float(sc[int(top3[2])]), 6),
                "in_top3": bool(t_i in top3),
            }
        )
    preds_df = pd.DataFrame(pred_rows)

    metrics = {
        "domain": domain_tag,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": sha256_file(manifest_path),
        "n_samples": int(n_total),
        "supported_class_count": len(present_classes),
        "correct_count": n_correct,
        "incorrect_count": n_incorrect,
        "accuracy": round(acc, 6),
        "accuracy_wilson_95ci": [ci_low, ci_high],
        "top3_accuracy": round(top3_acc, 6),
        "macro_precision_supported": round(float(rep_present["macro avg"]["precision"]), 6),
        "macro_recall_supported": round(float(rep_present["macro avg"]["recall"]), 6),
        "macro_f1_supported": round(float(rep_present["macro avg"]["f1-score"]), 6),
        "weighted_f1": round(float(rep_present["weighted avg"]["f1-score"]), 6),
        "macro_precision_all10": round(float(rep_all10["macro avg"]["precision"]), 6),
        "macro_recall_all10": round(float(rep_all10["macro avg"]["recall"]), 6),
        "macro_f1_all10": round(float(rep_all10["macro avg"]["f1-score"]), 6),
        "unweighted_nll": round(nll, 6),
        "ece_15_bins": cal["ece"],
        "mean_top1_score_all": cal["mean_top1_score_all"],
        "mean_top1_score_correct": cal["mean_top1_score_correct"],
        "mean_top1_score_incorrect": cal["mean_top1_score_incorrect"],
        "score_correctness_auroc": thr_stats["score_correctness_auroc"],
        "absent_class_spillover": absent_spill,
        "per_class_report": per_class_rows,
        "calibration_bins": cal["bins"],
    }
    return metrics, preds_df, logits_np, scores_np


def _paired_bootstrap_diff(
    v1_correct: np.ndarray,
    v2_correct: np.ndarray,
    group_ids: list[str],
    n_boot: int = 5000,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Compute paired group-aware bootstrap 95% CI for accuracy difference (V2 - V1)."""
    group_indices: dict[str, list[int]] = defaultdict(list)
    for i, gid in enumerate(group_ids):
        group_indices[str(gid)].append(i)
    groups = list(group_indices.values())
    n_groups = len(groups)

    both_ok = int((v1_correct & v2_correct).sum())
    v1_err_v2_ok = int((~v1_correct & v2_correct).sum())
    v1_ok_v2_err = int((v1_correct & ~v2_correct).sum())
    both_err = int((~v1_correct & ~v2_correct).sum())
    obs_diff = float(v2_correct.mean() - v1_correct.mean())

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen_g = rng.integers(0, n_groups, size=n_groups)
        idxs = [i for g_idx in chosen_g for i in groups[g_idx]]
        diffs[b] = v2_correct[idxs].mean() - v1_correct[idxs].mean()

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return {
        "n_samples": int(len(v1_correct)),
        "n_groups": int(n_groups),
        "n_bootstrap": int(n_boot),
        "both_correct": both_ok,
        "v1_wrong_v2_right": v1_err_v2_ok,
        "v1_right_v2_wrong": v1_ok_v2_err,
        "both_wrong": both_err,
        "accuracy_diff_v2_minus_v1": round(obs_diff, 6),
        "bootstrap_95ci_diff": [round(float(ci_low), 6), round(float(ci_high), 6)],
    }


def _run_validation_only_temperature_scaling(
    v2_model: nn.Module,
    eval_transform: Any,
    pv_test_logits: np.ndarray,
    pv_test_targets: np.ndarray,
    pd_test_logits: np.ndarray,
    pd_test_targets: np.ndarray,
) -> dict[str, Any]:
    """Fit positive temperature scalar ONLY on balanced validation logits (never test sets)."""
    pv_val_df = pd.read_csv(MANIFESTS_DIR / "val.csv", keep_default_na=False)
    pd_val_df = pd.read_csv(MANIFESTS_DIR / "external_plantdoc_val.csv", keep_default_na=False)

    pv_y, pv_logits, _ = _predict_manifest(v2_model, pv_val_df, eval_transform)
    pd_y, pd_logits, _ = _predict_manifest(v2_model, pd_val_df, eval_transform)

    t_pv_l = torch.from_numpy(pv_logits)
    t_pv_y = torch.from_numpy(pv_y)
    t_pd_l = torch.from_numpy(pd_logits)
    t_pd_y = torch.from_numpy(pd_y)

    log_temp = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=60)
    ce = nn.CrossEntropyLoss(reduction="mean")

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        # 50/50 domain-balanced validation NLL objective
        loss = 0.5 * ce(t_pv_l / temp, t_pv_y) + 0.5 * ce(t_pd_l / temp, t_pd_y)
        loss.backward()
        return loss

    opt.step(_closure)
    fitted_T = float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())

    def _eval_temp(logits_np: np.ndarray, y_np: np.ndarray, temp: float) -> dict[str, Any]:
        scaled = logits_np / temp
        scores = torch.softmax(torch.from_numpy(scaled), dim=1).numpy()
        nll = float(nn.CrossEntropyLoss(reduction="mean")(torch.from_numpy(scaled), torch.from_numpy(y_np)).item())
        ece = compute_expected_calibration_error(scores, y_np, n_bins=15)["ece"]
        return {"nll": round(nll, 6), "ece_15_bins": ece}

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "fitted_on": "Balanced Validation Sets Only (0.5 * NLL(PV_Val) + 0.5 * NLL(PD_Val)); test sets untouched",
        "fitted_temperature": round(fitted_T, 6),
        "plantvillage_val": {"raw": _eval_temp(pv_logits, pv_y, 1.0), "temp_scaled": _eval_temp(pv_logits, pv_y, fitted_T)},
        "plantdoc_val": {"raw": _eval_temp(pd_logits, pd_y, 1.0), "temp_scaled": _eval_temp(pd_logits, pd_y, fitted_T)},
        "plantvillage_test_retrospective": {"raw": _eval_temp(pv_test_logits, pv_test_targets, 1.0), "temp_scaled": _eval_temp(pv_test_logits, pv_test_targets, fitted_T)},
        "plantdoc_test_retrospective": {"raw": _eval_temp(pd_test_logits, pd_test_targets, 1.0), "temp_scaled": _eval_temp(pd_test_logits, pd_test_targets, fitted_T)},
        "disclaimer": "Temperature scaling does not alter argmax predictions or detect OOD images; uncalibrated raw Softmax metrics remain primary.",
    }


def _run_v2_robustness_diagnostic(
    v2_model: nn.Module,
    eval_transform: Any,
    v1_diag_path: Path = EXTERNAL_EVAL_DIR / "v1_robustness_diagnostics.json",
) -> dict[str, Any]:
    """Evaluate V2 on exact same 100 PlantVillage Val diagnostic subset & perturbations as V1."""
    val_df = pd.read_csv(MANIFESTS_DIR / "val.csv", keep_default_na=False)
    selected = [
        val_df[val_df["class_index"] == c].sort_values("sample_id", kind="mergesort").head(10)
        for c in range(EXPECTED_NUM_CLASSES)
    ]
    diag_df = pd.concat(selected, ignore_index=True)

    base_images: list[Image.Image] = []
    y_true_list: list[int] = []
    for _, row in diag_df.iterrows():
        with Image.open(PROJECT_ROOT / str(row["relative_path"])) as im:
            base_images.append(im.convert("RGB"))
        y_true_list.append(int(row["class_index"]))
    y_true = np.array(y_true_list, dtype=np.int64)

    rng = np.random.default_rng(RANDOM_SEED)

    def _jpeg_compress(im: Image.Image, q: int) -> Image.Image:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        with Image.open(buf) as dec:
            return dec.convert("RGB")

    def _zoom_out(im: Image.Image, scale: float, bg_rgb: tuple[int, int, int] | None) -> Image.Image:
        w, h = im.size
        nw, nh = int(w * scale), int(h * scale)
        small = im.resize((nw, nh), Image.Resampling.BILINEAR)
        if bg_rgb is None:
            canvas_arr = rng.integers(35, 130, size=(h, w, 3), dtype=np.uint8)
            canvas = Image.fromarray(cv2.GaussianBlur(canvas_arr, (9, 9), 0))
        else:
            canvas = Image.new("RGB", (w, h), bg_rgb)
        canvas.paste(small, ((w - nw) // 2, (h - nh) // 2))
        return canvas

    scenarios = [
        ("clean_val_subset", "Clean PlantVillage Val (n=100)", lambda im: im),
        ("brightness_0.6x", "Brightness 0.6× (Darker)", lambda im: ImageEnhance.Brightness(im).enhance(0.6)),
        ("brightness_1.4x", "Brightness 1.4× (Brighter)", lambda im: ImageEnhance.Brightness(im).enhance(1.4)),
        ("contrast_0.6x", "Contrast 0.6× (Low)", lambda im: ImageEnhance.Contrast(im).enhance(0.6)),
        ("contrast_1.4x", "Contrast 1.4× (High)", lambda im: ImageEnhance.Contrast(im).enhance(1.4)),
        ("jpeg_q50", "JPEG Compression (q=50)", lambda im: _jpeg_compress(im, 50)),
        ("jpeg_q20", "JPEG Compression (q=20)", lambda im: _jpeg_compress(im, 20)),
        ("scale_0.65_neutral_bg", "Scale 0.65× (Neutral Studio Border)", lambda im: _zoom_out(im, 0.65, (128, 128, 128))),
        ("scale_0.65_cluttered_bg", "Scale 0.65× (Cluttered Surround)", lambda im: _zoom_out(im, 0.65, None)),
        ("bg_substituted_foliage_noise", "Background Substitution (Synthetic Clutter)", lambda im: _replace_studio_background(im, rng)[0]),
    ]

    v1_diag = json.loads(v1_diag_path.read_text(encoding="utf-8"))
    v1_by_id = {r["scenario_id"]: r for r in v1_diag["scenarios"]}

    comparison_rows = []
    v2_model.eval()
    with torch.inference_mode():
        for sid, label, fn in scenarios:
            preds, confs = [], []
            for im in base_images:
                t = eval_transform(fn(im)).unsqueeze(0)
                probs = torch.softmax(v2_model(t), dim=1)[0].cpu().numpy()
                preds.append(int(np.argmax(probs)))
                confs.append(float(np.max(probs)))
            m = compute_classification_metrics(y_true, np.array(preds, dtype=np.int64), EXPECTED_NUM_CLASSES)
            v1_r = v1_by_id[sid]
            comparison_rows.append(
                {
                    "scenario_id": sid,
                    "label": label,
                    "v1_accuracy": v1_r["accuracy"],
                    "v2_accuracy": m["accuracy"],
                    "acc_delta_v2_minus_v1": round(m["accuracy"] - v1_r["accuracy"], 6),
                    "v1_macro_f1": v1_r["macro_f1"],
                    "v2_macro_f1": m["macro_f1"],
                    "f1_delta_v2_minus_v1": round(m["macro_f1"] - v1_r["macro_f1"], 6),
                    "v2_mean_top1_score": round(float(np.mean(confs)), 6),
                }
            )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_split": "val.csv (identical 100 validation images, seed=42)",
        "scenarios": comparison_rows,
    }


def _verify_v2_gradcam_and_benchmark(
    pd_test_df: pd.DataFrame,
    v1_preds_df: pd.DataFrame,
    v2_preds_df: pd.DataFrame,
    v1_ckpt_path: Path = V1_CHECKPOINT_PATH,
    v2_ckpt_path: Path = V2_BEST_CHECKPOINT_PATH,
    gradcam_dir: Path = GRADCAM_OUTPUTS_DIR,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Grad-CAM verification (V1 vs V2 local panel) and CPU latency benchmark for V2."""
    gradcam_dir.mkdir(parents=True, exist_ok=True)
    v2_pred = PlantDiseasePredictor(checkpoint_path=v2_ckpt_path, device="cpu")
    v1_pred = PlantDiseasePredictor(checkpoint_path=v1_ckpt_path, device="cpu")

    initial_sum = float(sum(p.detach().double().sum().item() for p in v2_pred.model.parameters()))
    # Deterministic examples: improved (V1 wrong, V2 right), both correct, remaining error (V2 wrong)
    merged = v2_preds_df.merge(
        v1_preds_df[["sample_id", "is_correct", "pred_label_en", "top1_score"]],
        on="sample_id",
        suffixes=("_v2", "_v1"),
    )
    improved = merged[(~merged["is_correct_v1"]) & (merged["is_correct_v2"])].head(2)
    still_wrong = merged[~merged["is_correct_v2"]].head(1)
    both_right = merged[(merged["is_correct_v1"]) & (merged["is_correct_v2"])].head(1)
    chosen = pd.concat([improved, both_right, still_wrong], ignore_index=True)

    gcam_records = []
    fig, axes = plt.subplots(len(chosen), 3, figsize=(10.5, 3.1 * len(chosen)))
    if len(chosen) == 1:
        axes = np.array([axes])

    for idx, row in chosen.iterrows():
        img_path = PROJECT_ROOT / str(row["relative_path"])
        res_cls_only = v2_pred.predict(img_path, include_gradcam=False)
        res_v2 = v2_pred.predict(img_path, include_gradcam=True)
        res_v1 = v1_pred.predict(img_path, include_gradcam=True)

        assert res_cls_only["predicted_class_index"] == res_v2["predicted_class_index"]
        assert abs(res_cls_only["top1_score"] - res_v2["top1_score"]) <= 1e-6

        gc2 = res_v2["gradcam"]
        gc1 = res_v1["gradcam"]
        gcam_records.append(
            {
                "sample_id": str(row["sample_id"]),
                "true_label_en": str(row["true_label_en"]),
                "v1_pred_en": res_v1["predicted_label_en"],
                "v1_score": round(res_v1["top1_score"], 4),
                "v2_pred_en": res_v2["predicted_label_en"],
                "v2_score": round(res_v2["top1_score"], 4),
                "target_layer": gc2["target_layer_name"],
                "activation_shape": gc2["activation_shape"],
                "gradients_finite": gc2["gradients_finite"],
                "heatmap_finite": gc2["heatmap_finite"],
                "is_nonzero_map": gc2["is_nonzero_map"],
                "prediction_consistent": True,
            }
        )

        axes[idx, 0].imshow(gc2["model_input_rgb"])
        axes[idx, 0].set_title(f"{row['sample_id']}\nTrue: {row['true_label_en']}", fontsize=8.5)
        axes[idx, 1].imshow(gc1["overlay_rgb"])
        axes[idx, 1].set_title(f"V1: {res_v1['predicted_label_en']}\n({res_v1['top1_score']*100:.1f}%)", fontsize=8.5)
        axes[idx, 2].imshow(gc2["overlay_rgb"])
        axes[idx, 2].set_title(f"V2: {res_v2['predicted_label_en']}\n({res_v2['top1_score']*100:.1f}%)", fontsize=8.5)

    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Local-Only PlantDoc V1 vs V2 Grad-CAM Comparison (backbone.features.12)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(gradcam_dir / "v1_vs_v2_gradcam_comparison.png", dpi=150)
    plt.close(fig)

    final_sum = float(sum(p.detach().double().sum().item() for p in v2_pred.model.parameters()))
    hooks_left = len(v2_pred.gradcam_explainer.target_layer._forward_hooks)
    gradcam_summary = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_layer": v2_pred.gradcam_explainer.target_layer_name,
        "hooks_remaining": hooks_left,
        "model_weights_unchanged": abs(final_sum - initial_sum) < 1e-8,
        "parameter_grad_accumulation": any(p.grad is not None for p in v2_pred.model.parameters()),
        "examples": gcam_records,
    }

    # CPU benchmark matching Phase 4 protocol (8 threads, warm-up + measured runs)
    t_cold0 = time.perf_counter()
    _ = PlantDiseasePredictor(checkpoint_path=v2_ckpt_path, device="cpu")
    cold_ms = (time.perf_counter() - t_cold0) * 1000.0

    pv_sample_paths = [
        PROJECT_ROOT / str(r)
        for r in pd.read_csv(MANIFESTS_DIR / "test.csv", usecols=["relative_path"])["relative_path"].head(20)
    ]
    sample_bytes_list = [p.read_bytes() for p in pv_sample_paths]
    sample_tensors = [
        v2_pred.transform(Image.open(io.BytesIO(b)).convert("RGB")).unsqueeze(0)
        for b in sample_bytes_list
    ]

    for i in range(10):
        _ = v2_pred.predict(sample_bytes_list[i % len(sample_bytes_list)], include_gradcam=False)
    for i in range(5):
        _ = v2_pred.predict(sample_bytes_list[i % len(sample_bytes_list)], include_gradcam=True)

    def _stats(times_ms: list[float], batch_sz: int = 1) -> dict[str, Any]:
        arr = np.array(times_ms, dtype=np.float64)
        mean_ms = float(arr.mean())
        return {
            "iterations": len(times_ms),
            "batch_size": batch_sz,
            "mean_ms": round(mean_ms, 3),
            "median_ms": round(float(np.median(arr)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "throughput_img_per_s": round((batch_sz * 1000.0) / max(mean_ms, 1e-6), 2),
        }

    fwd_times, e2e_times, gc_only_times, e2e_gc_times = [], [], [], []
    with torch.inference_mode():
        for i in range(50):
            t0 = time.perf_counter()
            _ = v2_pred.model(sample_tensors[i % len(sample_tensors)])
            fwd_times.append((time.perf_counter() - t0) * 1000.0)

    for i in range(50):
        res = v2_pred.predict(sample_bytes_list[i % len(sample_bytes_list)], include_gradcam=False)
        e2e_times.append(res["latency_ms"]["total_classification_ms"])

    for i in range(30):
        res = v2_pred.predict(sample_bytes_list[i % len(sample_bytes_list)], include_gradcam=True)
        gc_only_times.append(res["latency_ms"]["gradcam_ms"])
        e2e_gc_times.append(res["latency_ms"]["total_classification_ms"] + res["latency_ms"]["gradcam_ms"])

    batch_tensor = torch.cat((sample_tensors * 2)[:32], dim=0)
    bs32_times = []
    with torch.inference_mode():
        for _ in range(5):
            _ = v2_pred.model(batch_tensor)
        for _ in range(15):
            t0 = time.perf_counter()
            _ = v2_pred.model(batch_tensor)
            bs32_times.append((time.perf_counter() - t0) * 1000.0)

    p_counts = count_parameters(v2_pred.model)
    bench_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": "cpu",
        "cpu_threads": int(torch.get_num_threads()),
        "checkpoint_sha256": sha256_file(v2_ckpt_path),
        "checkpoint_size_mb": round(v2_ckpt_path.stat().st_size / (1024 * 1024), 4),
        "total_params": p_counts["total_params"],
        "cold_checkpoint_load_ms": round(cold_ms, 2),
        "model_forward_bs1": _stats(fwd_times, 1),
        "end_to_end_classification_bs1": _stats(e2e_times, 1),
        "gradcam_explain_only_bs1": _stats(gc_only_times, 1),
        "end_to_end_with_gradcam_bs1": _stats(e2e_gc_times, 1),
        "model_forward_bs32": _stats(bs32_times, 32),
    }
    return gradcam_summary, bench_summary


def _generate_v2_evaluation_plots(
    class_mapping: list[dict[str, Any]],
    v1_pv: dict[str, Any],
    v2_pv: dict[str, Any],
    v1_pd: dict[str, Any],
    v2_pd: dict[str, Any],
    v2_pd_cm: pd.DataFrame,
    robustness_comp: dict[str, Any],
    overconf_comp: dict[str, Any],
    plots_dir: Path = PLOTS_DIR,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    # 1. Cross-domain V1 vs V2 comparison
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    metrics_keys = ["Accuracy", "Macro F1", "Top-3 Acc"]
    pv_v1 = [v1_pv["accuracy"], v1_pv["macro_f1"], v1_pv["top3_accuracy"]]
    pv_v2 = [v2_pv["accuracy"], v2_pv["macro_f1_supported"], v2_pv["top3_accuracy"]]
    x = np.arange(3)
    axes[0].bar(x - 0.18, pv_v1, 0.35, label="V1", color="#64748B")
    axes[0].bar(x + 0.18, pv_v2, 0.35, label="V2", color="#14532D")
    axes[0].set_title("PlantVillage Test (n=2,723, 10 lớp)", fontweight="bold")
    axes[0].set_xticks(x, metrics_keys)
    axes[0].set_ylim(0, 1.12)
    axes[0].legend()
    for i, (a, b) in enumerate(zip(pv_v1, pv_v2)):
        axes[0].text(i - 0.18, a + 0.015, f"{a:.3f}", ha="center", fontsize=8.5)
        axes[0].text(i + 0.18, b + 0.015, f"{b:.3f}", ha="center", fontsize=8.5)

    pd_v1_m = v1_pd["metrics_supported_8_classes"]
    pd_v1 = [pd_v1_m["accuracy"], pd_v1_m["macro_f1"], pd_v1_m["top3_accuracy"]]
    pd_v2 = [v2_pd["accuracy"], v2_pd["macro_f1_supported"], v2_pd["top3_accuracy"]]
    axes[1].bar(x - 0.18, pd_v1, 0.35, label="V1", color="#B45309")
    axes[1].bar(x + 0.18, pd_v2, 0.35, label="V2", color="#16A34A")
    axes[1].set_title("PlantDoc Test (n=68, 8 lớp có ground-truth)", fontweight="bold")
    axes[1].set_xticks(x, metrics_keys)
    axes[1].set_ylim(0, 1.12)
    axes[1].legend()
    for i, (a, b) in enumerate(zip(pd_v1, pd_v2)):
        axes[1].text(i - 0.18, a + 0.015, f"{a:.3f}", ha="center", fontsize=8.5)
        axes[1].text(i + 0.18, b + 0.015, f"{b:.3f}", ha="center", fontsize=8.5)
    fig.suptitle("V1 vs V2 Retrospective Benchmark Across Studio & Web Domains", fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "v1_vs_v2_cross_domain_comparison.png", dpi=180)
    plt.close(fig)

    # 2. V2 PlantDoc Confusion Matrix
    short_labels = [r["canonical_label_en"] for r in sorted(class_mapping, key=lambda item: int(item["class_index"]))]
    cm_arr = v2_pd_cm.to_numpy(dtype=int)
    fig2, ax2 = plt.subplots(figsize=(9.5, 7.5))
    im = ax2.imshow(cm_arr, cmap="Greens")
    ax2.set_xticks(range(10))
    ax2.set_yticks(range(10))
    ax2.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=8.5)
    ax2.set_yticklabels(short_labels, fontsize=8.5)
    ax2.set_xlabel("Predicted Class (Unmasked 10-class output)", fontweight="bold")
    ax2.set_ylabel("True External Class (PlantDoc Test)", fontweight="bold")
    ax2.set_title("MobileNetV3-Small V2 on PlantDoc Test (n=68)", fontweight="bold")
    max_v = max(int(cm_arr.max()), 1)
    for r in range(10):
        for c_i in range(10):
            val = int(cm_arr[r, c_i])
            if val > 0:
                ax2.text(c_i, r, str(val), ha="center", va="center", color="white" if val > max_v * 0.55 else "#0F172A", fontsize=9, fontweight="bold" if r == c_i else "normal")
    fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    fig2.tight_layout()
    fig2.savefig(plots_dir / "v2_plantdoc_confusion_matrix.png", dpi=180)
    plt.close(fig2)

    # 3. Per-class PlantDoc F1 V1 vs V2
    v1_pc = {int(r["class_index"]): float(r["f1_score"]) for r in v1_pd["per_class_report"] if r["in_external_ground_truth"]}
    v2_pc = {int(r["class_index"]): float(r["f1_score"]) for r in v2_pd["per_class_report"] if r["in_ground_truth"]}
    sup_idx = sorted(v2_pc.keys())
    lbls = [short_labels[c] for c in sup_idx]
    fig3, ax3 = plt.subplots(figsize=(10.2, 4.8))
    xp = np.arange(len(sup_idx))
    ax3.bar(xp - 0.18, [v1_pc[c] for c in sup_idx], 0.35, label="V1", color="#B45309")
    ax3.bar(xp + 0.18, [v2_pc[c] for c in sup_idx], 0.35, label="V2", color="#14532D")
    ax3.set_xticks(xp, lbls, rotation=28, ha="right")
    ax3.set_ylim(0, 1.10)
    ax3.set_ylabel("F1-score")
    ax3.set_title("PlantDoc Test Per-Class F1: V1 vs V2 (8 Supported Classes)", fontweight="bold")
    ax3.legend()
    fig3.tight_layout()
    fig3.savefig(plots_dir / "v1_vs_v2_plantdoc_per_class_f1.png", dpi=180)
    plt.close(fig3)

    # 4. Robustness V1 vs V2
    scens = robustness_comp["scenarios"]
    fig4, ax4 = plt.subplots(figsize=(10.0, 5.4))
    y_pos = np.arange(len(scens))
    ax4.barh(y_pos - 0.18, [s["v1_accuracy"] for s in scens], height=0.34, label="V1 Accuracy", color="#B45309")
    ax4.barh(y_pos + 0.18, [s["v2_accuracy"] for s in scens], height=0.34, label="V2 Accuracy", color="#14532D")
    ax4.set_yticks(y_pos, [s["label"] for s in scens], fontsize=8.8)
    ax4.invert_yaxis()
    ax4.set_xlim(0, 1.12)
    ax4.set_xlabel("Accuracy")
    ax4.set_title("PlantVillage Validation Robustness Diagnostic (n=100): V1 vs V2", fontweight="bold")
    ax4.legend()
    fig4.tight_layout()
    fig4.savefig(plots_dir / "v1_vs_v2_robustness_comparison.png", dpi=180)
    plt.close(fig4)

    # 5. Calibration & Overconfidence
    fig5, axes5 = plt.subplots(1, 2, figsize=(11.5, 4.6))
    axes5[0].plot([0, 1], [0, 1], "--", color="#64748B", label="Ideal")
    for bins, name, col in (
        (v1_pd.get("calibration_bins", []), f"V1 PD (ECE={v1_pd['metrics_supported_8_classes']['ece_15_bins']:.3f})", "#B45309"),
        (v2_pd["calibration_bins"], f"V2 PD (ECE={v2_pd['ece_15_bins']:.3f})", "#14532D"),
    ):
        non_empty = [b for b in bins if b.get("count", 0) > 0]
        if non_empty:
            axes5[0].plot([b["mean_score"] for b in non_empty], [b["accuracy"] for b in non_empty], marker="o", label=name, color=col)
    axes5[0].set_title("PlantDoc Reliability Diagram")
    axes5[0].set_xlabel("Mean Top-1 Softmax Score")
    axes5[0].set_ylabel("Empirical Accuracy")
    axes5[0].legend(fontsize=8.5)
    axes5[0].grid(alpha=0.25)

    v1_th = overconf_comp["plantdoc"]["v1"]["thresholds"]
    v2_th = overconf_comp["plantdoc"]["v2"]["thresholds"]
    th_labels = [f"{r['threshold']:.2f}" for r in v2_th]
    xt = np.arange(len(th_labels))
    axes5[1].bar(xt - 0.18, [r["incorrect_above_or_equal"] for r in v1_th], 0.35, label="V1 Errors >= thr", color="#B45309")
    axes5[1].bar(xt + 0.18, [r["incorrect_above_or_equal"] for r in v2_th], 0.35, label="V2 Errors >= thr", color="#14532D")
    axes5[1].set_xticks(xt, th_labels)
    axes5[1].set_xlabel("Score Threshold")
    axes5[1].set_ylabel("Incorrect Count Above Threshold")
    axes5[1].set_title("PlantDoc High-Confidence Errors vs Threshold")
    axes5[1].legend(fontsize=8.5)
    fig5.tight_layout()
    fig5.savefig(plots_dir / "v1_vs_v2_calibration_overconfidence.png", dpi=180)
    plt.close(fig5)


def validate_reproduced_v2_checkpoint(
    v2_checkpoint: Path | str,
    expected_parent_sha256: str,
    expected_v2_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate a reproduced V2 checkpoint against parent V1 SHA-256 and frozen manifests."""
    ckpt = Path(v2_checkpoint)
    pv_shas, ext_shas = _verify_frozen_manifests_and_splits()
    _, meta = load_model_from_checkpoint(ckpt, map_location="cpu")

    if str(meta.get("architecture", "")).lower() != "mobilenet_v3_small":
        raise ValueError(f"Expected mobilenet_v3_small V2 checkpoint, got {meta.get('architecture')!r}")
    if int(meta.get("input_size", 0)) != MOBILENET_IMAGE_SIZE:
        raise ValueError(f"Expected input_size={MOBILENET_IMAGE_SIZE}, got {meta.get('input_size')!r}")

    norm = meta.get("normalization")
    if not isinstance(norm, dict) or not (
        np.allclose(norm.get("mean", []), IMAGENET_MEAN, atol=1e-4)
        and np.allclose(norm.get("std", []), IMAGENET_STD, atol=1e-4)
    ):
        raise ValueError("V2 checkpoint normalization metadata does not match ImageNet statistics.")

    expected_mapping = sorted(load_class_mapping(CLASS_MAPPING_PATH), key=lambda r: int(r["class_index"]))
    actual_mapping = sorted(meta.get("class_mapping", []), key=lambda r: int(r["class_index"]))
    if [r.get("raw_dir_name") for r in expected_mapping] != [r.get("raw_dir_name") for r in actual_mapping]:
        raise ValueError("V2 checkpoint class_mapping does not match frozen class_mapping.json.")

    rec_parent = meta.get("parent_v1_checkpoint_sha256")
    if str(rec_parent or "") != expected_parent_sha256:
        raise AssertionError(
            f"V2 checkpoint parent_v1_checkpoint_sha256 ({rec_parent}) != validated parent V1 SHA-256 ({expected_parent_sha256})."
        )

    rec_man = meta.get("manifest_checksums") or {}
    expected_pairs = {
        "pv_train": pv_shas["train.csv"],
        "pv_val": pv_shas["val.csv"],
        "pd_train": ext_shas["external_plantdoc_train.csv"],
        "pd_val": ext_shas["external_plantdoc_val.csv"],
    }
    for k, exp_h in expected_pairs.items():
        if str(rec_man.get(k, "")) != exp_h:
            raise ValueError(f"V2 checkpoint manifest checksum mismatch for '{k}': {rec_man.get(k)!r} != {exp_h!r}")

    actual_v2_sha = sha256_file(ckpt)
    if expected_v2_sha256 is not None and actual_v2_sha != expected_v2_sha256:
        raise AssertionError(
            f"V2 checkpoint SHA-256 mismatch: {actual_v2_sha} != {expected_v2_sha256}"
        )

    return {
        "checkpoint_path": str(ckpt),
        "checkpoint_sha256": actual_v2_sha,
        "parent_v1_checkpoint_sha256": str(rec_parent),
        "model_version": str(meta.get("model_version", "v2_reproduced")),
        "experiment_mode": str(meta.get("experiment_mode", "reproduction")),
    }


def run_final_v2_evaluation(
    threads: int = 8,
    reproduction_mode: bool = False,
    reproduction_dir: Path | str | None = None,
    reproduction_run_id: str | None = None,
    parent_v1_checkpoint: Path | str | None = None,
    v2_checkpoint: Path | str | None = None,
    expected_parent_sha256: str | None = None,
    v1_selection_json: Path | str | None = None,
) -> dict[str, Any]:
    """Execute complete post-selection retrospective V2 evaluation on frozen PV & PlantDoc test sets."""
    configure_cpu_threads(threads)
    frozen_check = verify_domain_adaptation_artifacts(
        reproduction_mode=reproduction_mode,
        parent_v1_checkpoint=parent_v1_checkpoint,
        expected_parent_sha256=expected_parent_sha256,
        v1_selection_json=v1_selection_json,
    )

    if reproduction_mode:
        da_root, _, da_eval_dir, plots_dir, ckpt_dir = _resolve_reproduction_dirs(
            reproduction_run_id=reproduction_run_id,
            output_dir=reproduction_dir,
        )
        gradcam_dir = da_root / "gradcam"
        v1_ckpt_path = Path(parent_v1_checkpoint) if parent_v1_checkpoint is not None else V1_CHECKPOINT_PATH
        dep_path = da_root / "deployment_selection.json"
        if not dep_path.is_file():
            raise FileNotFoundError(
                f"Reproduced deployment_selection.json not found at '{dep_path}'. Run train_domain_adaptation.py --reproduction-mode first."
            )
        dep_sel = json.loads(dep_path.read_text(encoding="utf-8"))
        v2_ckpt_path = Path(v2_checkpoint) if v2_checkpoint is not None else (
            PROJECT_ROOT / str(dep_sel.get("selected_checkpoint", ckpt_dir / "mobilenet_v3_small_v2_reproduced_best.pt"))
        )
        validate_reproduced_v2_checkpoint(
            v2_checkpoint=v2_ckpt_path,
            expected_parent_sha256=str(frozen_check["v1_checkpoint_sha256"]),
            expected_v2_sha256=str(dep_sel.get("selected_checkpoint_sha256")) if dep_sel.get("v2_accepted") else None,
        )
        exp_mode = "reproduction"
    else:
        da_root = DA_ROOT_DIR
        da_eval_dir = DA_EVALUATION_DIR
        plots_dir = PLOTS_DIR
        gradcam_dir = GRADCAM_OUTPUTS_DIR
        v1_ckpt_path = V1_CHECKPOINT_PATH
        v2_ckpt_path = V2_BEST_CHECKPOINT_PATH
        dep_path = DA_ROOT_DIR / "deployment_selection.json"
        if not dep_path.is_file():
            raise FileNotFoundError("deployment_selection.json must be frozen before running V2 test evaluation.")
        dep_sel = json.loads(dep_path.read_text(encoding="utf-8"))
        exp_mode = "original_published"

    da_eval_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    v2_model, v2_meta = load_model_from_checkpoint(v2_ckpt_path, map_location="cpu")
    v2_sha = sha256_file(v2_ckpt_path)
    class_mapping = sorted(load_class_mapping(CLASS_MAPPING_PATH), key=lambda r: int(r["class_index"]))
    eval_tf = get_eval_transforms(MOBILENET_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD)

    # 1. Evaluate V2 on PlantVillage Held-Out Test (n=2,723)
    pv_test_path = MANIFESTS_DIR / "test.csv"
    v2_pv_metrics, v2_pv_preds, pv_logits, pv_scores = _evaluate_domain_test_suite(
        v2_model, pv_test_path, class_mapping, eval_tf, "plantvillage_test"
    )
    v2_pv_preds.to_csv(da_eval_dir / "v2_plantvillage_test_predictions.csv", index=False, encoding="utf-8")
    pd.DataFrame(v2_pv_metrics["per_class_report"]).to_csv(
        da_eval_dir / "v2_plantvillage_classification_report.csv", index=False, encoding="utf-8"
    )
    pv_cm = confusion_matrix(
        v2_pv_preds["true_class_index"].to_numpy(),
        v2_pv_preds["pred_class_index"].to_numpy(),
        labels=list(range(EXPECTED_NUM_CLASSES)),
    )
    raw_names = [r["raw_dir_name"] for r in class_mapping]
    pd.DataFrame(pv_cm, index=raw_names, columns=raw_names).to_csv(
        da_eval_dir / "v2_plantvillage_confusion_matrix.csv", encoding="utf-8"
    )
    (da_eval_dir / "v2_plantvillage_test_metrics.json").write_text(
        json.dumps(v2_pv_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 2. Evaluate V2 on PlantDoc Held-Out Test (n=68, unmasked 10-class)
    pd_test_path = MANIFESTS_DIR / "external_plantdoc_test.csv"
    v2_pd_metrics, v2_pd_preds, pd_logits, pd_scores = _evaluate_domain_test_suite(
        v2_model, pd_test_path, class_mapping, eval_tf, "plantdoc_test"
    )
    v2_pd_preds.to_csv(da_eval_dir / "v2_plantdoc_test_predictions.csv", index=False, encoding="utf-8")
    pd.DataFrame(v2_pd_metrics["per_class_report"]).to_csv(
        da_eval_dir / "v2_plantdoc_classification_report.csv", index=False, encoding="utf-8"
    )
    pd_cm = confusion_matrix(
        v2_pd_preds["true_class_index"].to_numpy(),
        v2_pd_preds["pred_class_index"].to_numpy(),
        labels=list(range(EXPECTED_NUM_CLASSES)),
    )
    v2_pd_cm_df = pd.DataFrame(pd_cm, index=raw_names, columns=raw_names)
    v2_pd_cm_df.to_csv(da_eval_dir / "v2_plantdoc_confusion_matrix.csv", encoding="utf-8")
    (da_eval_dir / "v2_plantdoc_test_metrics.json").write_text(
        json.dumps(v2_pd_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 3. Load or compute V1 baseline predictions (strictly using parent_v1_checkpoint in reproduction mode)
    v1_model, _ = load_model_from_checkpoint(v1_ckpt_path, map_location="cpu")
    if reproduction_mode:
        v1_pv_rep_m, v1_pv_preds, _, v1_pv_score_arr = _evaluate_domain_test_suite(
            v1_model, pv_test_path, class_mapping, eval_tf, "plantvillage_test"
        )
        v1_pv_preds.to_csv(da_eval_dir / "v1_reproduced_plantvillage_test_predictions.csv", index=False, encoding="utf-8")
        v1_pv_m = {
            "accuracy": v1_pv_rep_m["accuracy"],
            "macro_f1": v1_pv_rep_m["macro_f1_supported"],
            "weighted_f1": v1_pv_rep_m["weighted_f1"],
            "top3_accuracy": v1_pv_rep_m["top3_accuracy"],
            "unweighted_cross_entropy_nll": v1_pv_rep_m["unweighted_nll"],
        }
        v1_cal = {"ece": v1_pv_rep_m["ece_15_bins"]}
        v1_pv_y_arr = v1_pv_preds["true_class_index"].to_numpy(dtype=np.int64)

        v1_pd_rep_m, v1_pd_preds, _, v1_pd_scores = _evaluate_domain_test_suite(
            v1_model, pd_test_path, class_mapping, eval_tf, "plantdoc_test"
        )
        v1_pd_preds.to_csv(da_eval_dir / "v1_reproduced_plantdoc_test_predictions.csv", index=False, encoding="utf-8")
        v1_pd_y = v1_pd_preds["true_class_index"].to_numpy(dtype=np.int64)
        v1_pd_m = {
            "accuracy": v1_pd_rep_m["accuracy"],
            "macro_f1": v1_pd_rep_m["macro_f1_supported"],
            "weighted_f1": v1_pd_rep_m["weighted_f1"],
            "top3_accuracy": v1_pd_rep_m["top3_accuracy"],
            "ece_15_bins": v1_pd_rep_m["ece_15_bins"],
            "unweighted_nll": v1_pd_rep_m["unweighted_nll"],
        }
        v1_pd_m_all10 = {"macro_f1_10": v1_pd_rep_m["macro_f1_all10"]}
        v1_pd_m_full = {
            "metrics_supported_8_classes": v1_pd_m,
            "calibration_bins": v1_pd_rep_m["calibration_bins"],
            "per_class_report": [
                {**r, "in_external_ground_truth": r["in_ground_truth"]}
                for r in v1_pd_rep_m["per_class_report"]
            ],
        }
    else:
        v1_eval_sum = json.loads((OUTPUTS_DIR / "evaluation" / "evaluation_summary.json").read_text(encoding="utf-8"))
        v1_pv_m = v1_eval_sum["selected_model_test_metrics"]
        v1_cal = json.loads((OUTPUTS_DIR / "evaluation" / "calibration_summary.json").read_text(encoding="utf-8"))["mobilenet_v3_small"]
        v1_pv_preds = pd.read_csv(OUTPUTS_DIR / "evaluation" / "mobilenet_test_predictions.csv", keep_default_na=False)
        v1_pd_m_full = json.loads((EXTERNAL_EVAL_DIR / "v1_plantdoc_test_metrics.json").read_text(encoding="utf-8"))
        v1_pd_preds = pd.read_csv(EXTERNAL_EVAL_DIR / "v1_plantdoc_test_predictions.csv", keep_default_na=False)
        v1_pd_m = v1_pd_m_full["metrics_supported_8_classes"]
        v1_pd_m_all10 = v1_pd_m_full["metrics_all_10_classes_zero_for_absent"]
        v1_pv_y_arr = v1_pv_preds["true_class_index"].to_numpy(dtype=np.int64)
        v1_pv_score_arr = v1_pv_preds[[f"score_{c}" for c in range(10)]].to_numpy(dtype=np.float64)

        v1_pd_y, _, v1_pd_scores = _predict_manifest(v1_model, pd.read_csv(pd_test_path, keep_default_na=False), eval_tf)
        v1_pd_cal = compute_expected_calibration_error(v1_pd_scores, v1_pd_y, n_bins=15)
        v1_pd_m_full["calibration_bins"] = v1_pd_cal["bins"]

    pv_v1_corr = v1_pv_preds["is_correct"].astype(str).str.lower().to_numpy() == "true"
    pv_v2_corr = v2_pv_preds["is_correct"].to_numpy(dtype=bool)
    pd_v1_corr = v1_pd_preds["is_correct"].astype(str).str.lower().to_numpy() == "true"
    pd_v2_corr = v2_pd_preds["is_correct"].to_numpy(dtype=bool)

    paired_analysis = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_mode": exp_mode,
        "note": "Retrospective comparison on frozen test benchmarks (V1 test results were already observed in Phase 4/6.5A).",
        "plantvillage_test": _paired_bootstrap_diff(
            pv_v1_corr, pv_v2_corr, v2_pv_preds["group_id"].astype(str).tolist()
        ),
        "plantdoc_test": _paired_bootstrap_diff(
            pd_v1_corr, pd_v2_corr, v2_pd_preds["group_id"].astype(str).tolist()
        ),
    }
    (da_eval_dir / "v1_vs_v2_paired_analysis.json").write_text(
        json.dumps(paired_analysis, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    comp_rows = [
        {
            "domain": "PlantVillage Held-Out Test (n=2,723, 10 classes)",
            "model_version": "V1_REPRODUCED" if reproduction_mode else "V1",
            "accuracy": round(float(v1_pv_m["accuracy"]), 6),
            "macro_f1_supported": round(float(v1_pv_m["macro_f1"]), 6),
            "macro_f1_all10": round(float(v1_pv_m["macro_f1"]), 6),
            "weighted_f1": round(float(v1_pv_m["weighted_f1"]), 6),
            "top3_accuracy": round(float(v1_pv_m["top3_accuracy"]), 6),
            "ece_15_bins": round(float(v1_cal["ece"]), 6),
            "nll": round(float(v1_pv_m["unweighted_cross_entropy_nll"]), 6),
            "correct_count": int(pv_v1_corr.sum()),
            "incorrect_count": int((~pv_v1_corr).sum()),
        },
        {
            "domain": "PlantVillage Held-Out Test (n=2,723, 10 classes)",
            "model_version": "V2_REPRODUCED" if reproduction_mode else "V2",
            "accuracy": v2_pv_metrics["accuracy"],
            "macro_f1_supported": v2_pv_metrics["macro_f1_supported"],
            "macro_f1_all10": v2_pv_metrics["macro_f1_all10"],
            "weighted_f1": v2_pv_metrics["weighted_f1"],
            "top3_accuracy": v2_pv_metrics["top3_accuracy"],
            "ece_15_bins": v2_pv_metrics["ece_15_bins"],
            "nll": v2_pv_metrics["unweighted_nll"],
            "correct_count": v2_pv_metrics["correct_count"],
            "incorrect_count": v2_pv_metrics["incorrect_count"],
        },
        {
            "domain": "PlantDoc Held-Out Test (n=68, 8 ground-truth classes, unmasked)",
            "model_version": "V1_REPRODUCED" if reproduction_mode else "V1",
            "accuracy": round(float(v1_pd_m["accuracy"]), 6),
            "macro_f1_supported": round(float(v1_pd_m["macro_f1"]), 6),
            "macro_f1_all10": round(float(v1_pd_m_all10["macro_f1_10"]), 6),
            "weighted_f1": round(float(v1_pd_m["weighted_f1"]), 6),
            "top3_accuracy": round(float(v1_pd_m["top3_accuracy"]), 6),
            "ece_15_bins": round(float(v1_pd_m["ece_15_bins"]), 6),
            "nll": round(float(v1_pd_m["unweighted_nll"]), 6),
            "correct_count": int(pd_v1_corr.sum()),
            "incorrect_count": int((~pd_v1_corr).sum()),
        },
        {
            "domain": "PlantDoc Held-Out Test (n=68, 8 ground-truth classes, unmasked)",
            "model_version": "V2_REPRODUCED" if reproduction_mode else "V2",
            "accuracy": v2_pd_metrics["accuracy"],
            "macro_f1_supported": v2_pd_metrics["macro_f1_supported"],
            "macro_f1_all10": v2_pd_metrics["macro_f1_all10"],
            "weighted_f1": v2_pd_metrics["weighted_f1"],
            "top3_accuracy": v2_pd_metrics["top3_accuracy"],
            "ece_15_bins": v2_pd_metrics["ece_15_bins"],
            "nll": v2_pd_metrics["unweighted_nll"],
            "correct_count": v2_pd_metrics["correct_count"],
            "incorrect_count": v2_pd_metrics["incorrect_count"],
        },
    ]
    pd.DataFrame(comp_rows).to_csv(da_eval_dir / "v1_vs_v2_comparison.csv", index=False, encoding="utf-8")

    # 4. Overconfidence & Threshold analysis (V1 vs V2)
    overconf_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_mode": exp_mode,
        "plantvillage": {
            "v1": {
                **_compute_threshold_stats(v1_pv_y_arr, v1_pv_score_arr),
                "ece_15_bins": v1_cal["ece"],
                "nll": v1_pv_m["unweighted_cross_entropy_nll"],
            },
            "v2": {
                **_compute_threshold_stats(v2_pv_preds["true_class_index"].to_numpy(dtype=np.int64), pv_scores),
                "ece_15_bins": v2_pv_metrics["ece_15_bins"],
                "nll": v2_pv_metrics["unweighted_nll"],
            },
        },
        "plantdoc": {
            "v1": {
                **_compute_threshold_stats(v1_pd_y, v1_pd_scores),
                "ece_15_bins": v1_pd_m["ece_15_bins"],
                "nll": v1_pd_m["unweighted_nll"],
            },
            "v2": {
                **_compute_threshold_stats(v2_pd_preds["true_class_index"].to_numpy(dtype=np.int64), pd_scores),
                "ece_15_bins": v2_pd_metrics["ece_15_bins"],
                "nll": v2_pd_metrics["unweighted_nll"],
            },
        },
    }
    (da_eval_dir / "v1_vs_v2_overconfidence_analysis.json").write_text(
        json.dumps(overconf_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 5. Validation-only temperature scaling (optional Section 18)
    temp_res = _run_validation_only_temperature_scaling(
        v2_model=v2_model,
        eval_transform=eval_tf,
        pv_test_logits=pv_logits,
        pv_test_targets=v2_pv_preds["true_class_index"].to_numpy(dtype=np.int64),
        pd_test_logits=pd_logits,
        pd_test_targets=v2_pd_preds["true_class_index"].to_numpy(dtype=np.int64),
    )
    (da_eval_dir / "v2_temperature_scaling.json").write_text(
        json.dumps(temp_res, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 6. Robustness Diagnostic V1 vs V2
    robust_comp = _run_v2_robustness_diagnostic(v2_model, eval_tf)
    (da_eval_dir / "v1_vs_v2_robustness_comparison.json").write_text(
        json.dumps(robust_comp, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 7. Grad-CAM & CPU Benchmark
    gradcam_sum, bench_sum = _verify_v2_gradcam_and_benchmark(
        pd.read_csv(pd_test_path, keep_default_na=False),
        v1_pd_preds,
        v2_pd_preds,
        v1_ckpt_path=v1_ckpt_path,
        v2_ckpt_path=v2_ckpt_path,
        gradcam_dir=gradcam_dir,
    )
    (da_eval_dir / "v2_gradcam_verification.json").write_text(
        json.dumps(gradcam_sum, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (da_eval_dir / "v2_inference_benchmark.json").write_text(
        json.dumps(bench_sum, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 8. Aggregate plots
    _generate_v2_evaluation_plots(
        class_mapping=class_mapping,
        v1_pv=v1_pv_m,
        v2_pv=v2_pv_metrics,
        v1_pd=v1_pd_m_full,
        v2_pd=v2_pd_metrics,
        v2_pd_cm=v2_pd_cm_df,
        robustness_comp=robust_comp,
        overconf_comp=overconf_payload,
        plots_dir=plots_dir,
    )

    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_mode": exp_mode,
        "parent_v1_checkpoint_sha256": str(frozen_check["v1_checkpoint_sha256"]),
        "v2_checkpoint_sha256": v2_sha,
        "deployment_decision": dep_sel,
        "comparison_table": comp_rows,
        "paired_analysis": paired_analysis,
        "temperature_scaling": temp_res,
        "robustness_comparison": robust_comp["scenarios"],
        "gradcam_verification": gradcam_sum,
        "inference_benchmark": bench_sum,
    }
    (da_eval_dir / "v2_evaluation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
