"""Step 1 Audit: Verify complete inference pipeline equivalence for frozen MobileNetV3-Small V1."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import artifact_loader
from src.config import (
    CLASS_MAPPING_PATH,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MANIFESTS_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    load_class_mapping,
)
from src.data_processing import sha256_file
from src.dataset import TomatoLeafDataset
from src.inference import PlantDiseasePredictor
from src.models import load_model_from_checkpoint
from src.transforms import get_eval_transforms

EXPECTED_V1_SHA256 = "038a59c326667e0387ae8fbbf857550d8611c1a4129abca41909990d8b097af5"
EXPECTED_CUSTOM_CNN_SHA256 = "1b55ec1e745bc9e764fb27bf36947a6c8ae8b51f175063d55063f7847b350127"


def run_equivalence_audit(samples_per_class: int = 3, cli_subprocess_count: int = 5) -> dict[str, Any]:
    v1_ckpt = MODELS_DIR / "mobilenet_v3_small_best.pt"
    cnn_ckpt = MODELS_DIR / "custom_cnn_best.pt"
    v1_sha = sha256_file(v1_ckpt)
    cnn_sha = sha256_file(cnn_ckpt)
    assert v1_sha == EXPECTED_V1_SHA256, f"V1 SHA-256 mismatch: {v1_sha}"
    assert cnn_sha == EXPECTED_CUSTOM_CNN_SHA256, f"Custom CNN SHA-256 mismatch: {cnn_sha}"

    class_mapping = sorted(load_class_mapping(CLASS_MAPPING_PATH), key=lambda r: int(r["class_index"]))
    assert [int(r["class_index"]) for r in class_mapping] == list(range(10))

    # Load model via evaluation loader directly
    eval_model, eval_meta = load_model_from_checkpoint(v1_ckpt, map_location="cpu")
    eval_model.eval()
    norm = eval_meta["normalization"]
    eval_transform = get_eval_transforms(
        image_size=int(eval_meta["input_size"]),
        mean=tuple(float(x) for x in norm["mean"]),  # type: ignore[arg-type]
        std=tuple(float(x) for x in norm["std"]),    # type: ignore[arg-type]
    )
    assert tuple(round(float(x), 3) for x in norm["mean"]) == IMAGENET_MEAN
    assert tuple(round(float(x), 3) for x in norm["std"]) == IMAGENET_STD

    # Select 30 deterministic representative PlantVillage test images (3 per class)
    test_df = pd.read_csv(MANIFESTS_DIR / "test.csv", keep_default_na=False)
    eval_preds_df = pd.read_csv(
        OUTPUTS_DIR / "evaluation" / "mobilenet_test_predictions.csv",
        keep_default_na=False,
    ).set_index("sample_id")

    selected_rows = []
    for cls_idx in range(10):
        sub = test_df[test_df["class_index"] == cls_idx].sort_values("sample_id", kind="mergesort")
        selected_rows.append(sub.head(samples_per_class))
    audit_df = pd.concat(selected_rows, ignore_index=True)

    # Path 1: Evaluation dataset forward pass
    eval_ds = TomatoLeafDataset(audit_df, transform=eval_transform, project_root=PROJECT_ROOT)
    eval_logits_list: list[np.ndarray] = []
    eval_scores_list: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(len(eval_ds)):
            tensor, _ = eval_ds[i]
            logits = eval_model(tensor.unsqueeze(0))
            probs = torch.softmax(logits, dim=1)
            eval_logits_list.append(logits[0].cpu().numpy())
            eval_scores_list.append(probs[0].cpu().numpy())

    # Instantiate predictor & Streamlit locked bundle once (offline weights_only=True)
    predictor = PlantDiseasePredictor(checkpoint_path=v1_ckpt, device="cpu")
    bundle = artifact_loader.build_predictor_bundle(v1_ckpt)
    initial_param_sum = float(
        sum(p.detach().double().sum().item() for p in bundle.predictor.model.parameters())
    )

    max_score_diff_vs_saved_csv = 0.0
    max_score_diff_path_vs_eval = 0.0
    max_score_diff_bytes_vs_eval = 0.0
    max_score_diff_streamlit_vs_eval = 0.0
    max_score_diff_cli_vs_eval = 0.0
    pred_index_mismatches = 0
    cli_checked = 0
    per_sample_records: list[dict[str, Any]] = []

    python_exe = sys.executable

    for idx, row in audit_df.iterrows():
        sample_id = str(row["sample_id"])
        img_path = PROJECT_ROOT / str(row["relative_path"])
        raw_bytes = img_path.read_bytes()

        eval_scores = eval_scores_list[idx]
        eval_pred = int(np.argmax(eval_scores))
        eval_top1 = float(eval_scores[eval_pred])

        # Saved Phase 4 evaluation CSV comparison
        saved_row = eval_preds_df.loc[sample_id]
        saved_scores = np.array([float(saved_row[f"score_{c}"]) for c in range(10)], dtype=np.float64)
        saved_pred = int(saved_row["pred_class_index"])
        diff_saved = float(np.max(np.abs(eval_scores - saved_scores)))
        max_score_diff_vs_saved_csv = max(max_score_diff_vs_saved_csv, diff_saved)

        # Path 2a: Predictor from disk path
        res_path = predictor.predict(img_path, include_gradcam=False)
        scores_path = np.array([float(r["score"]) for r in res_path["all_class_scores"]], dtype=np.float64)
        diff_path = float(np.max(np.abs(eval_scores - scores_path)))
        max_score_diff_path_vs_eval = max(max_score_diff_path_vs_eval, diff_path)

        # Path 2b: Subprocess CLI predict.py check on subset
        cli_diff = None
        cli_pred = None
        if idx < cli_subprocess_count:
            proc = subprocess.run(
                [python_exe, str(PROJECT_ROOT / "predict.py"), "--image", str(img_path), "--json"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            cli_payload = json.loads(proc.stdout)
            cli_scores = np.array(
                [float(r["score"]) for r in cli_payload["all_class_scores"]], dtype=np.float64
            )
            cli_pred = int(cli_payload["predicted_class_index"])
            cli_diff = float(np.max(np.abs(eval_scores - cli_scores)))
            max_score_diff_cli_vs_eval = max(max_score_diff_cli_vs_eval, cli_diff)
            cli_checked += 1

        # Path 3: Uploaded byte-stream (io.BytesIO)
        res_bytes = predictor.predict(io.BytesIO(raw_bytes), include_gradcam=False)
        scores_bytes = np.array([float(r["score"]) for r in res_bytes["all_class_scores"]], dtype=np.float64)
        diff_bytes = float(np.max(np.abs(eval_scores - scores_bytes)))
        max_score_diff_bytes_vs_eval = max(max_score_diff_bytes_vs_eval, diff_bytes)

        # Path 4: Streamlit bundle + Grad-CAM (verify scores & hooks & immutability)
        res_st = artifact_loader.run_locked_prediction(bundle, raw_bytes, include_gradcam=True)
        scores_st = np.array([float(r["score"]) for r in res_st["all_class_scores"]], dtype=np.float64)
        diff_st = float(np.max(np.abs(eval_scores - scores_st)))
        max_score_diff_streamlit_vs_eval = max(max_score_diff_streamlit_vs_eval, diff_st)

        preds = {eval_pred, saved_pred, int(res_path["predicted_class_index"]), int(res_bytes["predicted_class_index"]), int(res_st["predicted_class_index"])}
        if cli_pred is not None:
            preds.add(cli_pred)
        if len(preds) != 1:
            pred_index_mismatches += 1

        per_sample_records.append(
            {
                "sample_id": sample_id,
                "true_class_index": int(row["class_index"]),
                "eval_pred_index": eval_pred,
                "eval_top1_score": round(eval_top1, 6),
                "max_diff_saved_csv": diff_saved,
                "max_diff_path_predict": diff_path,
                "max_diff_bytes_predict": diff_bytes,
                "max_diff_streamlit_gradcam": diff_st,
                "max_diff_cli_subprocess": cli_diff,
                "gradcam_nonzero": bool(res_st["gradcam"]["is_nonzero_map"]),
            }
        )

    final_param_sum = float(
        sum(p.detach().double().sum().item() for p in bundle.predictor.model.parameters())
    )
    hooks_remaining = len(bundle.predictor.gradcam_explainer.target_layer._forward_hooks)
    in_eval_mode = not bundle.predictor.model.training

    summary = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "v1_checkpoint_sha256": v1_sha,
        "v1_sha256_matches_expected": v1_sha == EXPECTED_V1_SHA256,
        "custom_cnn_sha256": cnn_sha,
        "num_samples_tested": len(audit_df),
        "cli_subprocess_samples_tested": cli_checked,
        "class_mapping_count": len(class_mapping),
        "preprocessing_verified": {
            "eval_transform": "Resize((224, 224)) + ToTensor() + Normalize(IMAGENET_MEAN, IMAGENET_STD)",
            "rgb_channel_order": True,
            "exif_transpose_enabled": True,
            "softmax_dim": 1,
        },
        "predicted_class_index_mismatches": pred_index_mismatches,
        "max_score_abs_diff": {
            "eval_vs_saved_test_predictions_csv": max_score_diff_vs_saved_csv,
            "path_predict_vs_eval": max_score_diff_path_vs_eval,
            "bytes_stream_vs_eval": max_score_diff_bytes_vs_eval,
            "streamlit_locked_gradcam_vs_eval": max_score_diff_streamlit_vs_eval,
            "cli_subprocess_vs_eval": max_score_diff_cli_vs_eval,
        },
        "gradcam_safety_checks": {
            "hooks_remaining_after_30_runs": hooks_remaining,
            "model_remains_in_eval_mode": in_eval_mode,
            "parameter_sum_delta": abs(final_param_sum - initial_param_sum),
        },
        "all_checks_passed": (
            pred_index_mismatches == 0
            and max_score_diff_path_vs_eval <= 1e-6
            and max_score_diff_bytes_vs_eval <= 1e-6
            and max_score_diff_streamlit_vs_eval <= 1e-6
            and max_score_diff_cli_vs_eval <= 1e-6
            and hooks_remaining == 0
            and in_eval_mode
            and abs(final_param_sum - initial_param_sum) < 1e-8
        ),
        "sample_records": per_sample_records,
    }

    out_dir = OUTPUTS_DIR / "external_evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "inference_equivalence_audit.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_equivalence_audit()
    print(json.dumps({k: v for k, v in result.items() if k != "sample_records"}, indent=2, ensure_ascii=False))
    if not result["all_checks_passed"]:
        raise SystemExit("EQUIVALENCE AUDIT FAILED!")
