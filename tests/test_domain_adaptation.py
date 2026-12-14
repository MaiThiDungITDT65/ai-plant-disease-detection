"""Automated tests for Phase 6.5B domain adaptation, selection rules, and V1/V2 Streamlit integration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from src import artifact_loader, domain_adaptation, domain_adaptation_eval
from src.config import CLASS_MAPPING_PATH, IMAGENET_MEAN, IMAGENET_STD, MANIFESTS_DIR, MODELS_DIR, OUTPUTS_DIR, PROJECT_ROOT, load_class_mapping
from src.data_processing import sha256_file
from src.gradcam import GradCAMExplainer
from src.models import CustomTomatoCNN, MobileNetV3SmallClassifier, load_model_from_checkpoint
from src.transforms import get_eval_transforms


def test_frozen_v1_and_manifests_preserved_after_v2() -> None:
    meta = domain_adaptation.verify_phase65b_frozen_artifacts()
    assert meta["v1_checkpoint_sha256"] == domain_adaptation.EXPECTED_V1_SHA256
    assert meta["custom_cnn_checkpoint_sha256"] == domain_adaptation.EXPECTED_CUSTOM_CNN_SHA256


def test_mixed_domain_sampler_excludes_test_and_rotates_pv_across_epochs() -> None:
    pv_tr = pd.read_csv(MANIFESTS_DIR / "train.csv", keep_default_na=False)
    pd_tr = pd.read_csv(MANIFESTS_DIR / "external_plantdoc_train.csv", keep_default_na=False)

    bad_pv = pv_tr.head(5).copy()
    bad_pv["split"] = "test"
    with pytest.raises(ValueError, match="test"):
        domain_adaptation.build_mixed_domain_epoch_samples(1, bad_pv, pd_tr)

    bad_pd = pd_tr.head(5).copy()
    bad_pd["assigned_split"] = "test"
    with pytest.raises(ValueError, match="test"):
        domain_adaptation.build_mixed_domain_epoch_samples(1, pv_tr, bad_pd)

    s1, tel1 = domain_adaptation.build_mixed_domain_epoch_samples(1, pv_tr, pd_tr, seed=42)
    s2, tel2 = domain_adaptation.build_mixed_domain_epoch_samples(2, pv_tr, pd_tr, seed=42)
    s1_repeat, _ = domain_adaptation.build_mixed_domain_epoch_samples(1, pv_tr, pd_tr, seed=42)

    assert tel1["pv_effective_draws"] == 3200
    assert tel1["pd_effective_draws"] == 3200
    assert tel1["total_draws"] == 6400
    assert [x["sample_id"] for x in s1] == [x["sample_id"] for x in s1_repeat]

    pv_ids_ep1 = {x["sample_id"] for x in s1 if x["domain"] == "plantvillage"}
    pv_ids_ep2 = {x["sample_id"] for x in s2 if x["domain"] == "plantvillage"}
    # Because PV has 12,699 images and class 7 has 3,751 > 320, epoch 2 rotates to different PV images
    assert pv_ids_ep1 != pv_ids_ep2


def test_moderated_mixed_class_weights_are_finite_and_balanced() -> None:
    pv_tr = pd.read_csv(MANIFESTS_DIR / "train.csv", keep_default_na=False)
    pd_tr = pd.read_csv(MANIFESTS_DIR / "external_plantdoc_train.csv", keep_default_na=False)
    samples, _ = domain_adaptation.build_mixed_domain_epoch_samples(1, pv_tr, pd_tr, seed=42)
    weights_tensor, payload = domain_adaptation.compute_moderated_mixed_weights(
        samples, save_path=None
    )

    assert weights_tensor.shape == (10,)
    assert torch.isfinite(weights_tensor).all()
    assert (weights_tensor > 0.0).all()
    assert abs(float(weights_tensor.mean().item()) - 1.0) < 1e-4
    # Spider Mites class 5 should have exactly 320 PV + 2 PD capped draws = 322 draws
    rec_c5 = next(r for r in payload["weights"] if r["class_index"] == 5)
    assert rec_c5["pv_draws"] == 320 and rec_c5["pd_draws"] == 2


def test_zoom_out_and_eval_determinism() -> None:
    img = Image.new("RGB", (256, 256), color=(60, 140, 60))
    rng = np.random.default_rng(42)
    zoomed = domain_adaptation._zoom_out_place(img, rng, scale_range=(0.55, 0.85))
    assert zoomed.size == (256, 256)

    tf = get_eval_transforms(224, IMAGENET_MEAN, IMAGENET_STD)
    t1 = tf(img)
    t2 = tf(img)
    assert torch.equal(t1, t2)


def test_deployment_acceptance_rules_enforce_pv_floor(tmp_path: Path) -> None:
    v1_baseline = {
        "plantvillage_val": {"supported_macro_f1": 0.969898},
        "plantdoc_val": {"supported_macro_f1": 0.160553},
        "combined_selection_score_S_v1": 0.565226,
    }

    # Missing candidate -> retain V1
    dec_none = domain_adaptation.evaluate_deployment_acceptance(
        v1_baseline, None, tmp_path / "missing.pt"
    )
    assert dec_none["selected_deployment_version"] == "v1"
    assert dec_none["v2_accepted"] is False

    # Below PV floor (0.93 < 0.94) even with higher PD score -> retain V1
    v2_ckpt = MODELS_DIR / "mobilenet_v3_small_v2_best.pt"
    if v2_ckpt.is_file():
        below_floor = {"epoch": 1, "pv_val_macro_f1": 0.9300, "pd_val_macro_f1": 0.5000, "combined_score_S": 0.7150}
        dec_fail = domain_adaptation.evaluate_deployment_acceptance(v1_baseline, below_floor, v2_ckpt)
        assert dec_fail["selected_deployment_version"] == "v1"
        assert dec_fail["v2_accepted"] is False
        assert dec_fail["rules_checked"]["pv_val_floor_ge_094"] is False


def test_v2_checkpoint_reload_gradcam_and_hooks() -> None:
    v2_ckpt = MODELS_DIR / "mobilenet_v3_small_v2_best.pt"
    if not v2_ckpt.is_file():
        pytest.skip("V2 checkpoint not present locally.")

    model, meta = load_model_from_checkpoint(v2_ckpt, map_location="cpu")
    assert meta["architecture"] == "mobilenet_v3_small"
    assert meta.get("model_version") == "v2"
    assert meta.get("parent_v1_checkpoint_sha256") == domain_adaptation.EXPECTED_V1_SHA256

    x = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        logits_before = model(x)
    explainer = GradCAMExplainer(model, num_classes=10)
    gcam = explainer.explain(x)
    with torch.inference_mode():
        logits_after = model(x)

    assert explainer.target_layer_name == "backbone.features.12"
    assert torch.allclose(logits_before, logits_after, atol=1e-6)
    assert gcam.heatmap_finite is True
    assert len(explainer.target_layer._forward_hooks) == 0


def test_domain_adaptation_artifacts_and_streamlit_tab_g() -> None:
    dep = artifact_loader.get_deployment_selection_data()
    v2_sum = artifact_loader.get_v2_evaluation_summary_data()
    comp = artifact_loader.get_v1_vs_v2_comparison_df()
    assert dep is not None and v2_sum is not None and comp is not None
    assert dep["selected_deployment_version"] == "v2"
    assert len(comp) == 4

    at_eval = AppTest.from_file(
        str(PROJECT_ROOT / "app_pages" / "model_evaluation.py"), default_timeout=25
    )
    at_eval.run()
    assert not at_eval.exception
    tab_labels = {t.label for t in at_eval.tabs}
    assert "G. Khả năng tổng quát hóa thực tế" in tab_labels

    at_over = AppTest.from_file(
        str(PROJECT_ROOT / "app_pages" / "overview.py"), default_timeout=20
    )
    at_over.run()
    assert not at_over.exception
    assert any("V2" in m.value for m in at_over.markdown)


def test_predict_page_model_switch_clears_stale_state_and_no_silent_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Missing explicit checkpoint must never silently fall back
    monkeypatch.setenv(artifact_loader.MODEL_CHECKPOINT_ENV_VAR, str(tmp_path / "missing_v2.pt"))
    at_miss = AppTest.from_file(
        str(PROJECT_ROOT / "app_pages" / "predict_disease.py"), default_timeout=20
    )
    at_miss.run()
    assert not at_miss.exception
    assert any("Không thể chạy nhận diện" in e.value for e in at_miss.error)
    monkeypatch.delenv(artifact_loader.MODEL_CHECKPOINT_ENV_VAR, raising=False)

    # Switching from default V2 to V1 must invalidate existing pred_result
    v1_ckpt = MODELS_DIR / "mobilenet_v3_small_best.pt"
    v2_ckpt = MODELS_DIR / "mobilenet_v3_small_v2_best.pt"
    if not (v1_ckpt.is_file() and v2_ckpt.is_file()):
        pytest.skip("Both V1 and V2 checkpoints required for switch invalidation test.")

    at = AppTest.from_file(
        str(PROJECT_ROOT / "app_pages" / "predict_disease.py"), default_timeout=25
    )
    at.run()
    assert not at.exception
    assert len(at.selectbox) >= 1

    # Seed a synthetic stale result tied to V2, then switch selectbox to V1
    at.session_state["pred_result"] = {"predicted_label_vi": "Stale V2 Prediction"}
    v1_label = next(opt for opt in at.selectbox[0].options if "V1" in opt)
    at.selectbox[0].set_value(v1_label).run()
    assert not at.exception
    assert at.session_state["pred_result"] is None
    assert "V1:" in at.session_state["pred_model_identity"]


def test_reproduction_checkpoint_provenance_validation_and_rejection(tmp_path: Path) -> None:
    """Validate reproduction provenance rules with lightweight temporary checkpoints (no training)."""
    class_mapping = sorted(load_class_mapping(CLASS_MAPPING_PATH), key=lambda r: int(r["class_index"]))
    pv_split = json.loads((MANIFESTS_DIR / "split_summary.json").read_text(encoding="utf-8"))
    ext_split = json.loads((MANIFESTS_DIR / "external_plantdoc_split_summary.json").read_text(encoding="utf-8"))

    mn_model = MobileNetV3SmallClassifier(num_classes=10, pretrained=False, stage="finetune")
    v1_repro_path = tmp_path / "repro_v1.pt"
    v1_payload = {
        "architecture": "mobilenet_v3_small",
        "model_state_dict": mn_model.state_dict(),
        "input_size": 224,
        "normalization": {"source": "IMAGENET1K_V1", "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "class_mapping": class_mapping,
        "manifest_checksums": {
            "train.csv": pv_split["checksums_sha256"]["train.csv"],
            "val.csv": pv_split["checksums_sha256"]["val.csv"],
            "test.csv": pv_split["checksums_sha256"]["test.csv"],
            "class_mapping.json": pv_split["checksums_sha256"]["class_mapping.json"],
        },
    }
    torch.save(v1_payload, v1_repro_path)
    v1_repro_sha = sha256_file(v1_repro_path)
    assert v1_repro_sha != domain_adaptation.EXPECTED_V1_SHA256

    sel_json = tmp_path / "local_v1_selection.json"
    sel_json.write_text(json.dumps({"checkpoint_sha256": v1_repro_sha}), encoding="utf-8")

    # 1. Valid reproduction V1 passes provenance check without matching hardcoded original hash
    info = domain_adaptation.verify_domain_adaptation_artifacts(
        reproduction_mode=True,
        parent_v1_checkpoint=v1_repro_path,
        v1_selection_json=sel_json,
    )
    assert info["experiment_mode"] == "reproduction"
    assert info["v1_checkpoint_sha256"] == v1_repro_sha

    # 2. SHA-256 mismatch against provenance file or expected hash fails loudly
    with pytest.raises(AssertionError, match="SHA-256"):
        domain_adaptation.validate_reproduction_v1_checkpoint(v1_repro_path, expected_sha256="0" * 64)

    # 3. Malformed, wrong architecture, wrong class_mapping, or bad manifest hash fails
    bad_file = tmp_path / "corrupt.pt"
    bad_file.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError):
        domain_adaptation.validate_reproduction_v1_checkpoint(bad_file)

    cnn_model = CustomTomatoCNN(num_classes=10)
    wrong_arch = tmp_path / "wrong_arch.pt"
    torch.save({**v1_payload, "architecture": "custom_cnn", "model_state_dict": cnn_model.state_dict(), "input_size": 160}, wrong_arch)
    with pytest.raises(ValueError, match="mobilenet_v3_small"):
        domain_adaptation.validate_reproduction_v1_checkpoint(wrong_arch)

    wrong_man = tmp_path / "wrong_man.pt"
    torch.save({**v1_payload, "manifest_checksums": {"train.csv": "deadbeef"}}, wrong_man)
    with pytest.raises(ValueError, match="checksum"):
        domain_adaptation.validate_reproduction_v1_checkpoint(wrong_man)

    # 4. V2 reproduced checkpoint provenance checks parent V1 SHA-256 & manifests
    v2_repro_path = tmp_path / "repro_v2.pt"
    v2_payload = {
        **v1_payload,
        "model_version": "v2_reproduced",
        "experiment_mode": "reproduction",
        "parent_v1_checkpoint_sha256": v1_repro_sha,
        "manifest_checksums": {
            "pv_train": pv_split["checksums_sha256"]["train.csv"],
            "pv_val": pv_split["checksums_sha256"]["val.csv"],
            "pd_train": ext_split["checksums_sha256"]["external_plantdoc_train.csv"],
            "pd_val": ext_split["checksums_sha256"]["external_plantdoc_val.csv"],
        },
    }
    torch.save(v2_payload, v2_repro_path)
    v2_info = domain_adaptation_eval.validate_reproduced_v2_checkpoint(
        v2_repro_path, expected_parent_sha256=v1_repro_sha
    )
    assert v2_info["parent_v1_checkpoint_sha256"] == v1_repro_sha
    with pytest.raises(AssertionError, match="parent_v1_checkpoint_sha256"):
        domain_adaptation_eval.validate_reproduced_v2_checkpoint(
            v2_repro_path, expected_parent_sha256="1" * 64
        )

    # 5. Reproduction output path isolation forbids overwriting published original directory
    with pytest.raises(ValueError, match="must not collide"):
        domain_adaptation._resolve_reproduction_dirs(output_dir=domain_adaptation.DA_ROOT_DIR)
    da_root, da_tr, da_ev, plots_dir, ckpt_dir = domain_adaptation._resolve_reproduction_dirs(reproduction_run_id="ci_check")
    assert "reproductions" in da_root.parts and "reproductions" in ckpt_dir.parts
    assert da_tr != domain_adaptation.DA_TRAINING_DIR and da_ev != domain_adaptation.DA_EVALUATION_DIR
