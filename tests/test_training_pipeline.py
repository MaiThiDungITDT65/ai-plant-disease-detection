"""Offline unit tests for Phase 3 models, metrics, training helpers, and test-set guards."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.config import EXPECTED_CLASS_NAMES, EXPECTED_NUM_CLASSES, build_class_mapping_records
from src.metrics import compute_classification_metrics, evaluate_majority_baseline
from src.models import (
    CustomTomatoCNN,
    MobileNetV3SmallClassifier,
    build_model,
    count_parameters,
    load_model_from_checkpoint,
)
from src.trainer import (
    EarlyStoppingTracker,
    assert_not_test_manifest,
    run_eval_epoch,
    run_train_epoch,
    set_seed,
)


def test_custom_cnn_shape_and_gradcam_layer() -> None:
    model = CustomTomatoCNN(num_classes=EXPECTED_NUM_CLASSES)
    x = torch.randn(2, 3, 160, 160)
    out = model(x)
    assert out.shape == (2, EXPECTED_NUM_CLASSES)
    assert torch.isfinite(out).all()
    assert model.gradcam_target_layer_name == "block4"
    assert model.get_gradcam_target_layer() is model.block4


def test_mobilenet_shape_and_model_factory() -> None:
    cnn = build_model("custom_cnn", num_classes=10, pretrained=False)
    mnv3 = build_model("mobilenet_v3_small", num_classes=10, pretrained=False, stage="frozen")
    assert isinstance(cnn, CustomTomatoCNN)
    assert isinstance(mnv3, MobileNetV3SmallClassifier)

    x = torch.randn(2, 3, 224, 224)
    out = mnv3(x)
    assert out.shape == (2, 10)
    assert torch.isfinite(out).all()
    assert mnv3.gradcam_target_layer_name == "backbone.features.12"
    with pytest.raises(ValueError):
        build_model("unknown_arch")


def test_mobilenet_stage1_frozen_gradients_and_bn_eval() -> None:
    model = MobileNetV3SmallClassifier(num_classes=10, pretrained=False, stage="frozen")
    # Simulate trainer calling model.train(True) each epoch
    model.train(True)

    bn_states = [m.training for m in model.backbone.features.modules() if isinstance(m, nn.BatchNorm2d)]
    assert len(bn_states) > 0
    assert not any(bn_states)

    x = torch.randn(3, 3, 224, 224)
    y = torch.tensor([0, 4, 9], dtype=torch.long)
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()

    assert all(p.grad is None for p in model.backbone.features.parameters())
    assert any(p.grad is not None for p in model.backbone.classifier.parameters())
    groups = model.get_parameter_groups(backbone_lr=1e-4, classifier_lr=1e-3)
    assert len(groups) == 1
    assert groups[0]["name"] == "classifier"


def test_mobilenet_stage2_unfrozen_blocks_and_bn_modes() -> None:
    model = MobileNetV3SmallClassifier(num_classes=10, pretrained=False, stage="finetune")
    model.train(True)

    earlier_bn = [m.training for m in model.backbone.features[:-3].modules() if isinstance(m, nn.BatchNorm2d)]
    unfrozen_bn = [m.training for m in model.backbone.features[-3:].modules() if isinstance(m, nn.BatchNorm2d)]
    assert not any(earlier_bn)
    assert all(unfrozen_bn)

    x = torch.randn(3, 3, 224, 224)
    y = torch.tensor([1, 2, 7], dtype=torch.long)
    nn.CrossEntropyLoss()(model(x), y).backward()

    assert all(p.grad is None for p in model.backbone.features[:-3].parameters())
    assert any(p.grad is not None for p in model.backbone.features[-3:].parameters())
    assert any(p.grad is not None for p in model.backbone.classifier.parameters())

    groups = model.get_parameter_groups(backbone_lr=1e-4, classifier_lr=3e-4)
    assert [g["name"] for g in groups] == ["backbone_unfrozen", "classifier"]
    assert groups[0]["lr"] == pytest.approx(1e-4)
    assert groups[1]["lr"] == pytest.approx(3e-4)
    counts = count_parameters(model)
    assert counts["trainable_params"] < counts["total_params"]


def test_weighted_loss_exact_aggregation_and_metrics() -> None:
    set_seed(42)
    weights = torch.linspace(0.5, 5.0, steps=10, dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights, reduction="mean")
    criterion_none = nn.CrossEntropyLoss(weight=weights, reduction="none")

    logits = torch.randn(7, 10)
    targets = torch.tensor([0, 1, 7, 7, 8, 9, 2], dtype=torch.long)

    # Batches of sizes 4 and 3
    l1 = criterion(logits[:4], targets[:4])
    l2 = criterion(logits[4:], targets[4:])
    w1 = float(weights[targets[:4]].sum().item())
    w2 = float(weights[targets[4:]].sum().item())
    agg_loss = (float(l1.item()) * w1 + float(l2.item()) * w2) / (w1 + w2)

    exact_full_loss = float((criterion_none(logits, targets).sum() / weights[targets].sum()).item())
    assert agg_loss == pytest.approx(exact_full_loss, rel=1e-5, abs=1e-6)

    # Zero-division safe macro metrics over all 10 classes even with partial labels
    metrics = compute_classification_metrics([0, 1, 1], [0, 1, 0], num_classes=10)
    assert metrics["accuracy"] == pytest.approx(2 / 3, abs=1e-5)
    assert 0.0 <= metrics["macro_f1"] <= 1.0


def test_early_stopping_min_delta_and_tie_breaking() -> None:
    tracker = EarlyStoppingTracker(patience=2, min_delta=0.01)

    # Epoch 1: sets baseline best
    is_best, stop = tracker.step(1, val_macro_f1=0.80, val_loss=0.50)
    assert is_best and not stop and tracker.best_epoch == 1

    # Epoch 2: tiny gain < min_delta -> still updates best checkpoint, but counts toward patience
    is_best, stop = tracker.step(2, val_macro_f1=0.805, val_loss=0.49)
    assert is_best and not stop and tracker.best_epoch == 2
    assert tracker.epochs_no_meaningful_improve == 1

    # Epoch 3: exact macro F1 tie with lower loss -> updates best, triggers patience=2
    is_best, stop = tracker.step(3, val_macro_f1=0.805, val_loss=0.45)
    assert is_best and stop and tracker.best_epoch == 3

    # Exact double tie -> does NOT replace earlier epoch
    assert tracker.is_better(0.805, 0.45) is False

    # Dict roundtrip for resume metadata
    restored = EarlyStoppingTracker.from_dict(tracker.to_dict())
    assert restored.best_epoch == 3
    assert restored.best_macro_f1 == pytest.approx(0.805)


def test_checkpoint_serialization_offline_reload_and_deterministic_eval(tmp_path: Path) -> None:
    set_seed(42)
    cnn = CustomTomatoCNN(num_classes=10)
    class_mapping = build_class_mapping_records()
    ckpt_path = tmp_path / "custom_cnn_best.pt"

    torch.save(
        {
            "architecture": "custom_cnn",
            "model_state_dict": cnn.state_dict(),
            "class_mapping": class_mapping,
            "input_size": 160,
            "best_epoch": 3,
            "best_val_macro_f1": 0.91,
        },
        ckpt_path,
    )

    reloaded_1, meta_1 = load_model_from_checkpoint(ckpt_path, map_location="cpu")
    reloaded_2, _ = load_model_from_checkpoint(ckpt_path, map_location="cpu")
    assert meta_1["best_epoch"] == 3
    assert not reloaded_1.training

    x = torch.randn(2, 3, 160, 160)
    with torch.inference_mode():
        y1 = reloaded_1(x)
        y2 = reloaded_2(x)
    assert torch.equal(y1, y2)


def test_epoch_loops_and_history_persistence(tmp_path: Path) -> None:
    set_seed(42)
    model = CustomTomatoCNN(num_classes=10)
    x = torch.randn(8, 3, 160, 160)
    y = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=4)
    weights = torch.ones(10, dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights, reduction="mean")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    tr_metrics = run_train_epoch(model, loader, criterion, optimizer, weights, torch.device("cpu"))
    va_metrics = run_eval_epoch(model, loader, criterion, weights, torch.device("cpu"))
    assert tr_metrics["loss"] > 0.0
    assert va_metrics["loss"] > 0.0

    hist_path = tmp_path / "history.csv"
    pd.DataFrame([{"epoch": 1, "val_macro_f1": va_metrics["macro_f1"]}]).to_csv(hist_path, index=False)
    loaded_df = pd.read_csv(hist_path)
    assert len(loaded_df) == 1


def test_test_manifest_protection_and_majority_baseline(tmp_path: Path) -> None:
    test_csv = tmp_path / "test.csv"
    test_csv.write_text("sample_id,class_index,split\nS1,0,test\n", encoding="utf-8")
    with pytest.raises(ValueError):
        assert_not_test_manifest(test_csv)

    custom_test = tmp_path / "custom_eval.csv"
    custom_test.write_text("sample_id,class_index,split\nS1,0,test\n", encoding="utf-8")
    with pytest.raises(ValueError):
        assert_not_test_manifest(custom_test)

    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    mapping_json = tmp_path / "class_mapping.json"
    pd.DataFrame({"class_index": [7, 7, 7, 0]}).to_csv(train_csv, index=False)
    pd.DataFrame({"class_index": [7, 0]}).to_csv(val_csv, index=False)
    mapping_json.write_text(
        json.dumps({"num_classes": 10, "classes": build_class_mapping_records()}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        evaluate_majority_baseline(train_csv, test_csv, mapping_json)

    res = evaluate_majority_baseline(train_csv, val_csv, mapping_json)
    assert res["majority_class"]["class_index"] == 7
    assert res["validation_metrics"]["accuracy"] == pytest.approx(0.5)
