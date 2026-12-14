# Training Protocol & Phase 3 Execution Summary

## 1. Frozen Dataset Verification & Test-Set Isolation

Before training began (`verify_frozen_protocol()` in `src/trainer.py`), SHA-256 checksums were verified against Phase 2 `data/manifests/split_summary.json`:

- `class_mapping.json`: `ef54117848f22c514b13da50028a10fa247b6e1231386d9cd784af1a349ba8fe`
- `train.csv` (`12,699` samples): `fbc50c0b68f994abfa5e06c75de304a8f05643b23375f8be55f421e89892115e`
- `val.csv` (`2,724` samples): `aef760994215a8e386386f20a92ea5dd75f940df663502043f40de426b62b99c`
- `test.csv` (`2,723` samples): `aba8da249e756a2a5f1a71854752ddc94d299bb824309aff244bc82eacbecebe`
- `outputs/class_weights.json`: Verified `train_manifest_sha256` matches `train.csv` and `10` positive finite weights (`0.338550` to `4.865517`) derived strictly from `train.csv`.

**Test-Set Protection:** `assert_not_test_manifest()` blocks `test.csv` or any manifest with `split == "test"` across training, validation, benchmarking, and checkpoint verification. Held-out test images were never decoded or evaluated during Phase 3.

---

## 2. Hardware Benchmark & Practical Training Setup

- **Hardware:** AMD Ryzen 7 8845H (8 physical cores, 16 logical threads), 32 GB RAM, CPU-only (`torch 2.15.0+cpu`, `torchvision 0.29.2+cpu`).
- **Real End-to-End Benchmark (`outputs/training/training_benchmark.json`):**
  - `mobilenet_v3_small (frozen, threads=8, nw=2)`: `271.2 img/s` (`~0.93 min/epoch`) vs `nw=0` (`110.0 img/s`, `2.12 min/epoch`)
  - `mobilenet_v3_small (finetune, threads=8, nw=2)`: `293.3 img/s` (`~0.83 min/epoch`) vs `threads=6, nw=2` (`245.4 img/s`, `0.99 min/epoch`)
  - `custom_cnn (scratch, threads=8, nw=2)`: `92.4 img/s` (`~2.50 min/epoch`) vs `nw=0` (`59.6 img/s`, `3.86 min/epoch`)
- **Selected Runtime Configuration:** `threads=8`, `num_workers=2` (`persistent_workers=True` inside `if __name__ == "__main__":`), `batch_size=32`, `seed=42`.

---

## 3. Loss Function, Optimization, Scheduling & Early Stopping

- **Objective (Train & Validation):** Weighted `nn.CrossEntropyLoss(weight=class_weights, reduction="mean")`. Epoch loss aggregates batch means weighted by exact `class_weights[targets].sum()` so full-epoch loss equals the exact dataset-wide weighted cross-entropy.
- **Optimizer & Weight Decay:** `AdamW` with `weight_decay=1e-4`.
- **Scheduler:** `ReduceLROnPlateau(mode="max", factor=0.5, patience=1, min_lr=1e-6)` monitoring validation macro F1.
- **Checkpoint & Early Stopping Policy:**
  - Primary metric: highest `val_macro_f1` (tie-break: lower `val_loss`, then earlier epoch).
  - Best checkpoint saved atomically whenever primary/tie criterion improves (even if `< min_delta`).
  - Early stopping patience resets when `val_macro_f1 >= best_patience_f1 + 0.001`.

---

## 4. Actual Completed Training Results & Reproducibility Commands

### MobileNetV3-Small (`224x224`)
- **Stage 1 (`frozen`, 5/5 epochs completed, `365.51 s` total):**
  - Initial command: `python train.py --model mobilenet_v3_small --stage frozen --epochs 5 --batch-size 32 --num-workers 2 --threads 8 --classifier-lr 0.001 --weight-decay 0.0001 --patience 3 --seed 42`
  - Resume command (used after epoch 2 server restart): `python train.py --model mobilenet_v3_small --stage frozen --epochs 5 --batch-size 32 --num-workers 2 --threads 8 --classifier-lr 0.001 --weight-decay 0.0001 --patience 3 --seed 42 --resume`
  - Best Stage 1 Epoch: **Epoch 4** — `val_macro_f1 = 0.925207`, `val_accuracy = 0.938326`, `val_loss = 0.239511` (`models/mobilenet_v3_small_stage1_best.pt`, `5.9562 MB`).
- **Stage 2 (`finetune`, initialized from Stage 1 best, 10/10 epochs completed, early stopping triggered at epoch 10, `575.91 s` total):**
  - Command: `python train.py --model mobilenet_v3_small --stage finetune --epochs 10 --batch-size 32 --num-workers 2 --threads 8 --backbone-lr 0.0001 --classifier-lr 0.0003 --weight-decay 0.0001 --patience 3 --seed 42`
  - Best Stage 2 Epoch: **Epoch 7** (global epoch 12) — `val_macro_f1 = 0.969898`, `val_accuracy = 0.974670`, `val_macro_precision = 0.967616`, `val_macro_recall = 0.972552`, `val_weighted_f1 = 0.974827`, `val_loss = 0.102104` (`models/mobilenet_v3_small_stage2_best.pt` -> frozen as `models/mobilenet_v3_small_best.pt`, `5.9544 MB`, SHA-256 `038a59c326667e0387ae8fbbf857550d8611c1a4129abca41909990d8b097af5`).

### Custom CNN (`160x160`)
- **Scratch (`15/15` epochs completed, `2,281.99 s` / `38m22s` total):**
  - Command: `python train.py --model custom_cnn --stage scratch --epochs 15 --batch-size 32 --num-workers 2 --threads 8 --learning-rate 0.001 --weight-decay 0.0001 --patience 4 --seed 42`
  - Best Epoch: **Epoch 15** — `val_macro_f1 = 0.959528`, `val_accuracy = 0.967327`, `val_macro_precision = 0.958965`, `val_macro_recall = 0.962352`, `val_weighted_f1 = 0.967392`, `val_loss = 0.148408` (`models/custom_cnn_best.pt`, `1.5077 MB`, SHA-256 `1b55ec1e745bc9e764fb27bf36947a6c8ae8b51f175063d55063f7847b350127`).

### Finalization & Offline Reload Verification
- Command: `python train.py --model finalize`
- Selected Model (`outputs/training/model_selection.json`): **`mobilenet_v3_small`** (`stage=finetune`, `epoch=7`, `val_macro_f1=0.969898`, `val_accuracy=0.974670`).
- Offline reload (`pretrained=False`) verified `0.0` max absolute logit difference, finite predictions, `(8, 10)` output shape, and `.eval()` mode for both `models/mobilenet_v3_small_best.pt` and `models/custom_cnn_best.pt`.

---

## 5. Limitations

1. **Controlled Studio Domain:** PlantVillage detached-leaf studio backgrounds do not represent field lighting, clutter, or multi-leaf scenes.
2. **Incomplete Physical-Leaf Metadata & Residual Near-Duplicates:** `20.73%` of original images lack physical-leaf IDs and `149` ambiguous `pHash <= 6` pairs remain unmerged across splits; validation metrics reflect the audited split rather than guaranteed 100% physical-leaf independence.
3. **Class Imbalance (`14.36x`):** `Tomato_mosaic_virus` has only `261` training images (`weight = 4.865517`), requiring careful per-class error inspection in Phase 4.
4. **CPU Training Budget:** Custom CNN reached its best epoch at epoch 15 (end of the 15-epoch CPU budget) and had not plateaued yet; additional epochs might further improve scratch CNN performance.
