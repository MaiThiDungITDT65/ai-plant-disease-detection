# Experimental Protocol (Locked Pre-Training Decisions)

**Status:** Frozen after Phase 2 completion (prior to any Phase 3 model training or test evaluation).

---

## 1. Frozen Dataset Manifests & Checksums

Training, validation, and final test evaluation must read strictly from the frozen manifests under `data/manifests/` without regenerating splits:

- `data/manifests/class_mapping.json` (`SHA-256`: `ef54117848f22c514b13da50028a10fa247b6e1231386d9cd784af1a349ba8fe`)
- `data/manifests/dataset_manifest.csv` (`SHA-256`: `d2f143f189f4f57b68d4166106233a1ef39eb63295d335221d09eb2c49532eb4`)
- `data/manifests/train.csv` (`12,699` samples, `SHA-256`: `fbc50c0b68f994abfa5e06c75de304a8f05643b23375f8be55f421e89892115e`)
- `data/manifests/val.csv` (`2,724` samples, `SHA-256`: `aef760994215a8e386386f20a92ea5dd75f940df663502043f40de426b62b99c`)
- `data/manifests/test.csv` (`2,723` samples, `SHA-256`: `aba8da249e756a2a5f1a71854752ddc94d299bb824309aff244bc82eacbecebe`)

---

## 2. Class Imbalance & Majority-Class Baseline

- **Formula:** `weight_c = N_train / (K * N_train_c)` with `N_train = 12,699` and `K = 10` (`outputs/class_weights.json`), computed **strictly from `train.csv`**.
- **Loss Strategy:** Weighted `nn.CrossEntropyLoss(weight=class_weights)` without simultaneous aggressive oversampling.
- **Train-Derived Weights:**
  - `0` (`Bacterial Spot`, `n=1,488`): `0.853427`
  - `1` (`Early Blight`, `n=701`): `1.811555`
  - `2` (`Late Blight`, `n=1,331`): `0.954095`
  - `3` (`Leaf Mold`, `n=664`): `1.912500`
  - `4` (`Septoria Leaf Spot`, `n=1,241`): `1.023288`
  - `5` (`Spider Mites`, `n=1,172`): `1.083532`
  - `6` (`Target Spot`, `n=980`): `1.295816`
  - `7` (`Tomato Yellow Leaf Curl Virus`, `n=3,751`): `0.338550`
  - `8` (`Tomato Mosaic Virus`, `n=261`): `4.865517`
  - `9` (`Healthy`, `n=1,110`): `1.144054`
- **Majority-Class Baseline (Train Only):** Class `7` (`Tomato___Tomato_Yellow_Leaf_Curl_Virus`), training prior `3,751 / 12,699 = 29.54%`. Baseline evaluation on validation/test sets will happen in Phase 3/4 after model development rules are applied.

---

## 3. Preprocessing & Train-Only Online Augmentation

- **Image Loading:** Lazy loading via Pillow (`Image.open(...).convert("RGB")`) in `src/dataset.py`; raw files are never modified and no augmented copies are written to disk.
- **Custom CNN (`160x160`):** Normalized using statistics computed **exclusively on `train.csv`** (`832,241,664` pixels/channel):
  - `rgb_mean = (0.449731, 0.465768, 0.400526)`
  - `rgb_std  = (0.184137, 0.162980, 0.199935)`
- **MobileNetV3-Small (`224x224`):** Normalized using official ImageNet statistics matching `MobileNet_V3_Small_Weights.IMAGENET1K_V1`:
  - `mean = (0.485, 0.456, 0.406)`
  - `std  = (0.229, 0.224, 0.225)`
- **Train-Only Stochastic Augmentation (`src/transforms.py`):**
  1. `RandomResizedCrop(size, scale=(0.82, 1.0), ratio=(0.90, 1.10))`
  2. `RandomHorizontalFlip(p=0.5)`
  3. `RandomVerticalFlip(p=0.5)`
  4. `RandomRotation(degrees=15)`
  5. `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02)`
  *(Augmented views are synthetic regularization perturbations, not independent observations.)*
- **Validation & Test Transforms:** Strictly deterministic `Resize((size, size))` + `ToTensor()` + `Normalize(...)`.

---

## 4. Models, Selection & Evaluation Protocol (Phase 3–4)

- **Execution Hardware:** Local CPU (`AMD Ryzen 7 8845H`, `batch_size=32`, `seed=42`, `num_workers=2` under `if __name__ == "__main__":` or `0` fallback).
- **Authorized Model Scope:**
  1. Majority-class baseline
  2. Custom CNN from scratch (`160x160`, provisional up to `15` epochs, `AdamW`, LR scheduler, early stopping)
  3. MobileNetV3-Small transfer learning (`224x224`, provisional up to `5` frozen-feature epochs with `features.eval()` + up to `10` partial fine-tuning epochs, `AdamW`, early stopping)
  - *EfficientNet-B0 is excluded from scope per hardware/budget decision.*
- **Model Selection Criterion:** **Validation Macro F1-score** (`val` split only).
- **Test Set Isolation:** `data/manifests/test.csv` remains untouched during training, hyperparameter tuning, early stopping, and model selection. Frozen candidate models are evaluated on `test.csv` once in Phase 4 after selection is locked.
- **Explainable AI (Phase 4):** Grad-CAM on the selected CNN/MobileNetV3-Small convolutional target layer using actual gradients and activations, with explicit disclaimer that heatmaps highlight influential regions rather than pathology segmentation.
