# Model Architectures — Phase 3

This document records the exact verified architectures, parameter counts, preprocessing requirements, and Grad-CAM target layers implemented in `src/models.py`.

---

## 1. Majority-Class Baseline (`src/metrics.py`)

- **Rule:** Predicts the single most frequent class observed in `data/manifests/train.csv` (`class_index = 7`, `Tomato___Tomato_Yellow_Leaf_Curl_Virus`, `3,751 / 12,699 = 29.54%`).
- **Trainable Parameters:** `0`.
- **Validation Performance (`n = 2,724`):** Accuracy `29.48%`, Macro Precision `2.95%`, Macro Recall `10.00%`, Macro F1 `4.55%`, Weighted F1 `13.42%`.

---

## 2. Model A — `CustomTomatoCNN` (`src/models.py`)

A compact 4-block convolutional neural network trained from scratch (`pretrained=False`, zero ImageNet initialization):

- **Input Shape:** `(batch_size, 3, 160, 160)` (`RGB`, normalized with training-split-only RGB statistics: `mean=[0.449731, 0.465768, 0.400526]`, `std=[0.184137, 0.162980, 0.199935]`)
- **Output Shape:** `(batch_size, 10)` raw logits (no Softmax; `nn.CrossEntropyLoss` consumes logits directly)
- **Total Parameters:** `391,466` (`100%` trainable: `391,466`)
- **Grad-CAM Target Layer:** `block4` (spatial feature map size `20x20x256`)

### Exact Layer Structure

| Layer / Block | Operations | Output Shape |
|---|---|---|
| `block1` | `Conv2d(3 -> 32, k=3, pad=1, bias=False)` -> `BatchNorm2d(32)` -> `ReLU` -> `MaxPool2d(2)` | `(B, 32, 80, 80)` |
| `block2` | `Conv2d(32 -> 64, k=3, pad=1, bias=False)` -> `BatchNorm2d(64)` -> `ReLU` -> `MaxPool2d(2)` | `(B, 64, 40, 40)` |
| `block3` | `Conv2d(64 -> 128, k=3, pad=1, bias=False)` -> `BatchNorm2d(128)` -> `ReLU` -> `MaxPool2d(2)` | `(B, 128, 20, 20)` |
| `block4` | `Conv2d(128 -> 256, k=3, pad=1, bias=False)` -> `BatchNorm2d(256)` -> `ReLU` | `(B, 256, 20, 20)` |
| `pool` | `AdaptiveAvgPool2d((1, 1))` | `(B, 256, 1, 1)` |
| `classifier` | `Flatten()` -> `Dropout(p=0.3)` -> `Linear(256 -> 10)` | `(B, 10)` |

---

## 3. Model B — `MobileNetV3SmallClassifier` (`src/models.py`)

Transfer-learning classifier built on `torchvision.models.mobilenet_v3_small` initialized with `MobileNet_V3_Small_Weights.IMAGENET1K_V1`:

- **Input Shape:** `(batch_size, 3, 224, 224)` (`RGB`, normalized with official ImageNet statistics: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)
- **Classifier Replacement:** `backbone.classifier[3]` replaced with `nn.Linear(1024 -> 10)` (10 raw logits)
- **Total Parameters:** `1,528,106`
- **Grad-CAM Target Layer:** `backbone.features.12` (`self.backbone.features[12]`, final convolutional block before `avgpool`, spatial size `7x7x576`)

### Stage-Wise Parameter Freezing & BatchNorm Safety

`MobileNetV3SmallClassifier.train(mode=True)` overrides `nn.Module.train()` so that frozen feature submodules are explicitly held in `.eval()` mode during training, preventing running-mean/running-variance drift in frozen `BatchNorm2d` layers:

| Stage | Trainable Modules | Trainable Params | Frozen Params | Optimizer LRs |
|---|---|---:|---:|---|
| **Stage 1 (`frozen`)** | `backbone.classifier` only | `601,098` | `927,008` | `classifier_lr = 1e-3` |
| **Stage 2 (`finetune`)** | `backbone.features[10..12]` + `backbone.classifier` | `1,245,738` | `282,368` | `backbone_lr = 1e-4`, `classifier_lr = 3e-4` |
| **Inference (`eval`)** | None (`requires_grad=False`, `.eval()`) | `0` | `1,528,106` | — |

---

## 4. Pipeline Comparison Caveat

`CustomTomatoCNN` (`160x160`, train-only RGB stats) and `MobileNetV3SmallClassifier` (`224x224`, ImageNet stats + pretrained weights) differ in input resolution, normalization, parameter capacity, and pretraining. Comparisons reflect practical end-to-end pipeline performance on CPU rather than an isolated single-variable architecture ablation.
