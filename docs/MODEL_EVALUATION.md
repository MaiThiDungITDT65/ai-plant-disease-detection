# Held-Out Test Evaluation Report — Phase 4

## 1. Frozen Protocol & Selection Preservation

- **Evaluation Split:** `data/manifests/test.csv` (`2,723` images, `1,204` unified groups, SHA-256 `aba8da249e756a2a5f1a71854752ddc94d299bb824309aff244bc82eacbecebe`).
- **Frozen Model Selection (`outputs/training/model_selection.json`):** **`mobilenet_v3_small`** (`models/mobilenet_v3_small_best.pt`, SHA-256 `038a59c326667e0387ae8fbbf857550d8611c1a4129abca41909990d8b097af5`), selected **exclusively** in Phase 3 via validation macro F1 (`0.969898`). Selection was preserved unchanged after test evaluation.
- **Strict Rules Applied:** No retraining, no threshold tuning, no calibration fitting on test data, no test-time augmentation, deterministic evaluation transforms (`eval()` + `torch.inference_mode()`).

---

## 2. Held-Out Test Comparison (`n = 2,723`)

| Model | Input Size | Val Acc | Val Macro F1 | Test Acc | Test Macro Prec | Test Macro Rec | Test Macro F1 | Test Weighted F1 | Test Top-3 Acc | Gap (Test − Val) Acc / F1 | Params | Ckpt (MB) | Train Time (s) | CPU E2E BS=1 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Majority Baseline | N/A | 0.294787 | 0.045534 | 0.294895 | 0.029490 | 0.100000 | 0.045547 | 0.134317 | — | +0.000108 / +0.000013 | 0 | 0.0 | 0.0 | — |
| Custom CNN (scratch) | 160x160 | 0.967327 | 0.959528 | 0.967315 | 0.957775 | 0.963158 | 0.959790 | 0.967390 | 0.998531 | -0.000012 / +0.000262 | 391,466 | 1.5077 | 2,281.77 | 6.486 |
| **MobileNetV3-Small (Selected)** | **224x224** | **0.974670** | **0.969898** | **0.981271** | **0.974474** | **0.979478** | **0.976825** | **0.981391** | **0.999266** | **+0.006601 / +0.006927** | **1,528,106** | **5.9544** | **940.99** | **10.170** |

- **Custom CNN (`n=2,723`):** `2,634` correct, `89` incorrect, unweighted NLL `0.110072`, weighted cross-entropy `0.125675`.
- **MobileNetV3-Small (`n=2,723`):** `2,672` correct, `51` incorrect, unweighted NLL `0.057168`, weighted cross-entropy `0.063121`.
- **Generalization Gap Note:** Both neural models show near-zero or slightly positive `(Test − Val)` differences (`-0.000012` / `+0.000262` for Custom CNN; `+0.006601` / `+0.006927` for MobileNetV3-Small), consistent with well-regularized generalization within the PlantVillage laboratory split. Remember that the two pipelines differ in resolution (`160x160` vs `224x224`) and ImageNet pretraining.

---

## 3. Selected Model Per-Class Test Report (`MobileNetV3-Small`)

| Idx | Class (`canonical_label_en`) | Display Name (VI) | Precision | Recall | F1-Score | Support | Predicted |
|---:|---|---|---:|---:|---:|---:|---:|
| 0 | Bacterial Spot | Đốm vi khuẩn | 0.990446 | 0.971875 | 0.981073 | 320 | 314 |
| 1 | Early Blight | Bệnh cháy lá sớm | 0.922078 | 0.959459 | 0.940397 | 148 | 154 |
| 2 | Late Blight | Bệnh mốc sương | 0.978873 | 0.975439 | 0.977153 | 285 | 284 |
| 3 | Leaf Mold | Bệnh mốc lá | 0.986207 | 0.993056 | 0.989619 | 144 | 145 |
| 4 | Septoria Leaf Spot | Đốm lá Septoria | 0.984906 | 0.984906 | 0.984906 | 265 | 265 |
| 5 | Spider Mites | Tổn thương do nhện đỏ | 0.980000 | 0.972222 | 0.976096 | 252 | 250 |
| 6 | Target Spot | Bệnh đốm vòng | 0.924107 | 0.976415 | 0.949541 | 212 | 224 |
| 7 | Tomato Yellow Leaf Curl Virus | Virus xoăn vàng lá cà chua | 1.000000 | 0.995019 | 0.997503 | 803 | 799 |
| 8 | Tomato Mosaic Virus | Virus khảm cà chua | 0.982456 | 1.000000 | 0.991150 | 56 | 57 |
| 9 | Healthy | Lá khỏe mạnh | 0.995671 | 0.966387 | 0.980810 | 238 | 231 |

### Confusion Matrix & Error Analysis Highlights
- **Strongest Classes:** `TYLCV` (`F1 = 0.997503`), `Tomato Mosaic Virus` (`F1 = 0.991150`, `56/56` recall despite being the smallest minority class with `261` train samples, supported by weighted cross-entropy), `Leaf Mold` (`F1 = 0.989619`).
- **Lowest-F1 Classes:** `Early Blight` (`F1 = 0.940397`, precision `0.922078`) and `Target Spot` (`F1 = 0.949541`, precision `0.924107`).
- **Most Frequent Confusion Pairs:**
  - `Late Blight` → `Early Blight`: `6`
  - `Spider Mites` → `Target Spot`: `6`
  - `Healthy` → `Target Spot`: `6`
  - `Bacterial Spot` → `Early Blight` (`3`), `Bacterial Spot` → `Late Blight` (`3`)
- **Notable Audit Finding (`PV_TOM_04731`):** The highest-score error (`0.999992`, ground truth `Late Blight`, predicted `Healthy`) corresponds to `d674cbf6-0cdc-407a-97ea-c3f53f2c51e4___GH_HL Leaf 170.JPG`, which exhibits visually uniform green tissue and carries the `GH_HL` (greenhouse healthy leaf) naming pattern.

---

## 4. Prediction Score Calibration (`outputs/evaluation/calibration_summary.json`)

- **MobileNetV3-Small (`15` equal-width bins, no test calibration fitting):**
  - `ECE = 0.005626`, Unweighted NLL `= 0.057168`
  - Mean Top-1 Score (all `2,723`): `0.979546` | Correct (`2,672`): `0.984352` | Incorrect (`51`): `0.727760`
  - `2,511` samples fall in `[0.9333, 1.000]` with empirical accuracy `0.998009`.
- **Custom CNN (`15` equal-width bins):**
  - `ECE = 0.021394`, Unweighted NLL `= 0.110072`
  - Mean Top-1 Score (all `2,723`): `0.946090` | Correct (`2,634`): `0.955251` | Incorrect (`89`): `0.674961`
- **Important Caution:** Softmax scores are reported in the UI as **“Điểm dự đoán của mô hình”** and must never be interpreted as calibrated clinical/diagnostic probabilities; high scores (e.g., `0.999992` on `PV_TOM_04731`) do not guarantee correctness.

---

## 5. Redistribution & Publication Review

- **Raw PlantVillage Dataset (`data/raw/`):** Excluded from Git (`CC BY-SA 3.0` per upstream `README_HF.md`, no standalone root `LICENSE`). Do not redistribute the raw dataset.
- **ImageNet Pretrained Weights (`MobileNet_V3_Small_Weights.IMAGENET1K_V1`):** Stored in local torch cache outside repository.
- **Trained Checkpoints (`models/*.pt`) & Dataset-Derived Images (`outputs/gradcam/`):** Kept local-only via `.gitignore` during Phase 4 until final Phase 6/7 review (`outputs/plots/misclassification_examples.png` and `sample_grid.png` carry PlantVillage attribution and should undergo final redistribution check before public push).
- **Safe Reproducibility Artifacts:** Evaluation JSON/CSV summaries, confusion matrix CSVs, and aggregate plots contain no raw images.

---

## 6. Methodological Limitations

1. **Residual Data Leakage Uncertainty:** `20.73%` of original images lack physical-leaf IDs and `149` ambiguous `pHash <= 6` pairs remain unmerged across splits.
2. **Laboratory Domain Shift:** PlantVillage images were captured on detached leaves under controlled lighting; field deployment on real farm photos is unvalidated.
3. **Closed-Set 10-Class Assumption:** Models cannot reject unrelated crops, non-leaf objects, or unlisted diseases.
4. **Not Validated for Agricultural Deployment:** Strictly an educational portfolio prototype.
