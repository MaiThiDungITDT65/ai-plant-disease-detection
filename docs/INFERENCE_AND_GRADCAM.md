# Inference Pipeline & Grad-CAM Guide — Phase 4

## 1. Local Inference Pipeline (`src/inference.py`)

- **Default Deployment Model:** `models/mobilenet_v3_small_best.pt` (`MobileNetV3SmallClassifier`, `224x224` RGB, ImageNet normalization). Custom CNN (`models/custom_cnn_best.pt`, `160x160` RGB) can be loaded explicitly via `--checkpoint` for research comparison.
- **Offline Safe Reconstruction (`load_model_from_checkpoint` in `src/models.py`):**
  - Uses `torch.load(..., map_location="cpu", weights_only=True)` inside `torch.serialization.safe_globals([torch.torch_version.TorchVersion])`.
  - Validates required metadata (`architecture`, `model_state_dict`, `class_mapping` `0..9`, `input_size`) and reconstructs with `pretrained=False` (zero runtime network calls).
  - Never falls back silently to an untrained model.

### Defensive Input Validation (`validate_and_load_image`)
- **Upload Limits:** Rejects `0`-byte files, files `> 10 MB` (`MAX_UPLOAD_BYTES`), and decoded images `> 25,000,000` pixels (`MAX_DECODED_PIXELS`) while keeping Pillow's decompression-bomb protection active.
- **Format Verification:** Inspects actual decoded Pillow format (`JPEG` or `PNG` only), ignoring spoofed extensions.
- **Orientation & Channel Safety:** Applies `ImageOps.exif_transpose()` for smartphone EXIF orientation, composites `RGBA`/`LA`/transparent `P` onto white RGB background, and converts `L` (grayscale) safely to `RGB` in memory without temporary files.
- **Closed-Set Limitation:** Explicitly attaches Vietnamese educational disclaimer noting the classifier only covers 10 PlantVillage tomato leaf classes and may output high scores on unrelated images.

---

## 2. Grad-CAM Explainability (`src/gradcam.py`)

- **Target Layer:** `backbone.features.12` for `MobileNetV3-Small` (producing `(1, 576, 7, 7)` activations) and `block4` for `CustomTomatoCNN`.
- **Algorithm:**
  1. Keeps `model.eval()` (BatchNorm and Dropout frozen).
  2. Registers a forward hook inside `try ... finally: handle.remove()` (prevents hook leaks).
  3. Runs forward pass with `torch.enable_grad()` on a detached input clone and computes `torch.autograd.grad(target_logit, target_activations)` using the raw target-class logit (predicted class by default, or an explicitly validated `0..9` class index).
  4. Pools spatial gradients (`mean` over `H, W`), weights activation channels, applies `ReLU`, resizes bilinearly to `(224, 224)` aligned to the EXIF-corrected model input, safely handles zero/non-finite maps, normalizes to `[0, 1]`, and blends `COLORMAP_JET` (`alpha=0.45`) onto the resized RGB image.
- **Verified Checks (`outputs/evaluation/gradcam_verification.json`):**
  - `hooks_left_on_target_layer = 0`
  - `invalid_target_class_raises_value_error = True`
  - `zero_map_handled_safely = True`
  - `model_weights_unchanged = True`
  - `no_parameter_grad_accumulation = True`
  - `prediction_unchanged = True` across all 4 representative test panels (`correct_diseased`, `incorrect_prediction`, `minority_mosaic_virus`, `correct_healthy`).
- **Grad-CAM Limitations:** Highlights spatial regions influencing the selected logit; it is **not** a lesion segmentation mask, causal proof, guaranteed localization of pathology, or agricultural diagnosis.

---

## 3. CPU Inference Benchmark (`outputs/evaluation/inference_benchmark.json`)

Measured on local `AMD Ryzen 7 8845H` (`cpu`, `threads=8`, warm-start after `10` BS=1 warm-up / `5` Grad-CAM & BS=32 warm-up iterations):

- **Cold Checkpoint Load:** `MobileNetV3-Small = 75.31 ms` | `Custom CNN = 8.91 ms`
- **MobileNetV3-Small (`224x224`, Selected):**
  - Decode + Preprocess (`BS=1`, 50 iters): mean `1.560 ms`, median `1.490 ms`, P95 `1.808 ms` (`641.01 img/s`)
  - Model Forward Only (`BS=1`, 50 iters): mean `6.114 ms`, median `6.135 ms`, P95 `6.567 ms` (`163.55 img/s`)
  - End-to-End Classification (`BS=1`, 50 iters): mean `10.170 ms`, median `9.738 ms`, P95 `12.583 ms` (`98.33 img/s`)
  - Grad-CAM Explain Only (`BS=1`, 30 iters): mean `11.162 ms`, median `10.600 ms`, P95 `14.257 ms` (`89.59 img/s`)
  - End-to-End + Grad-CAM (`BS=1`, 30 iters): mean `21.308 ms`, median `20.367 ms`, P95 `25.467 ms` (`46.93 img/s`)
  - Model Forward Only (`BS=32`, 15 iters): mean `60.135 ms`, median `51.891 ms`, P95 `91.533 ms` (`532.14 img/s`)
- **Custom CNN (`160x160`):**
  - Decode + Preprocess (`BS=1`, 50 iters): mean `1.239 ms`, median `1.228 ms`, P95 `1.293 ms` (`807.20 img/s`)
  - Model Forward Only (`BS=1`, 50 iters): mean `3.607 ms`, median `3.571 ms`, P95 `3.901 ms` (`277.22 img/s`)
  - End-to-End Classification (`BS=1`, 50 iters): mean `6.486 ms`, median `6.187 ms`, P95 `7.607 ms` (`154.18 img/s`)
  - Model Forward Only (`BS=32`, 15 iters): mean `126.329 ms`, median `124.114 ms`, P95 `136.495 ms` (`253.31 img/s`)

---

## 4. Verified CLI Commands

```powershell
# Re-run complete Phase 4 held-out evaluation, calibration, Grad-CAM audit & benchmark
.\.venv\Scripts\python.exe evaluate.py

# Single-image classification (offline CPU, default MobileNetV3-Small)
.\.venv\Scripts\python.exe predict.py --image path\to\leaf.jpg

# Single-image classification + Grad-CAM overlay & JSON export
.\.venv\Scripts\python.exe predict.py --image path\to\leaf.jpg --gradcam --output-dir outputs\gradcam\cli_out
```

Supported `predict.py` flags: `--image`, `--checkpoint`, `--gradcam`, `--target-class`, `--output-dir`, `--threads`, `--json`.
