# Thích nghi Miền hỗn hợp & Đánh giá MobileNetV3-Small V2 (`DOMAIN_ADAPTATION`)

Tài liệu kỹ thuật tổng hợp quy trình khắc phục hiện tượng sụt giảm hiệu năng trên ảnh thực địa/internet (Phase 6.5B), đồng thời bảo toàn nguyên vẹn mô hình V1 và các bộ dữ liệu kiểm chứng đã đóng băng.

---

## 1. Bối cảnh và Động lực thực nghiệm

1. **Thất bại tổng quát hóa ban đầu của V1 (Phase 6.5A):** Mặc dù `MobileNetV3-Small V1` đạt `98.13%` accuracy (`0.9768` macro F1) trên tập PlantVillage Test (`n = 2,723`), kiểm chứng trên tập ảnh web ngoài phòng thí nghiệm **PlantDoc Test (`n = 68`, 8 lớp có ground-truth, đầu ra 10 lớp không che)** chỉ đạt **`30.88%` accuracy** (`0.1693` macro F1) với `ECE = 0.5639` và `79.4%` dự đoán bị hút về hai lớp `Early Blight` (`29/68`) và `Late Blight` (`25/68`).
2. **Thử nghiệm thăm dò 8 ảnh internet của người dùng:** Trong ghi nhận thăm dò ban đầu trên 8 ảnh tải từ internet (không lưu tệp ảnh gốc hay nhãn dự đoán chi tiết trong workspace, không dùng làm benchmark chính thức), V1 chỉ đoán đúng `3/8` (`37.50%`), với toàn bộ `5/5` ca đoán sai đều có điểm Top-1 `> 95%` (TB nhóm sai `98.74%`). Ngưỡng minh họa `0.70` không lọc được vì Softmax tập đóng luôn chuẩn hóa tổng bằng 1.0 và AUROC tách đúng/sai trên PlantDoc chỉ đạt `0.5745`.
3. **Bằng chứng kiểm định độ bền vững (PlantVillage Val, `n = 100`):** Thu nhỏ tỷ lệ lá `0.65×` làm accuracy của V1 tụt từ `96%` xuống `64%` (viền xám) và `47%` (nền nhiễu); thay phông studio đồng nhất bằng nhiễu lá/đất làm accuracy tụt xuống `66%` (`-30 pp`).

---

## 2. Dữ liệu PlantDoc, Kiểm toán và Chia tập Không Rò rỉ

- **Nguồn & Bản quyền:** [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset), commit cố định `5467f6012d78d1c446145d5f582da6096f852ae8` (Singh et al., ACM India CoDS-COMAD 2020), giấy phép **`CC-BY-4.0`**.
- **Thành phần & Giới hạn nhãn:** Tải chọn lọc `746` ảnh cà chua (`677` train, `69` test). Loại bỏ `10` mẫu trùng lặp/mâu thuẫn (`4` trùng khác nhãn, `2` trùng nội bộ, `2` trùng pixel chính xác `train↔test`, `2` gần trùng `train↔test`); giữ `736` ảnh sạch trên `720` nhóm hợp nhất (`0` trùng với `18,160` ảnh PlantVillage).
- **Phân chia đóng băng (`seed = 42`):** `external_train = 534`, `external_val = 134`, `external_test = 68` với **0** chồng lấn `sample_id`, `relative_path`, `file_sha256`, `pixel_hash`, `ext_group_id` và cạnh gần trùng.
- **Lớp khuyết & bất định nhãn nguồn:** PlantDoc thiếu hoàn toàn **`Target Spot`** (`0` ảnh) và **`Spider Mites`** chỉ có `1` ảnh Train, `1` ảnh Val, `0` ảnh Test. Tên thư mục web như `Tomato leaf` (Healthy), `Tomato mold leaf` (Leaf Mold) và `Tomato leaf yellow virus` (TYLCV) được giữ nguyên minh bạch mà không tự ý gán khẳng định chẩn đoán bệnh học độc lập.

---

## 3. Huấn luyện Hỗn hợp V2 (`train_domain_adaptation.py`)

- **Cache ảnh PlantDoc train/val:** Ảnh Train (`534`) và Val (`134`) được chuẩn hóa EXIF RGB và giảm cạnh dài về tối đa `1,024 px` dưới `data/external/plantdoc_cache_1024/` (bỏ qua qua `.gitignore`, tuyệt đối không chạm `external_plantdoc_test.csv`).
- **Chiến lược lấy mẫu cân bằng 50% / 50% mỗi epoch (`6,400` lượt mẫu/epoch):**
  - `3,200` lượt PlantVillage Train (`320` lượt/lớp × `10` lớp) xoay vòng có thứ tự trên toàn bộ `12,699` ảnh PV Train qua các epoch (`3,141` ảnh PV duy nhất/epoch do lớp Mosaic Virus có 261 ảnh gốc được xoay đủ và các lớp lớn xoay dần).
  - `3,200` lượt PlantDoc Train từ `534` ảnh duy nhất: lặp `6×` với 533 ảnh thuộc các lớp đủ mẫu và giới hạn `2×` cho duy nhất 1 ảnh `Spider Mites` (`class 5`).
- **Trọng số cân bằng điều tiết (`outputs/domain_adaptation/training/v2_class_weights.json`):** `w_c = normalize_mean1(clip(sqrt(6400 / (10 * E_c)), 0.5, 2.0))`, tránh bù trừ kép mất cân bằng và không phóng đại trọng số cho 1 ảnh ngoại lai đơn lẻ.
- **Augmentation tăng cường độ bền vững (`PlantVillageRobustTransform` & `PlantDocRobustTransform`):** Kết hợp đa dạng hóa phông nền bằng mặt nạ tiền cảnh bảo toàn vùng tổn thương (`p=0.35`), **thu nhỏ & đặt lá đa vị trí `_zoom_out_place` (`scale ∈ [0.55, 0.88]`, `p=0.45`)**, `RandomResizedCrop`, xoay/dịch/nghiêng phối cảnh nhẹ, biến đổi sáng/tương phản, mờ nhẹ và nén JPEG ngẫu nhiên. Validation & Test giữ nguyên tiền xử lý tất định `224×224` của V1.
- **Khởi tạo & Tối ưu CPU:** Khởi tạo từ V1 (`SHA-256: 038a59c3...`), mở khóa `features[10..12]` + `classifier` (`1,245,738 / 1,528,106` tham số), khóa `features[0..9]` và giữ mọi BatchNorm đóng băng ở `eval()`. `AdamW`, `backbone_lr = 5e-5`, `classifier_lr = 1.5e-4`, `weight_decay = 1e-4`, `batch_size = 32`, `threads = 8`, `num_workers = 2`, tối đa `10` epoch (`patience = 3`).
- **Thời lượng đo thực tế:** Benchmark ngắn 20 batch đo `313.58 img/s`; thực tế đầy đủ kèm augmentation phông nền & kiểm định 2 miền tốn **`911.05 giây`** (`~91.1 giây/epoch` cho 10 epoch).

### Phân tách chế độ Thực nghiệm Gốc và Chế độ Tái lập (`--reproduction-mode`)
Vì kho mã nguồn công khai không phân phối tệp trọng số `.pt`, dự án tách biệt rõ hai chế độ vận hành trong `src/domain_adaptation.py` và `src/domain_adaptation_eval.py`:
1. **Chế độ Thực nghiệm Gốc (Mặc định):** Bảo vệ nguyên vẹn bộ thí nghiệm đã công bố bằng mã băm cứng `EXPECTED_V1_SHA256` (`038a59c3...`) và `EXPECTED_CUSTOM_CNN_SHA256` (`1b55ec1e...`), toàn bộ manifest đóng băng PlantVillage/PlantDoc và thư mục kết quả `outputs/domain_adaptation/`.
2. **Chế độ Tái lập cục bộ (`--reproduction-mode`):** Dành cho người dùng tự huấn luyện lại V1 trên máy cá nhân (tạo ra tệp `.pt` hợp lệ nhưng có SHA-256 khác với bản gốc). Chế độ này **vẫn kiểm tra nghiêm ngặt** kiến trúc (`mobilenet_v3_small`), kích thước `224×224`, `class_mapping` 10 lớp, chuẩn hóa ImageNet, `manifest_checksums` bên trong checkpoint, nạp an toàn `weights_only=True`, và đối chiếu SHA-256 với `--v1-selection-json` hoặc `--expected-parent-sha256`, đồng thời **cách ly hoàn toàn** đầu ra sang `outputs/reproductions/<run_id>/domain_adaptation/` và `models/reproductions/<run_id>/` (mang nhãn `model_version="v2_reproduced"`, `experiment_mode="reproduction"`), từ chối ghi đè số liệu công bố gốc. Việc tái lập huấn luyện trên phần cứng/PyTorch khác nhau không bảo chứng tạo ra checkpoint hoặc chỉ số giống hệt từng bit.

---

## 4. Chọn Checkpoint theo Validation & Quyết định Triển khai (`deployment_selection.json`)

Trước khi chạm bất kỳ tập Test nào:
- **Baseline V1 trên Validation (`v1_validation_baseline.json`):**
  - `PV_Val`: Accuracy `0.974670`, Macro F1 **`0.969898`**
  - `PD_Val` (`n=134`, 9 lớp hỗ trợ, đầu ra 10 lớp không che): Accuracy `0.283582`, Macro F1 **`0.160553`** (8 lớp `≥2` mẫu: `0.180622`; 10 lớp: `0.144498`)
  - Combined Score `S_V1 = 0.5 × 0.969898 + 0.5 × 0.160553 = 0.565226`
- **V2 tốt nhất (Epoch 8):**
  - `PV_Val`: Accuracy **`0.968062`**, Macro F1 **`0.958151`** (**đạt ngưỡng sàn `≥ 0.94`**)
  - `PD_Val`: Accuracy **`0.522388`** (`+23.88 pp`), Macro F1 (9 lớp) **`0.440712`** (`+28.02 pp`), Macro F1 (8 lớp) **`0.495801`**
  - Combined Score `S_V2 = 0.699431` (`+0.1342` so với V1)
- **Kết quả phê duyệt:** Cả 4 quy tắc chấp nhận đều đạt (`PV_Val_MacroF1 >= 0.94`, `PD_Val_MacroF1(V2) > PD_Val_MacroF1(V1)`, `S(V2) > S(V1)`, nạp lại offline + Grad-CAM an toàn), nên **`V2` (`models/mobilenet_v3_small_v2_best.pt`, SHA-256 `f4de054068c9979e32e9fe720318ee1a488763f0cfd137d4e74d2409b3e0363c`, `5.9652 MB`) được chốt làm mô hình mặc định**, trong khi **V1 vẫn giữ nguyên vẹn** làm mốc đối chứng.

---

## 5. Kết quả Đối chiếu Hồi cứu trên Tập Test & Phân tích Độ tin cậy

> **Ghi chú phương pháp:** Vì kết quả V1 trên cả PlantVillage Test và PlantDoc Test đã được quan sát ở Phase 4 / 6.5A, các số liệu V2 dưới đây là **đối chiếu hồi cứu trên benchmark đóng băng**, không đại diện cho dữ liệu thực địa hoàn toàn mới chưa từng quan sát.

| Miền kiểm thử | Phiên bản | Accuracy (95% Wilson CI) | Macro F1 (lớp có GT) | Macro F1 (10 lớp) | Top-3 Acc | ECE (15 bins) | NLL | AUROC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **PlantVillage Test** (`n=2,723`, 10 lớp) | V1 | **0.9813** (`2,672/2,723`) | **0.9768** | **0.9768** | 0.9993 | **0.0056** | **0.0572** | **0.9604** |
| **PlantVillage Test** (`n=2,723`, 10 lớp) | **V2** | 0.9673 (`[0.9600, 0.9734]`) | 0.9562 | 0.9562 | **0.9996** | 0.0077 | 0.0963 | 0.9477 |
| **PlantDoc Test** (`n=68`, 8 lớp, unmasked) | V1 | 0.3088 (`21/68`) | 0.1693 | 0.1354 | 0.5294 | 0.5639 | 8.7623 | 0.5745 |
| **PlantDoc Test** (`n=68`, 8 lớp, unmasked) | **V2** | **0.5000** (`[0.3844, 0.6156]`) | **0.4869** | **0.3895** | **0.7647** | **0.2174** | **1.8797** | **0.7664** |

- **Phân tích bắt cặp (Paired Bootstrap 5,000 lần theo nhóm):** Trên PlantDoc (`n=68`), V2 sửa đúng **18** ca V1 từng sai và chỉ sai ngược **5** ca V1 từng đúng (`+19.12 pp`, `95% CI: [+5.88%, +32.35%]`). Trên PlantVillage (`n=2,723`), chênh lệch `-1.40 pp` (`95% CI: [-2.07%, -0.75%]`, `14` sửa đúng vs `52` sai thêm).
- **Cải thiện toàn bộ các lớp PlantDoc:** Năm lớp từng đạt `0.0000` F1 ở V1 đều hồi phục (`TYLCV`: `0.7692`, `Healthy`: `0.4615`, `Leaf Mold`: `0.3077`, `Bacterial Spot`: `0.2609`, `Mosaic Virus`: `0.1667`), đồng thời `Septoria` (`0.4762 → 0.6957`), `Early Blight` (`0.4211 → 0.6250`) và `Late Blight` (`0.4571 → 0.6087`) đều tăng. `0/68` ca rò sang 2 lớp vắng mặt (`Spider Mites`, `Target Spot`).
- **Calibration & Temperature Scaling (`v2_temperature_scaling.json`):** Fitting `T = 1.8587` riêng trên Validation cân bằng giúp giảm ECE PlantDoc (`0.2174 → 0.1469`) nhưng làm tăng ECE PlantVillage (`0.0077 → 0.0741`); do đó V2 giữ nguyên Softmax thô làm đầu ra chính và không coi hiệu chuẩn nhiệt độ là bộ lọc OOD.
- **Độ bền vững (`n=100` PlantVillage Val):** V2 tăng vượt trội ở `Scale 0.65× viền xám` (`64% → 88%`, `+24 pp`), `Scale 0.65× nền nhiễu` (`47% → 64%`, `+17 pp`) và `Thay phông nền` (`66% → 87%`, `+21 pp`).
- **Tương thích Grad-CAM & Hiệu năng CPU:** `backbone.features.12` hoạt động chính xác (`0` hook sót, trọng số bất biến), độ trễ phân loại E2E BS=1 đạt **`8.903 ms`** (kèm Grad-CAM **`21.216 ms`**) trên Ryzen 7 8845H (`8` luồng).

---

## 6. Giới hạn còn lại

- Tập kiểm thử PlantDoc còn nhỏ (`68` ảnh), khuyết hoàn toàn `Target Spot`, thiếu `Spider Mites` trong tập Test (`1` Train / `1` Val), và tồn tại bất định nhãn nguồn web.
- Cả V1 lẫn V2 vẫn là mô hình phân loại **tập đóng 10 lớp**, chưa có khả năng phát hiện ảnh ngoài phân bố (OOD) thực thụ và **không thay thế chẩn đoán bệnh học nông nghiệp chuyên nghiệp**.
