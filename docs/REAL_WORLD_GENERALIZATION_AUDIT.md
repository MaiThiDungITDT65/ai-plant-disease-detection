# Báo cáo Kiểm toán Tổng quát hóa Thực tế & Đường ống Suy luận (Phase 6.5A)

Tài liệu này tổng hợp kết quả điều tra nguyên nhân mô hình **MobileNetV3-Small V1** (đạt `98.13%` accuracy / `0.9768` macro F1 trên tập kiểm thử PlantVillage) bị phân loại sai khi người dùng thử nghiệm với ảnh lá cà chua tải từ internet.

Toàn bộ quá trình kiểm toán được thực hiện trên môi trường CPU cục bộ **mà không huấn luyện lại, không ghi đè V1** (`models/mobilenet_v3_small_best.pt`, SHA-256 `038a59c326667e0387ae8fbbf857550d8611c1a4129abca41909990d8b097af5`) và **không chỉnh sửa các manifest/kết quả PlantVillage đã đóng băng**.

---

## 1. Kết luận Điều tra Nguyên nhân Gốc rễ

- **Không có lỗi phần mềm trong đường ống suy luận hay Grad-CAM:** Kiểm tra tương đương trên 30 ảnh PlantVillage phủ đủ 10 lớp cho thấy xác suất Softmax khớp chính xác tuyệt đối (`max abs diff = 0.0`) giữa quy trình đánh giá gốc (`TomatoLeafDataset` + `get_eval_transforms`), `PlantDiseasePredictor(path)`, `predict.py --json`, luồng bytes `io.BytesIO`, và luồng Streamlit `run_locked_prediction` kèm Grad-CAM (`0` sai lệch nhãn dự đoán, `0` hook rò rỉ, tổng tham số không đổi).
- **Nguyên nhân chính là Domain Shift kết hợp lệ thuộc tỷ lệ & phông nền (Shortcut Learning):**
  - Ảnh PlantVillage chụp lá tách rời ở cự ly cận, chiếm phần lớn khung hình trên nền xám/đen đồng nhất (`256×256 RGB`).
  - Đối chuẩn độc lập trên tập kiểm thử ngoài **PlantDoc (`n=68`, 8 lớp)** làm hiệu năng V1 giảm từ `98.13%` xuống **`30.88%` accuracy** (`0.1693` macro F1 trên 8 lớp), đồng thời điểm Softmax trung bình vẫn cao giả tạo (`0.8728` toàn tập; `0.8464` ngay trên 47 ca đoán sai), khiến ECE tăng từ `0.0056` lên **`0.5639`**.
  - Thí nghiệm kiểm định có kiểm soát trên **100 ảnh PlantVillage Validation** khẳng định quan hệ nhân-quả: giữ nguyên nội dung lá và chỉ thay đổi độ sáng/tương phản/nén JPEG chỉ làm giảm `1–5` điểm phần trăm (`91%–95%`), nhưng **thu nhỏ tỷ lệ lá xuống 0.65× giữa khung hình giảm accuracy xuống 64% (nền xám) và 47% (nền nhiễu)**, còn **thay phông nền studio đồng nhất bằng nền nhiễu tự nhiên làm giảm accuracy xuống 66% (-30 pp)**.

---

## 2. Kết quả Kiểm toán Tương đương Đường ống Suy luận

Nguồn chi tiết: `outputs/external_evaluation/inference_equivalence_audit.json` (tạo bởi `scripts/audit_inference_equivalence.py`).

- **Xác thực checkpoint & cấu hình:** V1 SHA-256 khớp `038a59c326667e0387ae8fbbf857550d8611c1a4129abca41909990d8b097af5`; `class_mapping.json` đúng thứ tự `0..9`; tiền xử lý đồng nhất `Resize((224, 224)) + ToTensor() + Normalize(IMAGENET_MEAN, IMAGENET_STD)` với `RGB` và `exif_transpose`.
- **Sai lệch tối đa trên 30 ảnh PlantVillage Test (3 ảnh/lớp × 10 lớp):**
  - So với `mobilenet_test_predictions.csv` đã lưu ở Phase 4: `2.25e-06` (do làm tròn 6 chữ số trong CSV).
  - `PlantDiseasePredictor(path)` vs Evaluation path: **`0.0`**.
  - `PlantDiseasePredictor(io.BytesIO)` vs Evaluation path: **`0.0`**.
  - CLI subprocess `predict.py --json` (5 ảnh) vs Evaluation path: **`0.0`**.
  - Streamlit `run_locked_prediction(..., include_gradcam=True)` vs Evaluation path: **`0.0`**.
- **An toàn Grad-CAM:** `0` forward hook còn sót sau 30 lần giải thích, `model.training == False`, `parameter_sum_delta == 0.0`.

---

## 3. Thu thập, Ánh xạ & Kiểm toán Tập dữ liệu Ngoài PlantDoc

### Nguồn & Giấy phép
- **Kho nguồn:** `https://github.com/pratikkayal/PlantDoc-Dataset` (commit cố định `5467f6012d78d1c446145d5f582da6096f852ae8`, phiên bản classification cắt gọn theo bài báo Singh et al., ACM India CoDS-COMAD 2020).
- **Giấy phép:** `CC-BY-4.0` (`LICENSE.txt` SHA-256 `95df2e9564862e51d69683a899b6dcc8218d577057bdf67322880769ff85f29e`).
- **Tải chọn lọc an toàn:** `scripts/download_plantdoc.py` chỉ tải nhánh ảnh cà chua (`677 train + 69 test = 746` ảnh) vào `data/external/plantdoc/` (được `.gitignore` loại trừ khỏi Git), xác thực SHA-1 từng Git blob, chuẩn hóa tên 20 tệp chứa `?` không hợp lệ trên NTFS và lưu ánh xạ tại `data/external_plantdoc_provenance.json`.

### Ánh xạ lớp tường minh (`data/manifests/external_plantdoc_class_mapping.json`)

| Mã V1 | Lớp PlantVillage (10 lớp) | Thư mục PlantDoc tương ứng | Tin cậy ánh xạ | Train gốc | Test gốc | Train sạch | Val sạch | Test sạch |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 0 | Bacterial Spot | `Tomato leaf bacterial spot` | Trực tiếp | 101 | 9 | 81 | 19 | 8 |
| 1 | Early Blight | `Tomato Early blight leaf` | Trực tiếp | 79 | 9 | 63 | 16 | 9 |
| 2 | Late Blight | `Tomato leaf late blight` | Trực tiếp | 101 | 10 | 79 | 20 | 10 |
| 3 | Leaf Mold | `Tomato mold leaf` | Alias tin cậy cao | 85 | 6 | 67 | 17 | 6 |
| 4 | Septoria Leaf Spot | `Tomato Septoria leaf spot` | Trực tiếp | 140 | 11 | 109 | 28 | 11 |
| 5 | Spider Mites | `Tomato two spotted spider mites leaf` | Trực tiếp (rất ít mẫu) | 2 | 0 | 1 | 1 | 0 |
| 6 | Target Spot | *(Không có trong PlantDoc)* | Thiếu hoàn toàn | 0 | 0 | 0 | 0 | 0 |
| 7 | Tomato Yellow Leaf Curl Virus | `Tomato leaf yellow virus` | Alias tin cậy cao | 70 | 6 | 55 | 13 | 6 |
| 8 | Tomato Mosaic Virus | `Tomato leaf mosaic virus` | Trực tiếp | 44 | 10 | 35 | 9 | 10 |
| 9 | Healthy | `Tomato leaf` | Quy ước PlantDoc | 55 | 8 | 44 | 11 | 8 |
| **Tổng** | **10 lớp mô hình** | **9 thư mục train / 8 thư mục test** | — | **677** | **69** | **534** | **134** | **68** |

### Kết quả kiểm toán & chống rò rỉ (`outputs/external_evaluation/plantdoc_audit_summary.json`)
- **Đọc ảnh:** `746 / 746` ảnh gốc giải mã hợp lệ (`745 JPEG`, `1 PNG`; sau khi loại `10` ảnh JPEG trùng lặp còn `736` ảnh sạch gồm `735 JPEG`, `1 PNG`; `width` từ `115` đến `6,000 px`, `height` từ `69` đến `6,000 px`, dung lượng tối đa `5,690.43 KB`, không ảnh nào vượt ngưỡng `10 MB / 25 MP` của giao diện Streamlit).
- **Trùng lặp chéo với PlantVillage (18,160 ảnh):** **0** trùng khớp chính xác (`file_sha256`, `pixel_hash`) và **0** gần trùng (`pHash ≤ 4 & dHash ≤ 6`; chỉ `1` cặp ứng viên lỏng `pHash ≤ 6`).
- **Loại bỏ 10 ảnh trong PlantDoc để đảm bảo tính sạch & chống rò rỉ:**
  - `4` ảnh trùng lặp chính xác khác nhãn (`conflicting_label_exact_duplicate`).
  - `2` ảnh trùng lặp chính xác trong cùng tập (`exact_duplicate_within_split`).
  - `2` ảnh trong tập `train` trùng lặp pixel chính xác với tập `test` gốc (`exact_duplicates_crossing_official_test_removed`).
  - `2` ảnh trong tập `train` gần trùng khớp (`pHash ≤ 4 & dHash ≤ 6`) với tập `test` gốc (`near_duplicates_crossing_official_test_removed`).
- **Tập đóng băng sau kiểm toán (`seed = 42`):** `736` ảnh sạch trên `720` nhóm hợp nhất (`external_train = 534`, `external_val = 134`, `external_test = 68`), xác nhận **0 chồng lấn** giữa cả 3 tập trên `sample_id`, `relative_path`, `file_sha256`, `pixel_hash`, `ext_group_id` và mọi cạnh gần trùng được chấp nhận (`18` cặp).

---

## 4. Đánh giá Baseline MobileNetV3-Small V1 trên PlantDoc Held-Out Test

Nguồn chi tiết: `outputs/external_evaluation/v1_plantdoc_test_metrics.json`, `v1_plantdoc_classification_report.csv`, `v1_plantdoc_confusion_matrix.csv`, `outputs/plots/v1_plantdoc_confusion_matrix.png`, `outputs/plots/v1_plantvillage_vs_plantdoc_comparison.png`.

- **Không che lớp (Unmasked 10-class output):** Giữ nguyên toàn bộ 10 logits đầu ra, không mask lớp 5 và 6, không tái chuẩn hóa Softmax.
- **Định nghĩa chỉ số Macro:** Macro Precision / Recall / F1 chính tính trung bình đều trên **8 lớp có nhãn thực tế trong PlantDoc Test** (`labels=[0,1,2,3,4,7,8,9]`, `zero_division=0`), trong khi bất kỳ dự đoán nào rơi vào lớp vắng mặt 5 hoặc 6 vẫn giữ nguyên để phạt Recall và Accuracy (tính phụ thêm trung bình trên cả 10 lớp với lớp vắng mặt cho F1 = 0).

| Chỉ số | PlantVillage Test (`n=2,723`, 10 lớp) | PlantDoc Test (`n=68`, 8 lớp có ground-truth) | Ghi chú |
|---|---:|---:|---|
| Accuracy | **0.9813** (`98.13%`) | **0.3088** (`30.88%`, `21/68`) | Sụt giảm -67.24 điểm % |
| Top-3 Accuracy | **0.9993** (`99.93%`) | **0.5294** (`52.94%`) | — |
| Macro Precision (8 lớp) | 0.9745 *(10 lớp)* | **0.1370** *(10 lớp: 0.1096)* | Độ thiên lệch dự đoán vào lớp 1 & 2 |
| Macro Recall (8 lớp) | 0.9795 *(10 lớp)* | **0.2679** *(10 lớp: 0.2143)* | — |
| Macro F1 (8 lớp) | **0.9768** *(10 lớp)* | **0.1693** *(10 lớp: 0.1354)* | — |
| Weighted F1 | 0.9814 | **0.2000** | — |
| ECE (15 bins) / NLL | `0.0056` / `0.0572` | **`0.5639`** / **`8.7623`** | Tự tin sai rất cao |
| Điểm Top-1 TB (Toàn tập / Đúng / Sai) | `0.9795` / `0.9844` / `0.7278` | **`0.8728` / `0.9319` / `0.8464`** | Không thể dùng Softmax lọc OOD |
| Rò sang lớp vắng mặt (5, 6) | — | **0 / 68** (`0.0%`) | 0 ảnh đoán thành lớp 5 hoặc 6 |

- **Xu hướng nhầm lẫn nổi bật:** V1 dự đoán **`Early Blight` tới 29 / 68 lần (42.6%)** và **`Late Blight` tới 25 / 68 lần (36.8%)** — tổng cộng `79.4%` toàn bộ dự đoán bị kéo về 2 lớp này, dẫn đến `0.0` F1 trên `Bacterial Spot` (`0/8`), `Leaf Mold` (`0/6`), `TYLCV` (`0/6`), `Mosaic Virus` (`0/10`) và `Healthy` (`0/8`). Trong đó 5/8 ảnh `Healthy` bị đoán thành `Late Blight`, 5/11 `Septoria Leaf Spot` bị đoán thành `Early Blight`, và có các lỗi điểm Softmax gần `1.0` (`tmv-tomato-9.jpg` -> `Late Blight` `1.0`, `Tomato+Bacterial+Spot+on+Leaves.jpg` -> `Early Blight` `0.999999`).

### Thử nghiệm thăm dò 8 ảnh từ internet của người dùng (Exploratory Pilot — Không phải benchmark chính thức)
Ghi nhận kết quả người dùng thử thủ công 8 ảnh lá cà chua từ internet trên PlantCare AI V1:
- **Tổng quan:** `3 / 8` đúng (`37.50%`), `5 / 8` sai (`Early Blight` `96.17%`, `Leaf Mold` `97.81%`, `Tomato Mosaic Virus` `99.80%`, `Septoria Leaf Spot – Sample 1` `99.96%`, `Healthy` `99.97%`); điểm trung bình nhóm đúng `97.57%`, nhóm sai `98.74%` (`5/5` ca sai đều `> 95%`).
- **Giới hạn & trung thực dữ liệu:** Đây chỉ là quan sát thăm dò nhỏ; tệp ảnh gốc, nguồn URL và nhãn lớp dự đoán cụ thể không có mặt trong workspace, đồng thời nhãn của một số ảnh tải từ internet chưa được kiểm chứng bệnh học độc lập. Không bịa đặt nhãn dự đoán hay dùng 8 ảnh này để tính chỉ số tổng quát hóa chính thức hoặc làm tập kiểm thử cuối sau khi ra quyết định phát triển.

### Vì sao ngưỡng minh họa `0.70` không phát hiện được các ca sai tự tin cao? (`v1_plantdoc_overconfidence_analysis.json`)
1. **Ràng buộc tổng xác suất Softmax tập đóng:** $\sum_{c=0}^{9} p_c = 1.0$. Mọi ảnh đi qua mô hình (kể cả ảnh ngoài phân bố hay lệch miền nặng) đều phải dồn trọng lượng vào một trong 10 lớp đã học, không có lớp "không xác định" hay bộ phát hiện mật độ OOD.
2. **Độ lớn vector logit và đường tắt miền studio:** Huấn luyện trên miền PlantVillage tách biệt cao làm khoảng cách logit lớn dần; khi gặp ảnh thực địa/internet có nhiều lá hoặc phông phức tạp, đặc trưng nền/tỷ lệ đẩy mạnh logit vào một số lớp trội (`Early Blight`, `Late Blight`), tạo ra điểm Softmax rất gần `1.0`.
3. **Bằng chứng định lượng (AUROC & tỷ lệ bỏ sót):**
   - Trên **PlantVillage Test (`n=2,723`)**, điểm Top-1 phân tách đúng/sai khá tốt (`AUROC = 0.9604`; đúng TB `0.9844` vs sai TB `0.7278`).
   - Trên **PlantDoc Test (`n=68`)**, khả năng phân tách của điểm Top-1 giảm về gần ngẫu nhiên (**`AUROC = 0.5750`** tính từ điểm CSV làm tròn 6 chữ số, hoặc `0.574468` trên mảng `float32` thô — chênh lệch làm tròn vô hại do các điểm gần `1.0`; đúng TB `0.9319` vs sai TB `0.8464`, trung vị sai **`0.9352`**):
     - Ngưỡng **`0.70`** bỏ sót **`34 / 47` (`72.34%`)** số ca đoán sai trên PlantDoc Test (chỉ bắt được `27.66%`).
     - Ngay cả khi nâng ngưỡng lên **`0.95`**, mô hình vẫn bỏ sót **`22 / 47` (`46.81%`)** ca sai; tại **`0.99`** vẫn bỏ sót **`17 / 47` (`36.17%`)** ca sai nhưng đồng thời gắn cờ nhầm **`12 / 21` (`57.14%`)** ca đoán đúng.
   - Tương đồng nhất quán với tập 8 ảnh thăm dò của người dùng (`5/5` ca sai đều vượt `95%`), chứng minh **điểm Softmax thô không thể dùng làm bộ lọc OOD hay thước đo độ tin cậy chẩn đoán**.

---

## 5. Kiểm định Độ bền vững trên PlantVillage Validation (`n=100`, không chạm Test)

Nguồn: `outputs/external_evaluation/v1_robustness_diagnostics.json`, `outputs/plots/v1_robustness_diagnostics.png`.

| Kịch bản biến đổi (`val.csv`, 10 ảnh/lớp) | Accuracy | Macro F1 | Điểm Top-1 TB | Độ sụt Accuracy so với Clean |
|---|---:|---:|---:|---:|
| Clean PlantVillage Val (`n=100`) | **0.96** | **0.9593** | 0.9774 | — |
| JPEG Compression (`q=50`) | 0.95 | 0.9494 | 0.9670 | -0.01 |
| Brightness `1.4×` (Sáng hơn) | 0.94 | 0.9400 | 0.9620 | -0.02 |
| Contrast `1.4×` (Tăng tương phản) | 0.93 | 0.9301 | 0.9677 | -0.03 |
| Brightness `0.6×` (Tối hơn) | 0.92 | 0.9203 | 0.9657 | -0.04 |
| Contrast `0.6×` / JPEG `q=20` | 0.91 / 0.91 | 0.9099 / 0.9097 | 0.9589 / 0.9372 | -0.05 |
| **Scale `0.65×` (Viền xám trung tính)** | **0.64** | **0.6285** | **0.8507** | **-0.32** |
| **Thay nền studio bằng nhiễu tán lá/đất** | **0.66** | **0.6794** | **0.8784** | **-0.30** |
| **Scale `0.65×` (Nền nhiễu xung quanh)** | **0.47** | **0.4189** | **0.8386** | **-0.49** |

---

## 6. Triển khai Phase 6.5B (V2 Domain Adaptation) & Kết quả

Đề xuất cấu hình V2 trên đã được thực thi và kiểm chứng đầy đủ tại [docs/DOMAIN_ADAPTATION.md](DOMAIN_ADAPTATION.md):
- **Đóng băng Validation & Triển khai (`outputs/domain_adaptation/deployment_selection.json`):** Chọn `V2` (Epoch 8, `PV_Val Macro F1 = 0.958151 >= 0.94`, `PD_Val Macro F1 = 0.440712`, `S = 0.699431 > S_V1 = 0.565226`).
- **Kết quả hồi cứu V2 trên hai tập Test:** PlantVillage Test (`n=2,723`) đạt `96.73%` accuracy / `0.9562` macro F1; PlantDoc Test (`n=68`, 8 lớp) tăng từ `30.88%` → **`50.00%`** accuracy và `0.1693` → **`0.4869`** macro F1 (ECE `0.5639` → `0.2174`, AUROC `0.5745` → `0.7664`).
- **Đề xuất gốc khi thiết kế Phase 6.5A (đã hiện thực hóa):**

Vì tập PlantDoc cà chua đủ sạch (534 train, 134 val) nhưng **không có Target Spot (`0`)** và chỉ có **1 mẫu Spider Mites train / 1 mẫu val**, không nên huấn luyện V2 chỉ bằng PlantDoc. Phương án khả thi trên CPU **AMD Ryzen 7 8845H**:

1. **Khởi tạo & Dữ liệu hỗn hợp cân bằng (Anti-Forgetting + Domain Adaptation):**
   - Khởi tạo từ **V1** (`models/mobilenet_v3_small_best.pt`) để giữ vững không gian đặc trưng 10 lớp (đặc biệt cho lớp 5 và 6).
   - Mỗi epoch kết hợp **tập con phân tầng PlantVillage Train (`~3,200` ảnh, ~320 ảnh/lớp)** + **toàn bộ PlantDoc Train (`534` ảnh lặp trọng số/oversample `6×` = `~3,204` lượt mẫu)** → tổng `~6,400` mẫu/epoch (tỷ lệ nguồn ~50/50 giữa studio và ảnh thực địa), sử dụng trọng số nghịch đảo tần suất hiệu dụng tính trên hỗn hợp huấn luyện. Tiền thu gọn các ảnh PlantDoc có cạnh > `1024 px` một lần trước khi train V2 (từ `data/external/plantdoc/` sang cache train tạm) để tránh nghẽn giải mã ảnh JPEG `5.6 MB` mỗi epoch.
2. **Tăng cường dữ liệu (Augmentation) mô phỏng điều kiện thực tế nhưng hợp sinh học:**
   - Mở rộng `RandomResizedCrop(224, scale=(0.45, 1.0), ratio=(0.75, 1.33))` (chống lệ thuộc lá chiếm trọn khung hình).
   - Bổ sung `RandomPerspective` nhẹ (`distortion_scale=0.15, p=0.3`), `RandomAffine` xoay/dịch nhỏ, `ColorJitter` mạnh hơn vừa phải (brightness/contrast `0.25`, saturation `0.20`), mờ nhẹ (`GaussianBlur` nhỏ p=0.15) và nén JPEG ngẫu nhiên nhẹ (`q=40..95`, p=0.25) — không dùng thay màu phi tự nhiên làm hỏng triệu chứng vàng/nâu bệnh lý.
3. **Hyperparameters & Tiêu chí chọn mô hình (không chạm Test):**
   - Giữ đóng băng 2–3 khối đầu của backbone, mở khóa phần cuối với LR nhỏ (`backbone_lr = 5e-5`, `classifier_lr = 1.5e-4`, `AdamW`, `weight_decay = 1e-4`), `ReduceLROnPlateau`, tối đa `10` epoch (patience `3`).
   - Lưu lịch sử và đánh giá đồng thời **2 bộ kiểm định độc lập**: `PlantVillage Val (2,724 ảnh)` và `PlantDoc External Val (134 ảnh, trên 8 lớp có mặt)` — chọn V2 theo chỉ số kết hợp `0.5 × PV_Val_MacroF1 + 0.5 × PD_Val_MacroF1` (kèm ràng buộc `PV_Val_MacroF1 >= 0.94` để không bị quên kiến thức gốc). Tuyệt đối không dùng `external_plantdoc_test.csv` (`68` ảnh) để chọn siêu tham số hay checkpoint.
4. **Ước tính tài nguyên CPU dựa trên benchmark thực tế Phase 3:**
   - Ở Phase 3 trên cùng máy Ryzen 7 8845H (8 luồng CPU), MobileNetV3-Small Stage 2 chạy `12,699 Train + 2,724 Val = 15,423` ảnh/epoch trong trung vị **`~50.2 giây/epoch`**.
   - Với V2 (`~6,400 Train + 2,858 Val = ~9,258` ảnh/epoch đã tiền giải mã cạnh dài `<=1024 px`), ước tính mỗi epoch tốn khoảng **`~30–40 giây`**, cả chu kỳ 10 epoch tốn **`~5–7 phút`** tổng thời gian trên CPU cục bộ (an toàn, không cần GPU hay dịch vụ đám mây).
