# PlantCare AI — Hệ thống nhận diện bệnh trên lá cà chua bằng học sâu và AI giải thích được

Nguyên mẫu phân loại 10 lớp bệnh trên lá cà chua ứng dụng học sâu (Deep Learning), thích nghi miền (Domain Adaptation) và AI giải thích được (Grad-CAM).

**Explainable Tomato Leaf Disease Classification Using Deep Learning**

> **English Summary**
>
> **PlantCare AI** is an end-to-end, leakage-aware deep learning portfolio prototype for classifying 10 tomato leaf categories (PyTorch CPU on AMD Ryzen 7 8845H, Python `3.12.10`). Starting from `18,160` PlantVillage RGB images (`18,146` clean after removing `14` exact duplicates, grouped into `8,035` split-isolated Union-Find components, `seed = 42`), two models were compared against a majority baseline (`29.49%` test accuracy): a `Custom CNN` (`160×160`, `391,466` params) achieved `96.73%` test accuracy / `0.9598` macro F1, while `MobileNetV3-Small V1` (`224×224`, `1,528,106` params, 2-stage ImageNet transfer learning) was selected strictly via validation macro F1 (`0.9699`) and reached `98.13%` test accuracy (`0.9768` macro F1, `0.0056` ECE) in the laboratory domain.
>
> When audited against real-world web photographs from **PlantDoc** (`746` raw -> `736` clean images across `720` unified groups; `534` Train / `134` Val / `68` held-out Test covering 8 ground-truth classes, missing `Target Spot` and with 0 Test `Spider Mites`), `V1` dropped to `30.88%` accuracy (`21/68`, `0.1693` macro F1 across 8 classes, `0.5639` ECE) despite `0` inference-pipeline bugs. Through balanced **50% PlantVillage / 50% PlantDoc** mixed-domain fine-tuning with explicit zoom-out multi-scale placement and foreground-preserving background diversification, **MobileNetV3-Small V2** passed validation acceptance criteria (`PV_Val Macro F1 = 0.9582 >= 0.94`, `PD_Val Macro F1 = 0.4407`) prior to test access. On frozen retrospective benchmarks, `V2` retained `96.73%` accuracy (`0.9562` macro F1, `99.96%` Top-3) on PlantVillage Test (`n=2,723`) while improving PlantDoc Test (`n=68`, unmasked 10-class output) to **`50.00%` accuracy** (`34/68`, `+19.12 pp`), **`0.4869` macro F1 (8 classes)**, **`76.47%` Top-3**, and **`0.2174` ECE**, with `8.90 ms` CPU classification latency (`21.22 ms` with genuine `backbone.features.12` Grad-CAM). The public repository excludes trained checkpoints and raw datasets (providing `--reproduction-mode` for isolated local reproduction, without claiming bit-exact checkpoint reproducibility), renders `29` aggregate plots, `7` aggregate-only screenshots, and passes `78` automated pytest tests. This prototype is strictly educational without independent field validation or a reliable OOD detector.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![MobileNetV3](https://img.shields.io/badge/Model-MobileNetV3--Small-1E3A8A)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)
![Grad-CAM](https://img.shields.io/badge/XAI-Grad--CAM-2E7D32)

---

## Tech Stack — Công nghệ sử dụng

| Nhóm công nghệ | Công nghệ sử dụng |
| :--- | :--- |
| **Ngôn ngữ lập trình** | Python (`3.12`) |
| **Học sâu (Deep Learning)** | PyTorch (CPU), Torchvision |
| **Kiến trúc mô hình** | Custom CNN (`CustomTomatoCNN`), MobileNetV3-Small (`V1`, `V2`) |
| **Thị giác máy tính** | Image Classification (10 lớp), Data Augmentation |
| **Kỹ thuật huấn luyện** | Transfer Learning, Fine-tuning, Domain Adaptation |
| **AI giải thích được (Explainable AI)** | Grad-CAM (`backbone.features.12`) |
| **Phân tích dữ liệu & Đánh giá** | NumPy, Pandas, Scikit-learn |
| **Trực quan hóa** | Matplotlib, Plotly |
| **Ứng dụng Web** | Streamlit |
| **Kiểm thử** | Pytest |
| **Bộ dữ liệu tham chiếu** | PlantVillage, PlantDoc *(không phân phối ảnh gốc trong kho công khai)* |

---

## Mục lục

1. [Tổng quan bài toán và hành trình kỹ thuật](#1-tổng-quan-bài-toán-và-hành-trình-kỹ-thuật)
2. [Kết quả thực nghiệm đã kiểm chứng (V1 vs V2)](#2-kết-quả-thực-nghiệm-đã-kiểm-chứng-v1-vs-v2)
3. [Ảnh chụp giao diện ứng dụng thực tế](#3-ảnh-chụp-giao-diện-ứng-dụng-thực-tế)
4. [Kiến trúc hệ thống và luồng thực nghiệm đầu cuối](#4-kiến-trúc-hệ-thống-và-luồng-thực-nghiệm-đầu-cuối)
5. [Mười lớp lá cà chua và phân bố dữ liệu đã đối chiếu](#5-mười-lớp-lá-cà-chua-và-phân-bố-dữ-liệu-đã-đối-chiếu)
6. [Kiểm toán dữ liệu, Kiến trúc & Kết quả từng lớp tiêu biểu](#6-kiểm-toán-dữ-liệu-kiến-trúc--kết-quả-từng-lớp-tiêu-biểu)
7. [Cấu trúc kho mã nguồn công khai](#7-cấu-trúc-kho-mã-nguồn-công-khai)
8. [Cài đặt và Khởi chạy nhanh](#8-cài-đặt-và-khởi-chạy-nhanh)
9. [Tái lập toàn bộ thực nghiệm và Kiểm thử](#9-tái-lập-toàn-bộ-thực-nghiệm-và-kiểm-thử)
10. [Hạn chế còn lại và Công bố minh bạch](#10-hạn-chế-còn-lại-và-công-bố-minh-bạch)
11. [Nguồn dữ liệu, Tài liệu tham khảo và Tác giả](#11-nguồn-dữ-liệu-tài-liệu-tham-khảo-và-tác-giả)

---

## 1. Tổng quan bài toán và hành trình kỹ thuật

> **Lưu ý học thuật:** Đây là nguyên mẫu phân loại ảnh **tập đóng 10 lớp lá cà chua** phục vụ mục đích nghiên cứu học thuật và portfolio kỹ thuật AI. Dự án **chưa được kiểm chứng độc lập trên quy mô đồng ruộng thực tế**, **không** phải công cụ chẩn đoán bệnh học nông nghiệp chuyên nghiệp và **không** thay thế tư vấn của chuyên gia bảo vệ thực vật.

Việc phân loại bệnh trên lá cà chua bằng thị giác máy tính đối mặt với nhiều thách thức thực nghiệm: độ mất cân bằng lớp cao (`14.36×`), nguy cơ rò rỉ dữ liệu nếu chia ngẫu nhiên các ảnh chụp cùng một lá vật lý hoặc ảnh trùng lặp, hiện tượng suy giảm tổng quát hóa ngoài phòng thí nghiệm (**Domain Shift** và **tự tin sai quá mức** trên ảnh web/thực địa), cùng nhu cầu giải thích trực quan vùng ảnh ảnh hưởng bằng Grad-CAM.

Dự án **PlantCare AI** được triển khai hoàn chỉnh đầu cuối trên Windows CPU (`AMD Ryzen 7 8845H`, Python `3.12.10`, PyTorch `2.15.0+cpu`), qua các giai đoạn chính:

1. **Thu thập & kiểm toán PlantVillage:** Tải đúng nhánh màu RGB cà chua từ PlantVillage gốc (`18,160` ảnh, `10` lớp), loại `14` ảnh trùng lặp chính xác và chia tập theo `8,035` nhóm hợp nhất (`seed = 42`, không rò rỉ chéo tập được chấp nhận).
2. **Huấn luyện & đánh giá V1:** So sánh `Majority Baseline`, `Custom CNN (160×160)` huấn luyện từ đầu và `MobileNetV3-Small V1 (224×224)` học chuyển giao 2 giai đoạn với `Weighted Cross-Entropy` tính riêng trên tập Train. Chọn `V1` theo `Validation Macro F1 = 0.9699` trước khi đánh giá PlantVillage Test (`98.13%` Accuracy).
3. **Điều tra thất bại thực địa & kiểm toán PlantDoc (Phase 6.5A):** Khi kiểm thử với ảnh ngoài phòng thí nghiệm, `V1` đạt `30.88%` Accuracy (`21/68`, Macro F1 `0.1693`, ECE `0.5639`) trên tập kiểm thử ngoài **PlantDoc (`n=68`, 8 lớp)**; kiểm toán suy luận chứng minh 0 lỗi code mà nguyên nhân gốc đến từ lệ thuộc phông nền phòng thí nghiệm và tỷ lệ lá.
4. **Thích nghi miền hỗn hợp V2 & tăng cường độ bền vững (Phase 6.5B):** Tinh chỉnh `V2` từ `V1` trên hỗn hợp cân bằng **50% PlantVillage Train + 50% PlantDoc Train** kết hợp đa dạng hóa phông nền và thu nhỏ/đặt lá đa tỷ lệ (`_zoom_out_place`), chọn checkpoint tốt nhất bằng **Validation** (`PV_Val Macro F1 = 0.9582 ≥ 0.94`, `PD_Val Macro F1 = 0.4407`).
5. **Giải thích Grad-CAM, hiệu chuẩn & ứng dụng Streamlit 4 trang tiếng Việt:** Tích hợp mặc định `V2` kèm tùy chọn đối chiếu `V1`, Grad-CAM thực tại `backbone.features.12` và phân tích calibration / đối chuẩn độ trễ CPU.

---

## 2. Kết quả thực nghiệm đã kiểm chứng (V1 vs V2)

Mọi số liệu dưới đây được đối chiếu trực tiếp từ các tệp đánh giá thực tế và kiểm toán nhất quán độc lập (`outputs/domain_adaptation/final_metric_consistency_audit.json`):

### Bảng so sánh mô hình trên PlantVillage & Đối chiếu hồi cứu V1 vs V2

> **Lưu ý phương pháp quan trọng:** Vì kết quả `V1` trên PlantVillage Test và PlantDoc Test đã được quan sát trước khi huấn luyện `V2`, các chỉ số của `V2` trên hai tập kiểm thử này là **đối chiếu hồi cứu trên benchmark đóng băng (retrospective benchmark comparison)**, không phải kiểm chứng trên một tập thực địa mới hoàn toàn chưa từng quan sát.

| Mô hình | Đầu vào | Tham số | PV Val Macro F1 | PV Test Acc (`n=2,723`, 10 lớp) | PV Test Macro F1 | PlantDoc Test Acc (`n=68`, 8 lớp có GT) | PlantDoc Macro F1 (8 lớp / 10 lớp) | Top-3 Acc (PD Test) | ECE (PD Test) | CPU E2E (BS=1) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority Baseline | N/A | 0 | 0.0455 | 0.2949 | 0.0455 | — | — | — | — | — |
| Custom CNN *(từ đầu)* | 160×160 | 391,466 | 0.9595 | 0.9673 | 0.9598 | — | — | — | — | 6.486 ms |
| MobileNetV3-Small **V1** | 224×224 | 1,528,106 | **0.9699** | **0.9813** (`2,672/2,723`) | **0.9768** | 0.3088 (`21/68`) | 0.1693 / 0.1354 | 0.5294 | 0.5639 | 10.170 ms |
| **MobileNetV3-Small V2** *(Mặc định)* | **224×224** | **1,528,106** | 0.9582 *(PD Val: 0.4407)* | 0.9673 (`2,634/2,723`) | 0.9562 | **0.5000** (`34/68`) | **0.4869 / 0.3895** | **0.7647** | **0.2174** | **8.903 ms** |

- **Quyết định chọn V2 trước Test (`deployment_selection.json`):** `V2` đạt ngưỡng sàn gốc `PV_Val Macro F1 = 0.958151 ≥ 0.94`, tăng `PD_Val Macro F1` (9 lớp có mặt ở Val) từ `0.160553` lên **`0.440712`** và tăng Combined Score `S = 0.5×PV_Val + 0.5×PD_Val` từ `0.565226` lên **`0.699431`**.
- **Cải thiện bắt cặp trên PlantDoc Test (`n=68`, đầu ra đủ 10 lớp không che mặt nạ):** `V2` sửa đúng **`18` ảnh** mà `V1` từng đoán sai và chỉ sai ngược **`5` ảnh** (`+19.12 pp`, `95% Bootstrap CI: [+5.88%, +32.35%]`), đạt **`0 / 68`** dự đoán rò sang 2 lớp vắng mặt ở PlantDoc Test (`Spider Mites`, `Target Spot`). Năm lớp từng đạt `0.0000` F1 ở `V1` đều hồi phục (`TYLCV`: `0.7692`, `Healthy`: `0.4615`, `Leaf Mold`: `0.3077`, `Bacterial Spot`: `0.2609`, `Tomato Mosaic Virus`: `0.1667`).
- **Hiệu chuẩn & Giảm quá tự tin (15 bins):**
  - Trên **PlantVillage Test (`n=2,723`)**: `V1` đạt `ECE = 0.005626` (NLL `0.057168`, AUROC `0.9604`); `V2` đạt `ECE = 0.007658` (NLL `0.096268`, AUROC `0.9477`); `Custom CNN` đạt `ECE = 0.021394` (NLL `0.110072`).
  - Trên **PlantDoc Test (`n=68`)**: `V2` giảm `ECE` từ `0.563937` xuống **`0.217445`**, giảm `NLL` từ `8.762336` xuống **`1.879654`**, và nâng AUROC phân tách đúng/sai từ `0.5745` (`0.5750` từ CSV) lên **`0.7664`**. Temperature Scaling (`T = 1.858669`) khớp riêng trên Validation được ghi nhận như phân tích nghiên cứu (giảm ECE PlantDoc xuống `0.1469` nhưng làm tăng ECE PlantVillage từ `0.0077 → 0.0741`), do đó **Softmax thô vẫn là đầu ra chính mặc định**.
- **Độ bền vững có kiểm soát (100 ảnh PlantVillage Val):** Khi thu nhỏ tỷ lệ lá `0.65×` trên viền xám, accuracy tăng từ `64%` (`V1`) lên **`88%`** (`V2`); trên nền nhiễu tăng từ `47%` lên **`64%`**; khi thay phông studio đồng nhất bằng nhiễu lá/đất tăng từ `66%` lên **`87%`**.

Chi tiết xem thêm tại [docs/DOMAIN_ADAPTATION.md](docs/DOMAIN_ADAPTATION.md) và [docs/REAL_WORLD_GENERALIZATION_AUDIT.md](docs/REAL_WORLD_GENERALIZATION_AUDIT.md).

---

## 3. Ảnh chụp giao diện ứng dụng thực tế

> **Ghi chú bản quyền ảnh:** Bộ ảnh công khai dưới đây chỉ gồm **7 ảnh chụp màn hình tổng hợp và giao diện di động không chứa ảnh lá gốc** của PlantVillage hoặc PlantDoc. Các ảnh chụp trực tiếp trên mẫu lá kiểm thử (`prediction.png`, `gradcam.png`, `prediction_v2.png`, `gradcam_v2.png`, `prediction_v1_vs_v2.png`) được giữ cục bộ theo chính sách thận trọng tại [docs/ARTIFACTS_AND_LICENSES.md](docs/ARTIFACTS_AND_LICENSES.md).

| Trang Tổng quan (`V2` mặc định & mốc `V1`) | Trang Phân tích dữ liệu (PlantVillage & PlantDoc) |
|---|---|
| ![Trang Tổng quan](assets/screenshots/overview.png) | ![Trang Phân tích dữ liệu](assets/screenshots/data_analysis.png) |

| Trang Đánh giá mô hình (Tab So sánh) | Ma trận nhầm lẫn chuẩn hóa (%) |
|---|---|
| ![Trang Đánh giá mô hình](assets/screenshots/model_evaluation.png) | ![Ma trận nhầm lẫn](assets/screenshots/confusion_matrix.png) |

| Tab G — So sánh V1 vs V2 (PlantVillage & PlantDoc) | Tab G — Calibration & Độ bền vững (`n=100` Val) |
|---|---|
| ![So sánh tổng quát hóa V1 vs V2](assets/screenshots/generalization_comparison.png) | ![Độ bền vững V1 vs V2](assets/screenshots/robustness_comparison.png) |

<details>
<summary>Xem ảnh giao diện Responsive trên Mobile (390×844)</summary>

![Giao diện Mobile Tổng quan](assets/screenshots/mobile_view.png)

</details>

---

## 4. Kiến trúc hệ thống và luồng thực nghiệm đầu cuối

```mermaid
flowchart LR
    A["PlantVillage RGB (18,160)"] --> B["Kiểm toán & Khử trùng (18,146 / 8,035 nhóm)"]
    B --> C["Huấn luyện V1 & Custom CNN (Train-only weights)"]
    C --> D["Chọn V1 theo PV_Val F1 (0.9699) & Đánh giá PV Test (98.13%)"]
    D --> E["Điều tra thực địa & Kiểm toán PlantDoc (746 -> 736, n_test=68)"]
    E --> F["V1 PlantDoc Baseline (30.88%) & Phân tích Robustness"]
    B --> G["Trộn 50/50 PV Train + PD Train + Zoom-Out / BG Aug"]
    E --> G
    G --> H["Tinh chỉnh V2 (10 epoch, chọn Epoch 8 qua Val S=0.6994)"]
    H --> I["Đối chiếu hồi cứu V2 (PV 96.73% | PD 50.00%)"]
    H --> J["Suy luận an toàn (10MB/25MP/EXIF) + Grad-CAM features.12"]
    I --> K["Ứng dụng Streamlit 4 trang (PlantCare AI)"]
    J --> K
```

### Bốn trang trong ứng dụng Streamlit (`PlantCare AI`)

1. **Tổng quan (`app_pages/overview.py`):** Hiển thị KPI của mô hình mặc định **MobileNetV3-Small V2** tách bạch với mốc đối chứng phòng thí nghiệm **V1**, quy trình 7 bước, bảng 10 lớp cà chua và 7 giới hạn học thuật.
2. **Nhận diện bệnh (`app_pages/predict_disease.py`):**
   - Hỗ trợ chọn giữa **`V2` (mặc định)** và **`V1` (đối chứng nghiên cứu)**, tự động xóa sạch kết quả & cache dự đoán cũ ngay khi đổi mô hình hoặc đổi ảnh. Không tự ý thay thế bằng mô hình khác hay mô hình chưa huấn luyện khi thiếu checkpoint.
   - Hỗ trợ tải ảnh `JPG`/`JPEG`/`PNG` (kiểm tra chữ ký định dạng thực, giới hạn `10 MB`, `25 triệu pixel`, xoay EXIF an toàn, không lưu ảnh người dùng) hoặc chọn ảnh đại diện tập Train cục bộ (tự ẩn gọn nếu không có `data/raw/`).
   - Hiển thị Top-1, Top-3 và toàn bộ 10 lớp với nhãn chuẩn **`Điểm dự đoán của mô hình`** (Softmax thô mặc định), độ trễ CPU thực tế, cảnh báo ngưỡng minh họa UI (`0.70`, không phải bộ lọc OOD) và trực quan hóa **Grad-CAM** tại `backbone.features.12` (chọn lớp mục tiêu, chỉnh độ đậm `alpha` không chạy lại model).
3. **Phân tích dữ liệu (`app_pages/data_analysis.py`):** Trực quan hóa thống kê PlantVillage (`18,160 -> 18,146`), kiểm toán chống rò rỉ (`0` chồng lấn nhóm chấp nhận, minh bạch `149` cặp `pHash ≤ 6`), trọng số lớp và mục **Bộ dữ liệu ngoài PlantDoc (`746 -> 736`, `534 / 134 / 68`)** kèm lưu ý rõ `3,200 lượt rút mẫu` lặp lại không tạo thêm ảnh độc lập mới.
4. **Đánh giá mô hình (`app_pages/model_evaluation.py`):** Gồm 7 tab (`A. So sánh mô hình`, `B. Quá trình huấn luyện`, `C. Ma trận nhầm lẫn`, `D. Phân tích lỗi`, `E. Hiệu chuẩn`, `F. Hiệu năng CPU` và `G. Khả năng tổng quát hóa thực tế` với so sánh V1/V2 từng lớp trên PlantDoc, phân tích ghép cặp Bootstrap, Temperature Scaling và Robustness `n=100`).

---

## 5. Mười lớp lá cà chua và phân bố dữ liệu đã đối chiếu

| Mã | Thư mục PlantVillage gốc | Nhãn chuẩn (EN) | Tên hiển thị (VI) | PV Ảnh gốc | PV Ảnh sạch | PV Test Support | PD Train / Val / Test (sạch) |
|---:|---|---|---|---:|---:|---:|---|
| 0 | `Tomato___Bacterial_spot` | Bacterial Spot | Đốm vi khuẩn | 2,127 | 2,127 | 320 | 81 / 19 / 8 |
| 1 | `Tomato___Early_blight` | Early Blight | Bệnh cháy lá sớm | 1,000 | 999 | 148 | 63 / 16 / 9 |
| 2 | `Tomato___Late_blight` | Late Blight | Bệnh mốc sương | 1,909 | 1,901 | 285 | 79 / 20 / 10 |
| 3 | `Tomato___Leaf_Mold` | Leaf Mold | Bệnh mốc lá | 952 | 952 | 144 | 67 / 17 / 6 |
| 4 | `Tomato___Septoria_leaf_spot` | Septoria Leaf Spot | Đốm lá Septoria | 1,771 | 1,771 | 265 | 109 / 28 / 11 |
| 5 | `Tomato___Spider_mites Two-spotted_spider_mite` | Spider Mites | Tổn thương do nhện đỏ | 1,676 | 1,676 | 252 | 1 / 1 / 0 |
| 6 | `Tomato___Target_Spot` | Target Spot | Bệnh đốm vòng | 1,404 | 1,404 | 212 | 0 / 0 / 0 *(khuyết)* |
| 7 | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | Tomato Yellow Leaf Curl Virus | Virus xoăn vàng lá cà chua | 5,357 | 5,357 | 803 | 55 / 13 / 6 |
| 8 | `Tomato___Tomato_mosaic_virus` | Tomato Mosaic Virus | Virus khảm cà chua | 373 | 373 | 56 | 35 / 9 / 10 |
| 9 | `Tomato___healthy` | Healthy | Lá khỏe mạnh | 1,591 | 1,586 | 238 | 44 / 11 / 8 |
| **Tổng** | **10 lớp** | — | — | **18,160** | **18,146** | **2,723** | **534 / 134 / 68 (`736`)** |

---

## 6. Kiểm toán dữ liệu, Kiến trúc & Kết quả từng lớp tiêu biểu

- **PlantVillage (`spMohanty/PlantVillage-Dataset`, commit `7f7ecc7...`):** `18,160` ảnh `256×256 RGB`, loại `14` trùng lặp chính xác cùng nhãn, bao phủ metadata lá vật lý `79.27%` (`14,395 / 18,160`, còn `20.73%` chưa xác định), chia theo `8,035` nhóm hợp nhất (`Train = 12,699`, `Val = 2,724`, `Test = 2,723`). Chi tiết tại [docs/DATASET_AUDIT.md](docs/DATASET_AUDIT.md) và [docs/EXPERIMENTAL_PROTOCOL.md](docs/EXPERIMENTAL_PROTOCOL.md).
- **PlantDoc (`pratikkayal/PlantDoc-Dataset`, commit `5467f60...`, `CC-BY-4.0`):** `746` ảnh cà chua thô (`745 JPEG, 1 PNG`), loại `10` ảnh JPEG trùng lặp/mâu thuẫn nhãn (giữ `736` ảnh sạch trên `720` nhóm hợp nhất; `0` trùng lặp chính xác hoặc gần trùng nghiêm ngặt với PlantVillage).
- **Hiệu năng V1 theo từng lớp trên PlantVillage Test (`outputs/evaluation/mobilenet_classification_report.csv`):**
  - Hai lớp F1 cao nhất: **Virus xoăn vàng lá cà chua (TYLCV)** đạt `F1 = 0.9975` (`Support = 803`) và **Virus khảm cà chua (ToMV)** đạt `F1 = 0.9912` (`Recall = 1.0000`, `Precision = 0.9825`, `0` ca bỏ sót trên `56` ảnh Test).
  - Hai lớp F1 thấp nhất: **Bệnh cháy lá sớm (Early Blight)** đạt `F1 = 0.9404` (`Support = 148`) và **Bệnh đốm vòng (Target Spot)** đạt `F1 = 0.9495` (`0.949541`, `Support = 212`).
- **Tài liệu kỹ thuật chuyên sâu:** [docs/MODEL_ARCHITECTURES.md](docs/MODEL_ARCHITECTURES.md), [docs/TRAINING_PROTOCOL.md](docs/TRAINING_PROTOCOL.md), [docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md), [docs/INFERENCE_AND_GRADCAM.md](docs/INFERENCE_AND_GRADCAM.md).

---

## 7. Cấu trúc kho mã nguồn công khai

```text
ai-plant-disease-detection/
├── app.py                              # Entrypoint Streamlit multipage (st.navigation)
├── train.py                            # CLI huấn luyện Custom CNN & MobileNetV3-Small V1
├── evaluate.py                         # CLI đánh giá PlantVillage Test, Calibration & Benchmark
├── predict.py                          # CLI suy luận cục bộ + Grad-CAM
├── train_domain_adaptation.py          # CLI tinh chỉnh hỗn hợp V2 (50% PV + 50% PD)
├── evaluate_domain_adaptation.py       # CLI đánh giá hồi cứu V2, Paired Bootstrap & Robustness
├── CaiDat_Windows.bat                  # Tạo .venv & cài gói PyTorch CPU trên Windows
├── KhoiDong_Windows.bat                # Khởi động Streamlit tại 127.0.0.1:8501
├── requirements.txt / requirements-lock.txt
├── .gitignore                          # Loại trừ ảnh thô, checkpoint .pt, ảnh lá & cache
├── .streamlit/config.toml              # Giao diện xanh rừng cây sáng (PlantCare AI)
├── app_pages/                          # 4 trang: overview, predict_disease, data_analysis, model_evaluation
├── src/                                # Core dữ liệu, mô hình, huấn luyện, DA V2, suy luận, Grad-CAM, UI
├── scripts/                            # download_dataset.py, prepare_dataset.py, download_plantdoc.py, audit_and_evaluate_plantdoc.py, ...
├── tests/                              # 78 bài test tự động pytest & AppTest (0 failed, 0 warnings)
├── data/manifests/                     # Ánh xạ lớp & manifest chia tập cố định (không chứa pixel ảnh)
├── outputs/                            # Lịch sử V1/V2, báo cáo đánh giá, kiểm toán nhất quán & 29 biểu đồ thuần số
├── assets/
│   ├── plantcare_logo.svg              # Biểu trưng SVG lá cây gốc
│   └── screenshots/                    # 7 ảnh chụp màn hình tổng hợp công khai (= 36 PNG công khai)
└── docs/                               # Tài liệu kỹ thuật, ARTIFACTS_AND_LICENSES.md & PUBLICATION_MANIFEST.json
```

---

## 8. Cài đặt và Khởi chạy nhanh

```powershell
# Cách 1: Dùng script tiện ích trên Windows (Python 3.12 + PyTorch CPU)
.\CaiDat_Windows.bat
.\KhoiDong_Windows.bat

# Cách 2: Thủ công bằng PowerShell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

> **Lưu ý về gói công khai không kèm `.pt`:** Theo đánh giá bản quyền thận trọng tại [docs/ARTIFACTS_AND_LICENSES.md](docs/ARTIFACTS_AND_LICENSES.md), các tệp trọng số `.pt` và ảnh gốc được loại khỏi gói công khai. Khi chưa có trọng số cục bộ, gói công khai **không tự ý khởi tạo mô hình chưa huấn luyện để suy luận**; 3 trang phân tích/tổng hợp hoạt động đầy đủ và Trang Nhận diện bệnh hiển thị hướng dẫn tái lập chi tiết.

---

## 9. Tái lập toàn bộ thực nghiệm và Kiểm thử

```powershell
# 1. Tải & kiểm toán PlantVillage (18,160 -> 18,146 ảnh)
.\.venv\Scripts\python.exe scripts/download_dataset.py
.\.venv\Scripts\python.exe scripts/prepare_dataset.py

# 2. Huấn luyện & đánh giá V1 + Custom CNN trên CPU
.\.venv\Scripts\python.exe train.py --model mobilenet_v3_small --stage frozen
.\.venv\Scripts\python.exe train.py --model mobilenet_v3_small --stage finetune
.\.venv\Scripts\python.exe train.py --model custom_cnn
.\.venv\Scripts\python.exe evaluate.py

# 3. Tải, kiểm toán PlantDoc & đánh giá baseline V1
.\.venv\Scripts\python.exe scripts/download_plantdoc.py
.\.venv\Scripts\python.exe scripts/audit_and_evaluate_plantdoc.py

# 4. Tái lập V2 bằng chế độ --reproduction-mode (cách ly tại outputs/reproductions/ và models/reproductions/,
# xác thực kiến trúc + ánh xạ lớp + chuẩn hóa + SHA-256 checkpoint V1 cục bộ mà không ghi đè số liệu gốc)
.\.venv\Scripts\python.exe train_domain_adaptation.py --reproduction-mode --reproduction-run-id local_v2 --parent-v1-checkpoint models/mobilenet_v3_small_best.pt --v1-selection-json outputs/training/model_selection.json
.\.venv\Scripts\python.exe evaluate_domain_adaptation.py --reproduction-mode --reproduction-run-id local_v2 --parent-v1-checkpoint models/mobilenet_v3_small_best.pt --v1-selection-json outputs/training/model_selection.json

# 5. Nạp trọng số vừa tái lập vào giao diện hoặc chạy suy luận CLI
$env:PLANTCARE_MODEL_CHECKPOINT="models\reproductions\local_v2\mobilenet_v3_small_v2_reproduced_best.pt"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
.\.venv\Scripts\python.exe predict.py --image path\to\tomato_leaf.jpg --checkpoint models\reproductions\local_v2\mobilenet_v3_small_v2_reproduced_best.pt --gradcam

# 6. Chạy toàn bộ bộ kiểm thử tự động (78 bài test)
.\.venv\Scripts\python.exe -m pytest -v
```

> **Lưu ý về tính tái lập:** Các lệnh mặc định không gắn `--reproduction-mode` bảo vệ chặt bộ thí nghiệm công bố gốc bằng mã băm cứng `EXPECTED_V1_SHA256` / `EXPECTED_CUSTOM_CNN_SHA256`. Khi tự tái lập trên máy khác bằng `--reproduction-mode`, trọng số tạo mới có thể khác SHA-256 và chênh lệch nhẹ về chỉ số so với kết quả công bố gốc (không bảo đảm tái lập giống hệt từng bit).

---

## 10. Hạn chế còn lại và Công bố minh bạch

- **Chưa kiểm chứng thực địa độc lập & tập ngoại lai còn nhỏ:** PlantDoc Test chỉ có `68` ảnh trên `8` lớp (`0` ảnh `Target Spot`, `0` ảnh `Spider Mites` trong Test), đồng thời nhãn ảnh thu thập từ web có mức độ bất định nhất định. Do đó `50.00%` PlantDoc Test và `96.73%` PlantVillage Test là benchmark hồi cứu, chưa bảo chứng độ chính xác trên ảnh nông trại mới ngoài thực tế.
- **Không có bộ phát hiện ngoài phân bố (OOD Rejection):** Cả `V1` lẫn `V2` đều dùng Softmax tập đóng `10` lớp; **`Điểm dự đoán của mô hình` không phải xác suất bệnh học được hiệu chuẩn** và điểm cao không bảo chứng dự đoán đúng.
- **Giới hạn của Grad-CAM:** Bản đồ nhiệt tại `backbone.features.12` chỉ minh họa vùng ảnh tác động lên logit đầu ra, không phải mặt nạ phân vùng tổn thương hay bằng chứng nhân-quả bệnh học.
- **Rò rỉ tồn dư dữ liệu gốc:** `20.73%` ảnh PlantVillage thiếu metadata lá vật lý và `149` cặp gần giống (`pHash ≤ 6`) nằm chéo tập được báo cáo minh bạch.
- **Công bố AI hỗ trợ phát triển:** Mã nguồn mô-đun, kiểm thử tự động và tài liệu trong dự án có sử dụng trợ lý lập trình AI hỗ trợ dưới sự định hướng, rà soát và kiểm chứng thực nghiệm trực tiếp của tác giả.

---

## 11. Nguồn dữ liệu, Tài liệu tham khảo và Tác giả

- **PlantVillage Dataset:** Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using deep learning for image-based plant disease detection*. Frontiers in Plant Science, 7, 1419. DOI: `10.3389/fpls.2016.01419`. Kho mã nguồn: [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset).
- **PlantDoc Dataset (`CC-BY-4.0`):** Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). *PlantDoc: A Dataset for Visual Plant Disease Detection*. ACM India CoDS-COMAD 2020. DOI: `10.1145/3371158.3371196`. Kho mã nguồn: [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset).
- **Tài liệu triệu chứng tham khảo:** University of Minnesota Extension (*Tomato diseases and disorders*), Cornell University (*Vegetable MD Online — Tomato*), UF/IFAS Extension (*Tomato Leaf Diseases*).
- **Tác giả:** Mai Thi Dung — GitHub: [@MaiThiDungITDT65](https://github.com/MaiThiDungITDT65) — Kho lưu trữ: [https://github.com/MaiThiDungITDT65/ai-plant-disease-detection](https://github.com/MaiThiDungITDT65/ai-plant-disease-detection) (Tháng 12/2026).
