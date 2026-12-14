# Đánh giá Bản quyền, Giấy phép và Quyền phân phối Artifact (`ARTIFACTS_AND_LICENSES`)

Tài liệu này rà soát điều khoản, nguồn gốc, nghĩa vụ ghi công (attribution) và phạm vi phân phối công khai cho toàn bộ **10 nhóm thành phần** trong dự án **AI Plant Disease Detection — PlantCare AI**.

> **Chính sách giấy phép thận trọng:** Dự án **không** áp dụng một tệp `LICENSE` bao trùm toàn bộ kho mã nguồn lên dữ liệu ảnh gốc bên thứ ba, ảnh dẫn xuất hoặc tệp trọng số mô hình đã huấn luyện. Mọi tài nguyên chưa có bảo chứng tái phân phối độc lập được giữ nguyên cục bộ và loại trừ khỏi gói công khai / ZIP review.

---

## Tổng quan 10 nhóm thành phần đã phân tách

| # | Nhóm thành phần | Nguồn / Commit | Điều khoản / Giấy phép ghi nhận | Nghĩa vụ ghi công & thông báo chỉnh sửa | Trạng thái trong gói công khai & ZIP | Rủi ro / Điều chưa xác quyết |
|---|---|---|---|---|---|---|
| 1 | **Mã nguồn dự án gốc** (`app.py`, `app_pages/`, `src/`, `scripts/`, `tests/`, `train*.py`, `evaluate*.py`, `predict.py`, `*.bat`, `docs/*.md`, `README.md`, `assets/plantcare_logo.svg`) | Tác giả Mai Thi Dung (có hỗ trợ phát triển bằng AI, công bố minh bạch) | Tài sản mã nguồn gốc của tác giả; chưa gắn blanket license phủ lên tài nguyên bên thứ ba | Giữ thông tin tác giả, trích dẫn nguồn dữ liệu và công bố AI hỗ trợ | **BAO GỒM** | Cần chọn giấy phép mã nguồn riêng cho code gốc nếu phát hành thư viện về sau |
| 2 | **Ảnh gốc PlantVillage** (`data/raw/color/`, `18,160` ảnh cà chua RGB) | [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset) (`7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`) | Khai báo `CC BY-SA 3.0` trong `README_HF.md` nhưng **thiếu tệp `LICENSE` ở thư mục gốc repo GitHub** | Bắt buộc trích dẫn Mohanty et al. (2016) | **LOẠI TRỪ** (giữ cục bộ qua `.gitignore`, không xóa) | Tránh tái phân phối ảnh thô khi thiếu `LICENSE` gốc chuẩn hóa |
| 3 | **Ảnh gốc PlantDoc** (`data/external/plantdoc/` và cache `plantdoc_cache_1024/`, `746` ảnh cà chua) | [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset) (`5467f6012d78d1c446145d5f582da6096f852ae8`) | Kho repo gắn `CC-BY-4.0` (`LICENSE.txt`, SHA-256 `95df2e95...`) | Bắt buộc ghi công Singh et al. (2020) và ghi chú chuẩn hóa 20 tên tệp NTFS + thu gọn cache 1024 px trên tập Train/Val | **LOẠI TRỪ** (giữ cục bộ qua `.gitignore`, không xóa) | **Lưu ý pháp lý quan trọng:** Dù repo PlantDoc gắn `CC-BY-4.0`, các ảnh thu thập từ internet bên trong có thể mang bản quyền riêng của từng nhiếp ảnh gia/website nguồn; không tự mặc định mọi ảnh lẻ đều được phép tái phân phối |
| 4 | **Hình ảnh & ảnh chụp màn hình dẫn xuất từ PlantVillage** (`outputs/gradcam/gradcam_*.png`, `sample_grid.png`, `augmentation_examples.png`, `near_duplicate_candidates.png`, `misclassification_examples.png`, `prediction.png`, `gradcam.png`, `prediction_v2.png`, `gradcam_v2.png`, `prediction_v1_vs_v2.png`) | Dẫn xuất trực tiếp từ ảnh lá PlantVillage (hoặc giao diện hiển thị ảnh lá thực tế) | Kế thừa điều khoản `CC BY-SA 3.0` từ ảnh nguồn | Ghi công Mohanty et al. (2016) khi trình bày nội bộ | **GIỮ CỤC BỘ (LOẠI KHỎI ZIP/GIT)** | Tuân thủ chính sách bảo thủ: không đưa ảnh chứa pixel lá gốc vào gói công khai |
| 5 | **Hình ảnh dẫn xuất từ PlantDoc** (`outputs/plots/v2_augmentation_examples.png`, `outputs/gradcam/v1_vs_v2_gradcam_comparison.png`, ảnh kiểm thử PlantDoc cục bộ) | Dẫn xuất trực tiếp từ ảnh lá PlantDoc | Kế thừa rủi ro bản quyền ảnh web nguồn và nghĩa vụ `CC-BY-4.0` | Ghi công Singh et al. (2020) và nêu rõ phép biến đổi tăng cường / Grad-CAM đã thực hiện | **GIỮ CỤC BỘ (LOẠI KHỎI ZIP/GIT)** | Không tái phân phối ảnh dẫn xuất từ ảnh web nguồn chưa kiểm chứng bản quyền từng ảnh |
| 6 | **Trọng số Pretrained ImageNet** (`MobileNet_V3_Small_Weights.IMAGENET1K_V1`) | `torchvision.models` (huấn luyện trên ImageNet-1K) | Mã nguồn `torchvision` theo BSD-3-Clause, nhưng ImageNet-1K có điều khoản sử dụng nghiên cứu/phi thương mại riêng | Trích dẫn PyTorch / TorchVision và ImageNet | **LOẠI TRỪ** (nằm trong cache cục bộ, tự tải khi tái lập) | Quyền tái phân phối trọng số ImageNet phái sinh chưa đủ bảo chứng mở hoàn toàn |
| 7 | **Checkpoint Custom CNN** (`models/custom_cnn_best.pt`, `1.5077 MB`) | Huấn luyện từ đầu bởi tác giả trên PlantVillage Train | Trọng số huấn luyện trên PlantVillage (`CC BY-SA 3.0` thiếu `LICENSE` gốc repo) | Ghi rõ nguồn PlantVillage và giữ nguyên SHA-256 cục bộ | **GIỮ CỤC BỘ (LOẠI KHỎI ZIP/GIT)** | Chưa xác lập rõ nghĩa vụ ShareAlike trên tệp `.pt` phái sinh; cung cấp lệnh tái lập đầy đủ |
| 8 | **Checkpoint MobileNetV3-Small V1** (`models/mobilenet_v3_small_best.pt`, `5.9544 MB`) | Tinh chỉnh bởi tác giả từ `IMAGENET1K_V1` trên PlantVillage Train | Kế thừa cả ImageNet-1K lẫn PlantVillage (`CC BY-SA 3.0`) | Giữ nguyên SHA-256 cục bộ và công bố quy trình tái lập | **GIỮ CỤC BỘ (LOẠI KHỎI ZIP/GIT)** | Không đóng gói `.pt` vào ZIP công khai để tránh rủi ro điều khoản ImageNet + ShareAlike |
| 9 | **Checkpoint MobileNetV3-Small V2** (`models/mobilenet_v3_small_v2_best.pt`, `5.9652 MB`) | Tinh chỉnh hỗn hợp từ V1 trên 50% PlantVillage Train + 50% PlantDoc Train | Kế thừa cả ImageNet-1K, PlantVillage (`CC BY-SA 3.0`) và PlantDoc (`CC-BY-4.0`) | Ghi nhận cả 3 nguồn dữ liệu nền và cung cấp lệnh tái lập | **GIỮ CỤC BỘ (LOẠI KHỎI ZIP/GIT)** | Không đóng gói `.pt` vào ZIP công khai; giữ nguyên bản cục bộ trên máy phát triển |
| 10 | **Artifact thực nghiệm tổng hợp & 7 ảnh chụp giao diện tổng hợp** (`data/manifests/*`, `data/*provenance*.json`, `outputs/**/*.csv|json`, `29` biểu đồ thuần số trong `outputs/plots/`, `7` ảnh không chứa ảnh lá trong `assets/screenshots/` = tổng `36` PNG) | Sinh bởi pipeline kiểm toán, huấn luyện, đối chiếu của tác giả | Tài liệu, bảng số liệu tổng hợp và ảnh UI tổng hợp (không chứa pixel ảnh lá gốc hay đường dẫn cá nhân) | Ghi nhận nguồn số liệu PlantVillage & PlantDoc | **BAO GỒM** | Kiểm tra tự động xác nhận 0 ảnh gốc, 0 thông tin riêng tư, 0 secret |

---

## Danh mục mã băm SHA-256 cục bộ được giữ nguyên (không xóa)

1. `models/custom_cnn_best.pt` — `1b55ec1e745bc9e764fb27bf36947a6c8ae8b51f175063d55063f7847b350127` (`1,580,981` bytes / `1.5077 MB`)
2. `models/mobilenet_v3_small_best.pt` (V1) — `038a59c326667e0387ae8fbbf857550d8611c1a4129abca41909990d8b097af5` (`6,243,685` bytes / `5.9544 MB`)
3. `models/mobilenet_v3_small_v2_best.pt` (V2) — `f4de054068c9979e32e9fe720318ee1a488763f0cfd137d4e74d2409b3e0363c` (`6,254,995` bytes / `5.9652 MB`)

---

## Trải nghiệm gói công khai & Cách tái lập cục bộ đầy đủ

- Khi chạy từ gói công khai (không có `data/raw/`, `data/external/` và `models/*.pt`):
  - **Trang 1 (Tổng quan)**, **Trang 3 (Phân tích dữ liệu — gồm cả PlantVillage lẫn PlantDoc)** và **Trang 4 (Đánh giá mô hình — gồm Tab A–G)** hoạt động đầy đủ từ các tệp tổng hợp.
  - **Trang 2 (Nhận diện bệnh)** phát hiện chính xác việc thiếu trọng số, **không tự ý khởi tạo mô hình chưa huấn luyện** và hiển thị rõ hướng dẫn tái lập bên dưới.

```powershell
# 1. Tải và kiểm toán tập PlantVillage (18,160 -> 18,146 ảnh)
.\.venv\Scripts\python.exe scripts/download_dataset.py
.\.venv\Scripts\python.exe scripts/prepare_dataset.py

# 2. Huấn luyện các mô hình V1 trên CPU
.\.venv\Scripts\python.exe train.py --model mobilenet_v3_small --stage frozen
.\.venv\Scripts\python.exe train.py --model mobilenet_v3_small --stage finetune
.\.venv\Scripts\python.exe train.py --model custom_cnn
.\.venv\Scripts\python.exe evaluate.py

# 3. Tải, kiểm toán tập ngoài PlantDoc và đánh giá baseline V1
.\.venv\Scripts\python.exe scripts/download_plantdoc.py
.\.venv\Scripts\python.exe scripts/audit_and_evaluate_plantdoc.py

# 4. Huấn luyện thích nghi miền V2 và đánh giá đối chiếu ở chế độ tái lập cách ly (--reproduction-mode)
# (Không ghi đè outputs/domain_adaptation/ hay giả lập trọng số gốc; xem thêm docs/DOMAIN_ADAPTATION.md)
.\.venv\Scripts\python.exe train_domain_adaptation.py --reproduction-mode --reproduction-run-id local_v2 --parent-v1-checkpoint models/mobilenet_v3_small_best.pt --v1-selection-json outputs/training/model_selection.json
.\.venv\Scripts\python.exe evaluate_domain_adaptation.py --reproduction-mode --reproduction-run-id local_v2 --parent-v1-checkpoint models/mobilenet_v3_small_best.pt --v1-selection-json outputs/training/model_selection.json

# 5. Khởi động ứng dụng Streamlit với trọng số tái lập cục bộ
$env:PLANTCARE_MODEL_CHECKPOINT="models\reproductions\local_v2\mobilenet_v3_small_v2_reproduced_best.pt"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

---

## Trích dẫn bắt buộc cho hai bộ dữ liệu nguồn

### PlantVillage (Mohanty et al., 2016)
```bibtex
@article{Mohanty_Hughes_Salathe_2016,
    title   = {Using deep learning for image-based plant disease detection},
    volume  = {7},
    DOI     = {10.3389/fpls.2016.01419},
    journal = {Frontiers in Plant Science},
    author  = {Mohanty, Sharada P. and Hughes, David P. and Salathé, Marcel},
    year    = {2016},
    month   = {Sep}
}
```

### PlantDoc (Singh et al., 2020 — CC BY 4.0)
```bibtex
@inproceedings{Singh_2020_PlantDoc,
    title     = {PlantDoc: A Dataset for Visual Plant Disease Detection},
    author    = {Singh, Davinder and Jain, Naman and Jain, Pranjali and Kayal, Pratik and Kumawat, Sudhakar and Batra, Nipun},
    booktitle = {Proceedings of the 7th ACM IKDD CoDS and 25th COMAD (CoDS COMAD 2020)},
    year      = {2020},
    doi       = {10.1145/3371158.3371196}
}
```
