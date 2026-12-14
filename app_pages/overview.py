"""Trang 1 — Tổng quan hệ thống PlantCare AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.artifact_loader import (
    cached_class_mapping,
    cached_dataset_statistics,
    cached_deployment_selection,
    cached_evaluation_summary,
    cached_inference_benchmark,
    cached_model_selection,
    cached_v2_evaluation_summary,
    cached_v2_inference_benchmark,
)
from src.ui_components import render_educational_disclaimer

st.markdown(
    """
    <div class="plantcare-hero">
        <h1>PlantCare AI</h1>
        <p><strong>Hệ thống nhận diện bệnh trên lá cà chua bằng học sâu và AI giải thích được</strong></p>
        <p>
            Nguyên mẫu phân loại ảnh lá cà chua theo 10 nhóm PlantVillage, kết hợp quy trình kiểm toán dữ liệu
            chống rò rỉ, huấn luyện hai giai đoạn trên CPU và trực quan hóa vùng ảnh hưởng bằng Grad-CAM.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

render_educational_disclaimer()

eval_summary = cached_evaluation_summary()
model_selection = cached_model_selection()
dataset_stats = cached_dataset_statistics()
benchmark = cached_inference_benchmark()
class_mapping = cached_class_mapping()
deployment_selection = cached_deployment_selection()
v2_eval_summary = cached_v2_evaluation_summary()
v2_bench = cached_v2_inference_benchmark()

if eval_summary is None or model_selection is None or dataset_stats is None:
    st.error(
        "Chưa tìm thấy đầy đủ các tệp kết quả tổng hợp (`evaluation_summary.json`, "
        "`model_selection.json`, `dataset_statistics.json`).",
        icon=":material/error:",
    )
    st.stop()

sel_test = eval_summary.get("selected_model_test_metrics", {})
sel_val_acc = float(model_selection.get("validation_accuracy", 0.0)) * 100.0
sel_val_f1 = float(model_selection.get("best_val_macro_f1", 0.0)) * 100.0
test_acc = float(sel_test.get("accuracy", 0.0)) * 100.0
test_f1 = float(sel_test.get("macro_f1", 0.0)) * 100.0

clean_total = int(dataset_stats.get("clean_retained_images", 0))
orig_total = int(dataset_stats.get("original_total_images", 0))
num_classes = int(dataset_stats.get("num_classes", 10))

mobilenet_row = next(
    (
        row
        for row in eval_summary.get("model_comparison", [])
        if row.get("model_id") == model_selection.get("selected_architecture")
    ),
    {},
)
ckpt_mb = float(mobilenet_row.get("checkpoint_size_mb", 0.0))
total_params = int(mobilenet_row.get("total_params", 0))

mn_bench = (benchmark or {}).get("mobilenet_v3_small", {})
e2e_cls_ms = float(mn_bench.get("end_to_end_classification_bs1", {}).get("mean_ms", 0.0))
e2e_gradcam_ms = float(mn_bench.get("end_to_end_with_gradcam_bs1", {}).get("mean_ms", 0.0))

if deployment_selection and deployment_selection.get("v2_accepted") and v2_eval_summary is not None:
    st.subheader("Mô hình triển khai mặc định: MobileNetV3-Small V2 (Domain Adaptation)")
    v2_comp = v2_eval_summary.get("comparison_table", [])
    v2_pv = next((r for r in v2_comp if "PlantVillage" in r["domain"] and r["model_version"] == "V2"), {})
    v2_pd = next((r for r in v2_comp if "PlantDoc" in r["domain"] and r["model_version"] == "V2"), {})
    v1_pd = next((r for r in v2_comp if "PlantDoc" in r["domain"] and r["model_version"] == "V1"), {})
    v2_val_sum = deployment_selection.get("v2_validation_summary", {})
    v2_ib = v2_bench or v2_eval_summary.get("inference_benchmark", {})
    v2_e2e_ms = float(v2_ib.get("end_to_end_classification_bs1", {}).get("mean_ms", 0.0))
    v2_gcam_ms = float(v2_ib.get("end_to_end_with_gradcam_bs1", {}).get("mean_ms", 0.0))
    v2_ckpt_mb = float(v2_ib.get("checkpoint_size_mb", 0.0))

    d1, d2, d3, d4, d5 = st.columns(5)
    d1.metric(
        label="V2 PlantVillage Test (n=2,723)",
        value=f"{float(v2_pv.get('accuracy', 0.0)) * 100.0:.2f}%",
        help="Đối chiếu hồi cứu trên tập kiểm thử phòng thí nghiệm PlantVillage (10 lớp).",
    )
    d1.caption(f"PV Macro F1: {float(v2_pv.get('macro_f1_supported', 0.0)) * 100.0:.2f}%")

    d2.metric(
        label="V2 PlantDoc Test (n=68, 8 lớp)",
        value=f"{float(v2_pd.get('accuracy', 0.0)) * 100.0:.2f}%",
        help="Đối chiếu hồi cứu trên tập ảnh web ngoài phòng thí nghiệm PlantDoc (khuyết Target Spot).",
    )
    d2.caption(f"V1 trên PlantDoc: {float(v1_pd.get('accuracy', 0.0)) * 100.0:.2f}%")

    d3.metric(
        label="V2 PlantDoc Macro F1 (8 lớp)",
        value=f"{float(v2_pd.get('macro_f1_supported', 0.0)) * 100.0:.2f}%",
        help="Tăng từ mức 16.93% của V1; được chọn theo Validation Combined Score S trước khi test.",
    )
    d3.caption(f"PD Val F1: {float(v2_val_sum.get('pd_val_macro_f1', 0.0)) * 100.0:.2f}%")

    d4.metric(
        label="Kích thước V2 (.pt)",
        value=f"{v2_ckpt_mb:.2f} MB",
        help="MobileNetV3-Small tinh chỉnh hỗn hợp từ V1; giữ nguyên đầu ra 10 lớp.",
    )
    d4.caption(f"Suy luận CPU: {v2_e2e_ms:.2f} ms")

    d5.metric(
        label="V2 E2E + Grad-CAM",
        value=f"{v2_gcam_ms:.2f} ms",
        help="Thời gian phân loại 224×224 kèm tạo bản đồ nhiệt Grad-CAM trên Ryzen 7 8845H.",
    )
    d5.caption(f"Best Global Epoch: {int(v2_val_sum.get('best_epoch', 0))}/10")

    st.caption(
        "Lưu ý phạm vi: PlantVillage đo trong phòng thí nghiệm (không phải độ chính xác ảnh thực địa ngoài trời). "
        "PlantDoc Test chỉ gồm 68 ảnh trên 8 lớp (thiếu Target Spot và không có Spider Mites trong Test), "
        "vì vậy kết quả V2 là đối chiếu hồi cứu trên benchmark đóng băng, chưa phải kiểm chứng độc lập hoàn toàn ngoài thực địa."
    )

st.subheader("Mốc đối chứng V1 trên phòng thí nghiệm PlantVillage (n = 2,723 — không phải ảnh thực địa)")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    label="Độ chính xác tập Test",
    value=f"{test_acc:.2f}%",
    help=f"Độ chính xác trên tập kiểm định (Validation): {sel_val_acc:.2f}%.",
)
k1.caption(f"Validation: {sel_val_acc:.2f}%")

k2.metric(
    label="Macro F1 tập Test",
    value=f"{test_f1:.2f}%",
    help=(
        "Mô hình được chọn dựa trên Validation Macro F1 "
        f"({sel_val_f1:.2f}%) trước khi đánh giá tập Test."
    ),
)
k2.caption(f"Val Macro F1 (chọn): {sel_val_f1:.2f}%")

k3.metric(
    label="Ảnh sạch giữ lại",
    value=f"{clean_total:,}",
    help=f"Từ {orig_total:,} ảnh RGB gốc sau khi loại trùng lặp chính xác.",
)
k3.caption(f"{num_classes} lớp lá cà chua")

k4.metric(
    label="Kích thước mô hình",
    value=f"{ckpt_mb:.2f} MB",
    help=f"Tổng số tham số: {total_params:,}.",
)
k4.caption(f"{total_params:,} tham số")

k5.metric(
    label="Độ trễ CPU (BS=1)",
    value=f"{e2e_cls_ms:.2f} ms",
    help="Thời gian giải mã, tiền xử lý và phân loại trên AMD Ryzen 7 8845H (8 luồng).",
)
k5.caption(f"Kèm Grad-CAM: {e2e_gradcam_ms:.2f} ms")

st.divider()

st.subheader("Quy trình xử lý đầu cuối")
workflow_steps = [
    ("1. Dữ liệu", "PlantVillage RGB", "18,160 ảnh cà chua 256×256, giữ nguyên tệp gốc."),
    ("2. Kiểm toán", "Loại trùng & Metadata", "Loại 14 ảnh trùng chính xác; khớp 79.27% metadata lá."),
    ("3. Chia tập", "Theo nhóm (Seed 42)", "8,035 nhóm hợp nhất; 0 rò rỉ chéo tập được chấp nhận."),
    ("4. Huấn luyện", "2 giai đoạn (CPU)", "Đóng băng 5 epoch + tinh chỉnh 10 epoch, Weighted CE."),
    ("5. Chọn & Test", "Validation Macro F1", "Chốt MobileNetV3-Small trên Val trước khi đánh giá Test."),
    ("6. Suy luận", "Kiểm tra an toàn", "Giới hạn 10 MB / 25 MP, EXIF, không lưu ảnh người dùng."),
    ("7. Giải thích", "Grad-CAM thực", "Trích gradient tại backbone.features.12 làm bản đồ nhiệt."),
]
cols = st.columns(len(workflow_steps))
for col, (num, title, desc) in zip(cols, workflow_steps):
    with col:
        st.markdown(
            f"""
            <div class="plantcare-step-card">
                <div class="plantcare-step-num">{num}</div>
                <div class="plantcare-step-title">{title}</div>
                <div class="plantcare-step-desc">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()

left_col, right_col = st.columns([1.05, 1.35], gap="large")

with left_col:
    with st.container(border=True):
        st.subheader("Thông tin mô hình triển khai")
        active_ver = str((deployment_selection or {}).get("selected_deployment_version", "v1")).upper()
        if active_ver == "V2" and v2_eval_summary is not None:
            v2_comp = v2_eval_summary.get("comparison_table", [])
            v2_pv = next((r for r in v2_comp if "PlantVillage" in r["domain"] and r["model_version"] == "V2"), {})
            v2_pd = next((r for r in v2_comp if "PlantDoc" in r["domain"] and r["model_version"] == "V2"), {})
            v2_val_sum = (deployment_selection or {}).get("v2_validation_summary", {})
            st.badge("Mặc định hiện tại: MobileNetV3-Small V2 (Domain Adaptation)", color="green", icon=":material/verified:")
            st.markdown(
                f"""
                - **Phiên bản mặc định:** `MobileNetV3-Small V2` (tinh chỉnh từ `V1` trên hỗn hợp 50% PlantVillage Train + 50% PlantDoc Train kèm tăng cường đa tỷ lệ & nền).
                - **Chọn theo Validation (trước Test):** Đạt ngưỡng sàn gốc (`PV_Val Macro F1 = {float(v2_val_sum.get('pv_val_macro_f1', 0.0)):.4f} ≥ 0.94`) và tăng mạnh `PD_Val Macro F1` lên **`{float(v2_val_sum.get('pd_val_macro_f1', 0.0)):.4f}`** (Combined Score `S = {float(v2_val_sum.get('combined_score_S', 0.0)):.4f}`).
                - **Benchmark hồi cứu V2:** PlantVillage Test (`n=2,723`): Accuracy **`{float(v2_pv.get('accuracy', 0.0))*100:.2f}%`** / Macro F1 **`{float(v2_pv.get('macro_f1_supported', 0.0))*100:.2f}%`**; PlantDoc Test (`n=68`, 8 lớp): Accuracy **`{float(v2_pd.get('accuracy', 0.0))*100:.2f}%`** / Macro F1 **`{float(v2_pd.get('macro_f1_supported', 0.0))*100:.2f}%`**.
                - **V1 vẫn giữ nguyên vẹn:** Checkpoint V1 gốc (`{test_acc:.2f}%` trên PlantVillage Test) vẫn khả dụng để đối chiếu nghiên cứu ở Trang Nhận diện bệnh & Đánh giá mô hình.
                - **Lớp mục tiêu Grad-CAM:** `{model_selection.get('gradcam_target_layer')}` | Thực thi CPU cục bộ.
                """
            )
        else:
            st.markdown(
                f"""
                - **Kiến trúc triển khai:** `MobileNetV3-Small` (`{model_selection.get('selected_architecture')}`)
                - **Học chuyển giao:** Khởi tạo từ trọng số pretrained `ImageNet` (`IMAGENET1K_V1`), kích thước đầu vào `{model_selection.get('input_size', 224)}×{model_selection.get('input_size', 224)} RGB`.
                - **Chiến lược huấn luyện:** Giai đoạn 1 đóng băng backbone trong 5 epoch (giữ nguyên thống kê BatchNorm); Giai đoạn 2 mở khóa 3 khối đặc trưng cuối trong 10 epoch.
                - **Nguyên tắc chọn mô hình:** Chọn **duy nhất theo Validation Macro F1 (`{sel_val_f1:.2f}%`)** tại Stage 2 Epoch {model_selection.get('best_epoch')} (Global Epoch 12) trước khi chạm vào tập kiểm thử.
                - **Môi trường thực thi:** Suy luận cục bộ trên CPU (`torch.inference_mode`, không gọi API bên ngoài).
                - **Lớp mục tiêu Grad-CAM:** `{model_selection.get('gradcam_target_layer')}`.
                """
            )

    with st.container(border=True):
        st.subheader("Giới hạn cần lưu ý")
        st.markdown(
            """
            1. **Phạm vi cây cà chua:** Mô hình chỉ phân loại 10 nhóm lá cà chua đã học.
            2. **Miền ảnh phòng thí nghiệm (Domain Shift):** Các chỉ số `98.13%` (V1) hay `96.73%` (V2) trên PlantVillage chỉ đo trong điều kiện phòng thí nghiệm nền đồng nhất — **không phải độ chính xác kỳ vọng cho ảnh tải từ internet hay chụp ngoài đồng ruộng** (trên PlantDoc Test `n=68`, V1 đạt `30.88%` và V2 đạt `50.00%` accuracy).
            3. **Metadata lá chưa đầy đủ:** 20.73% (3,765 ảnh gốc) không có định danh lá vật lý xác nhận từ nguồn gốc.
            4. **Rủi ro rò rỉ tồn dư:** Dù 0 chồng lấn trên các nhóm đã chấp nhận, vẫn còn 149 cặp tương đồng gần (`pHash ≤ 6`) nằm chéo tập được báo cáo minh bạch.
            5. **Dự đoán tập đóng & OOD:** Hệ thống không có cơ chế phát hiện ảnh ngoài phân bố (OOD); ảnh cây khác hoặc ảnh nhiễu vẫn có thể nhận điểm Softmax cao.
            6. **Ý nghĩa điểm số:** `Điểm dự đoán của mô hình` là đầu ra Softmax thô, không phải xác suất chẩn đoán bệnh lý được hiệu chuẩn và **điểm cao không bảo đảm dự đoán đúng**.
            7. **Vai trò của Grad-CAM:** Bản đồ nhiệt chỉ phản ánh vùng ảnh tác động lên mô hình, không phải mặt nạ phân vùng tổn thương hay chẩn đoán bệnh học nông nghiệp.
            """
        )

with right_col:
    with st.container(border=True):
        st.subheader(f"10 nhóm lá cà chua được hỗ trợ ({num_classes} lớp)")
        if class_mapping and dataset_stats.get("class_distribution"):
            dist_by_idx = {
                int(item["class_index"]): item
                for item in dataset_stats["class_distribution"]
            }
            rows = []
            for rec in sorted(class_mapping, key=lambda r: int(r["class_index"])):
                idx = int(rec["class_index"])
                stats_item = dist_by_idx.get(idx, {})
                rows.append(
                    {
                        "Mã": idx,
                        "Tên hiển thị (Tiếng Việt)": rec["display_label_vi"],
                        "Nhãn chuẩn (Tiếng Anh)": rec["canonical_label_en"],
                        "Ảnh sạch": int(stats_item.get("clean_retained_count", 0)),
                        "Tỷ lệ (%)": round(float(stats_item.get("clean_share_pct", 0.0)), 2),
                    }
                )
            classes_df = pd.DataFrame(rows)
            st.dataframe(
                classes_df,
                hide_index=True,
                width="stretch",
                alt="Bảng 10 nhóm lá cà chua được hỗ trợ kèm số lượng và tỷ lệ ảnh sạch.",
            )
