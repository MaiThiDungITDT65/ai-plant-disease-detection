"""Trang 4 — Đánh giá mô hình trên tập kiểm thử giữ kín (Model Evaluation)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.artifact_loader import (
    cached_calibration_summary,
    cached_class_mapping,
    cached_classification_report,
    cached_confusion_matrix,
    cached_deployment_selection,
    cached_error_analysis,
    cached_evaluation_summary,
    cached_exploratory_pilot,
    cached_inference_benchmark,
    cached_model_comparison_test,
    cached_model_selection,
    cached_test_predictions,
    cached_training_history,
    cached_v1_plantdoc_classification_report,
    cached_v1_plantdoc_test_metrics,
    cached_v1_validation_baseline,
    cached_v1_vs_v2_comparison,
    cached_v1_vs_v2_overconfidence,
    cached_v1_vs_v2_robustness,
    cached_v2_checkpoint_selection,
    cached_v2_evaluation_summary,
    cached_v2_plantdoc_classification_report,
    cached_v2_plantdoc_confusion_matrix,
    cached_v2_plantdoc_test_metrics,
    cached_v2_temperature_scaling,
    get_optional_plot_path,
)
from src.inference import SCORE_LABEL_VI
from src.ui_components import (
    build_confusion_matrix_chart,
    build_latency_benchmark_chart,
    build_reliability_diagram_chart,
    build_score_distribution_chart,
    build_training_curves_chart,
    render_page_header,
)

render_page_header(
    title="Đánh giá mô hình & Đối chuẩn suy luận",
    subtitle=(
        "So sánh mô hình cơ sở (Majority Baseline), Custom CNN (160×160) và "
        "MobileNetV3-Small (224×224) trên cùng tập kiểm thử 2,723 ảnh."
    ),
    badge_text="Chọn mô hình từ Validation Macro F1",
)

eval_summary = cached_evaluation_summary()
model_selection = cached_model_selection()
comparison_df = cached_model_comparison_test()
class_mapping = cached_class_mapping() or []

if eval_summary is None or model_selection is None or comparison_df is None:
    st.error("Chưa tìm thấy đầy đủ tệp đánh giá (`evaluation_summary.json`, `model_comparison_test.csv`).")
    st.stop()

tab_comp, tab_train, tab_cm, tab_err, tab_cal, tab_bench, tab_gen = st.tabs(
    [
        "A. So sánh mô hình",
        "B. Quá trình huấn luyện",
        "C. Ma trận nhầm lẫn",
        "D. Phân tích lỗi",
        "E. Hiệu chuẩn (Calibration)",
        "F. Hiệu năng CPU",
        "G. Khả năng tổng quát hóa thực tế",
    ]
)

# ---------------------------------------------------------------------------
# Tab A — So sánh mô hình
# ---------------------------------------------------------------------------
with tab_comp:
    sel_val_f1 = float(model_selection.get("best_val_macro_f1", 0.0))
    st.success(
        f"**Mô hình được chọn cho triển khai: `MobileNetV3-Small`** — "
        f"Quyết định chọn được chốt hoàn toàn dựa trên **Validation Macro F1 = {sel_val_f1:.6f}** "
        f"(Stage 2 Epoch {model_selection.get('best_epoch')}, Global Epoch 12) "
        "trước khi mở khóa và đánh giá tập kiểm thử (held-out Test).",
        icon=":material/verified:",
    )

    display_comp = comparison_df.copy()
    display_comp["Chọn triển khai"] = display_comp["model_id"].map(
        lambda m: "Được chọn (Val Macro F1)" if m == model_selection.get("selected_architecture") else "Không"
    )
    rename_cols = {
        "display_name": "Mô hình",
        "input_resolution": "Đầu vào",
        "val_accuracy": "Val Acc",
        "val_macro_f1": "Val Macro F1",
        "test_accuracy": "Test Acc",
        "test_macro_precision": "Test Macro P",
        "test_macro_recall": "Test Macro R",
        "test_macro_f1": "Test Macro F1",
        "test_weighted_f1": "Test Weighted F1",
        "test_top3_accuracy": "Test Top-3 Acc",
        "total_params": "Tham số",
        "checkpoint_size_mb": "Checkpoint (MB)",
        "training_duration_s": "Thời gian train (s)",
        "cpu_e2e_bs1_mean_ms": "CPU E2E (ms)",
    }
    ordered_cols = ["display_name", "Chọn triển khai"] + [
        c for c in rename_cols if c != "display_name" and c in display_comp.columns
    ]
    shown_df = display_comp[ordered_cols].rename(columns=rename_cols)
    st.dataframe(
        shown_df,
        hide_index=True,
        width="stretch",
        alt="Bảng so sánh các chỉ số Validation, Test, kích thước mô hình và độ trễ CPU của ba mô hình.",
    )

    st.caption(
        "Lưu ý phương pháp: Custom CNN dùng ảnh 160×160 huấn luyện từ đầu (391,466 tham số), "
        "trong khi MobileNetV3-Small dùng ảnh 224×224 với trọng số ImageNet-1K và học chuyển giao hai giai đoạn. "
        "Kết quả tốt trên PlantVillage không tự động bảo chứng hiệu năng tương đương ngoài điều kiện đồng ruộng thực tế."
    )

# ---------------------------------------------------------------------------
# Tab B — Quá trình huấn luyện
# ---------------------------------------------------------------------------
with tab_train:
    train_model_label = st.segmented_control(
        label="Chọn mô hình xem đường cong huấn luyện",
        options=["MobileNetV3-Small", "Custom CNN"],
        default="MobileNetV3-Small",
    )
    train_model_id = (
        "mobilenet_v3_small"
        if (train_model_label or "MobileNetV3-Small") == "MobileNetV3-Small"
        else "custom_cnn"
    )
    hist_df = cached_training_history(train_model_id)
    if hist_df is None or hist_df.empty:
        st.warning("Không tìm thấy lịch sử huấn luyện cho mô hình đã chọn.")
    else:
        best_global = 12 if train_model_id == "mobilenet_v3_small" else 15
        transition_ep = 5.5 if train_model_id == "mobilenet_v3_small" else None
        if train_model_id == "mobilenet_v3_small":
            best_rows = hist_df[hist_df["is_best_epoch"].astype(str).str.lower() == "true"]
            if not best_rows.empty:
                best_global = int(best_rows.iloc[-1]["global_epoch"])
        else:
            best_rows = hist_df[hist_df["is_best_epoch"].astype(str).str.lower() == "true"]
            if not best_rows.empty:
                best_global = int(best_rows.iloc[-1]["epoch"])

        st.plotly_chart(
            build_training_curves_chart(
                hist_df,
                model_id=train_model_id,
                best_global_epoch=best_global,
                transition_epoch=transition_ep,
            ),
            width="stretch",
            alt="Biểu đồ đường quá trình huấn luyện gồm Loss, Accuracy, Macro F1 và Learning Rate theo từng epoch.",
        )
        if train_model_id == "mobilenet_v3_small":
            st.caption(
                f"Đường nét đứt tại Epoch 5.5 đánh dấu chuyển tiếp từ Giai đoạn 1 (đóng băng backbone 5 epoch) "
                f"sang Giai đoạn 2 (mở khóa 3 khối cuối 10 epoch). Dấu sao đánh dấu checkpoint tốt nhất tại Global Epoch {best_global}."
            )
        else:
            st.caption(
                f"Custom CNN hoàn thành đầy đủ {len(hist_df)} epoch huấn luyện từ đầu; checkpoint tốt nhất đạt ở Epoch {best_global}."
            )

# ---------------------------------------------------------------------------
# Tab C — Ma trận nhầm lẫn
# ---------------------------------------------------------------------------
with tab_cm:
    cm_ctrl1, cm_ctrl2 = st.columns([1.0, 1.0])
    with cm_ctrl1:
        cm_model_label = st.segmented_control(
            label="Mô hình hiển thị ma trận nhầm lẫn",
            options=["MobileNetV3-Small", "Custom CNN"],
            default="MobileNetV3-Small",
        )
    with cm_ctrl2:
        cm_mode = st.segmented_control(
            label="Định dạng giá trị ma trận",
            options=["Số lượng thực tế", "Chuẩn hóa theo hàng (%)"],
            default="Số lượng thực tế",
        )

    cm_model_id = (
        "mobilenet_v3_small"
        if (cm_model_label or "MobileNetV3-Small") == "MobileNetV3-Small"
        else "custom_cnn"
    )
    cm_df = cached_confusion_matrix(cm_model_id)
    report_df = cached_classification_report(cm_model_id)

    if cm_df is not None:
        st.plotly_chart(
            build_confusion_matrix_chart(
                cm_df,
                class_mapping=class_mapping,
                normalized=(cm_mode == "Chuẩn hóa theo hàng (%)"),
                model_title=cm_model_label or "MobileNetV3-Small",
            ),
            width="stretch",
            alt="Ma trận nhầm lẫn tương tác trên 10 lớp lá cà chua với trục Nhãn thực tế và Nhãn dự đoán.",
        )

    if report_df is not None:
        st.markdown("#### Chỉ số từng lớp (Per-class Classification Report)")
        pretty_rep = report_df[
            [
                "class_index",
                "display_label_vi",
                "canonical_label_en",
                "precision",
                "recall",
                "f1_score",
                "support",
                "predicted_count",
            ]
        ].rename(
            columns={
                "class_index": "Mã",
                "display_label_vi": "Tên tiếng Việt",
                "canonical_label_en": "Tên tiếng Anh",
                "precision": "Precision",
                "recall": "Recall",
                "f1_score": "F1-score",
                "support": "Support",
                "predicted_count": "Số dự đoán",
            }
        )
        for c in ("Precision", "Recall", "F1-score"):
            pretty_rep[c] = pretty_rep[c].astype(float).round(4)
        st.dataframe(
            pretty_rep,
            hide_index=True,
            width="stretch",
            alt="Bảng báo cáo Precision, Recall, F1-score và Support cho từng lớp trên tập kiểm thử.",
        )

# ---------------------------------------------------------------------------
# Tab D — Phân tích lỗi
# ---------------------------------------------------------------------------
with tab_err:
    err_data = cached_error_analysis()
    top_confusions = eval_summary.get("selected_model_top_confusions", [])
    per_class = eval_summary.get("selected_model_per_class", [])

    if err_data is not None:
        total_err = int(err_data.get("total_errors", 0))
        total_test = int(err_data.get("total_test_samples", 0))
        ec1, ec2, ec3 = st.columns(3)
        ec1.metric("Tổng mẫu tập Test", f"{total_test:,}")
        ec2.metric("Dự đoán sai (MobileNetV3-Small)", f"{total_err:,}")
        ec3.metric("Lỗi lớp thiểu số nhất (ToMV)", f"{len(err_data.get('minority_class_errors', []))}")

    weakest = sorted(per_class, key=lambda r: float(r["f1_score"]))[:3]
    if weakest:
        weak_str = ", ".join(
            f"**{r['display_label_vi']}** (F1={float(r['f1_score']):.4f}, Support={int(r['support'])})"
            for r in weakest
        )
        st.markdown(f"**Các lớp có F1 thấp nhất trên tập Test (MobileNetV3-Small):** {weak_str}.")

    if top_confusions:
        st.markdown("#### Các cặp nhầm lẫn phổ biến nhất (MobileNetV3-Small)")
        conf_df = pd.DataFrame(top_confusions[:8])[
            ["true_label_vi", "true_label_en", "pred_label_vi", "pred_label_en", "count"]
        ].rename(
            columns={
                "true_label_vi": "Nhãn thực tế (VI)",
                "true_label_en": "Nhãn thực tế (EN)",
                "pred_label_vi": "Nhãn dự đoán (VI)",
                "pred_label_en": "Nhãn dự đoán (EN)",
                "count": "Số ca nhầm",
            }
        )
        st.dataframe(
            conf_df,
            hide_index=True,
            width="stretch",
            alt="Bảng các cặp lớp hay nhầm lẫn nhất của MobileNetV3-Small trên tập Test.",
        )

    if err_data is not None:
        st.markdown("#### Ví dụ đại diện từ phân tích lỗi xác định (không chọn lọc thiên vị)")
        tab_hi_err, tab_lo_err, tab_hi_ok = st.tabs(
            ["Sai nhưng điểm cao", "Sai với điểm thấp", "Đúng với điểm cao"]
        )
        for sub_tab, key in (
            (tab_hi_err, "incorrect_high_score"),
            (tab_lo_err, "incorrect_low_score"),
            (tab_hi_ok, "correct_high_score"),
        ):
            with sub_tab:
                items = err_data.get(key, [])
                if not items:
                    st.caption("Không có ví dụ trong nhóm này.")
                else:
                    rows = []
                    for item in items:
                        rows.append(
                            {
                                "Mã mẫu": item["sample_id"],
                                "Nhãn thực tế": f"{item['true_label_vi']} ({item['true_label_en']})",
                                "Nhãn dự đoán": f"{item['pred_label_vi']} ({item['pred_label_en']})",
                                SCORE_LABEL_VI: round(float(item["top1_score"]), 4),
                            }
                        )
                    st.dataframe(
                        pd.DataFrame(rows),
                        hide_index=True,
                        width="stretch",
                        alt=f"Bảng ví dụ đại diện cho nhóm {key}.",
                    )
        st.caption(
            "Lưu ý trung thực: Một số ca điểm cao nhưng sai nhãn (ví dụ `PV_TOM_04731`) tương ứng với nhóm metadata "
            "có nhãn nguồn khác nhau trong cùng tiền tố tệp; mô hình không khẳng định nhãn gốc chắc chắn sai."
        )

    misc_plot = get_optional_plot_path("misclassification_examples.png")
    if misc_plot is not None:
        with st.expander("Xem ảnh tổng hợp các ca phân loại nhầm (tài nguyên nội bộ)"):
            st.image(
                str(misc_plot),
                caption="Tổng hợp trực quan một số mẫu kiểm thử dự đoán nhầm (chỉ lưu nội bộ theo CC BY-SA 3.0).",
                width="stretch",
                alt="Lưới các ví dụ dự đoán nhầm kèm điểm số trên tập Test.",
            )

# ---------------------------------------------------------------------------
# Tab E — Calibration
# ---------------------------------------------------------------------------
with tab_cal:
    cal_data = cached_calibration_summary()
    if cal_data is None:
        st.warning("Chưa tìm thấy tệp `calibration_summary.json`.")
    else:
        mn_cal = cal_data.get("mobilenet_v3_small", {})
        cc_cal = cal_data.get("custom_cnn", {})

        cal1, cal2, cal3, cal4 = st.columns(4)
        cal1.metric("MobileNet ECE (15 bins)", f"{float(mn_cal.get('ece', 0.0)):.6f}")
        cal2.metric("MobileNet NLL (Test)", f"{float(mn_cal.get('unweighted_nll', 0.0)):.6f}")
        cal3.metric("Custom CNN ECE (15 bins)", f"{float(cc_cal.get('ece', 0.0)):.6f}")
        cal4.metric("Custom CNN NLL (Test)", f"{float(cc_cal.get('unweighted_nll', 0.0)):.6f}")

        st.markdown(
            f"- **Điểm trung bình khi dự đoán ĐÚNG (MobileNetV3-Small):** `{float(mn_cal.get('mean_top1_score_correct', 0.0)):.4f}` "
            f"| **Khi dự đoán SAI:** `{float(mn_cal.get('mean_top1_score_incorrect', 0.0)):.4f}`.\n"
            f"- **Điểm trung bình khi dự đoán ĐÚNG (Custom CNN):** `{float(cc_cal.get('mean_top1_score_correct', 0.0)):.4f}` "
            f"| **Khi dự đoán SAI:** `{float(cc_cal.get('mean_top1_score_incorrect', 0.0)):.4f}`."
        )

        st.plotly_chart(
            build_reliability_diagram_chart(cal_data),
            width="stretch",
            alt="Biểu đồ độ tin cậy so sánh điểm Softmax dự đoán với độ chính xác thực tế qua 15 khoảng.",
        )

        preds_df = cached_test_predictions("mobilenet_v3_small")
        if preds_df is not None:
            st.plotly_chart(
                build_score_distribution_chart(preds_df, "MobileNetV3-Small"),
                width="stretch",
                alt="Biểu đồ phân bố điểm dự đoán Top-1 tách biệt giữa nhóm dự đoán đúng và dự đoán sai.",
            )

        st.info(
            "Không thực hiện hiệu chuẩn hậu kỳ (temperature scaling) trên tập Test. "
            f"`{SCORE_LABEL_VI}` cao không đảm bảo dự đoán luôn đúng, đặc biệt với ảnh ngoài phân bố PlantVillage.",
            icon=":material/info:",
        )

# ---------------------------------------------------------------------------
# Tab F — Hiệu năng CPU
# ---------------------------------------------------------------------------
with tab_bench:
    bench_data = cached_inference_benchmark()
    if bench_data is None:
        st.warning("Chưa tìm thấy tệp `inference_benchmark.json`.")
    else:
        st.markdown(
            f"**Cấu hình đo kiểm:** Thiết bị `{str(bench_data.get('device', 'cpu')).upper()}`, "
            f"**{int(bench_data.get('cpu_threads', 8))} luồng PyTorch** trên CPU **AMD Ryzen 7 8845H**. "
            "Thời gian nạp checkpoint nguội (cold load): "
            f"MobileNetV3-Small **{float(bench_data['cold_checkpoint_load_ms']['mobilenet_v3_small']):.2f} ms** | "
            f"Custom CNN **{float(bench_data['cold_checkpoint_load_ms']['custom_cnn']):.2f} ms**."
        )

        st.plotly_chart(
            build_latency_benchmark_chart(bench_data),
            width="stretch",
            alt="Biểu đồ cột ngang so sánh độ trễ suy luận CPU trung bình cho batch size 1.",
        )

        mn = bench_data.get("mobilenet_v3_small", {})
        cc = bench_data.get("custom_cnn", {})
        bench_rows = []
        specs = [
            ("MobileNetV3-Small", "Decode & tiền xử lý (BS=1)", mn.get("decode_preprocess_bs1", {})),
            ("MobileNetV3-Small", "Model Forward (BS=1)", mn.get("model_forward_bs1", {})),
            ("MobileNetV3-Small", "Phân loại End-to-End (BS=1)", mn.get("end_to_end_classification_bs1", {})),
            ("MobileNetV3-Small", "Chỉ Grad-CAM (BS=1)", mn.get("gradcam_explain_only_bs1", {})),
            ("MobileNetV3-Small", "End-to-End + Grad-CAM (BS=1)", mn.get("end_to_end_with_gradcam_bs1", {})),
            ("MobileNetV3-Small", "Batch Forward (BS=32)", mn.get("model_forward_bs32", {})),
            ("Custom CNN", "Model Forward (BS=1)", cc.get("model_forward_bs1", {})),
            ("Custom CNN", "Phân loại End-to-End (BS=1)", cc.get("end_to_end_classification_bs1", {})),
            ("Custom CNN", "Batch Forward (BS=32)", cc.get("model_forward_bs32", {})),
        ]
        for model_name, stage_name, metrics in specs:
            if not metrics:
                continue
            bench_rows.append(
                {
                    "Mô hình": model_name,
                    "Công đoạn": stage_name,
                    "Batch Size": int(metrics.get("batch_size", 1)),
                    "Số lần đo": int(metrics.get("iterations", 0)),
                    "Mean (ms)": round(float(metrics.get("mean_ms", 0.0)), 3),
                    "Median (ms)": round(float(metrics.get("median_ms", 0.0)), 3),
                    "P95 (ms)": round(float(metrics.get("p95_ms", 0.0)), 3),
                    "Throughput (img/s)": round(float(metrics.get("throughput_img_per_s", 0.0)), 2),
                }
            )
        st.dataframe(
            pd.DataFrame(bench_rows),
            hide_index=True,
            width="stretch",
            alt="Bảng đối chuẩn độ trễ và thông lượng suy luận CPU chi tiết trên batch size 1 và 32.",
        )
        st.caption(
            "Lưu ý: Các giá trị đối chuẩn trên đo trực tiếp pipeline PyTorch backend trong điều kiện warm-up, "
            "không bao gồm chi phí truyền tải HTTP và kết xuất giao diện trình duyệt của Streamlit."
        )

# ---------------------------------------------------------------------------
# Tab G — Khả năng tổng quát hóa thực tế (V1 vs V2 Cross-Domain Audit)
# ---------------------------------------------------------------------------
with tab_gen:
    dep_sel = cached_deployment_selection()
    v2_eval_sum = cached_v2_evaluation_summary()
    v1_v2_df = cached_v1_vs_v2_comparison()
    v2_pd_cm = cached_v2_plantdoc_confusion_matrix()
    rob_comp = cached_v1_vs_v2_robustness()
    oc_comp = cached_v1_vs_v2_overconfidence()
    temp_cal = cached_v2_temperature_scaling()
    pilot_data = cached_exploratory_pilot()

    if dep_sel is None or v2_eval_sum is None or v1_v2_df is None:
        st.info("Chưa có dữ liệu tổng quát hóa thực tế V2 (`outputs/domain_adaptation/`).")
    else:
        import plotly.graph_objects as go

        if dep_sel.get("v2_accepted"):
            v2_val = dep_sel.get("v2_validation_summary", {})
            st.success(
                f"**Quyết định triển khai (chốt từ Validation trước khi đánh giá Test): Chọn `V2`** — "
                f"Đạt sàn gốc `PV_Val Macro F1 = {float(v2_val.get('pv_val_macro_f1', 0.0)):.4f} ≥ 0.94`, "
                f"tăng `PD_Val Macro F1` từ `0.1606` lên **`{float(v2_val.get('pd_val_macro_f1', 0.0)):.4f}`** "
                f"và tăng Combined Score `S` từ `0.5652` lên **`{float(v2_val.get('combined_score_S', 0.0)):.4f}`**.",
                icon=":material/verified:",
            )
        else:
            st.warning(
                f"**Giữ `V1` làm mặc định:** {dep_sel.get('rationale', '')}",
                icon=":material/info:",
            )

        st.markdown(
            """
            **Phân tách rõ 3 nguồn bằng chứng thực nghiệm:**
            1. **Tập PlantVillage phòng thí nghiệm (`n = 2,723`, 10 lớp):** Ảnh lá tách rời nền đồng nhất — không đại diện cho ảnh tải từ internet hoặc chụp ngoài đồng ruộng.
            2. **Tập PlantDoc web thực địa (`n = 68` Test / `534` Train / `134` Val, 8 lớp có ground-truth trong Test):** Thiếu hoàn toàn `Target Spot`, không có `Spider Mites` trong tập Test (`1` Train, `1` Val), đầu ra giữ nguyên đủ 10 lớp không che. *Lưu ý:* do tập Test đã được quan sát ở Phase 6.5A, các chỉ số V2 là **đối chiếu hồi cứu trên benchmark cố định**, không phải tập ngoài hoàn toàn chưa từng quan sát.
            3. **Thử nghiệm thăm dò 8 ảnh từ internet của người dùng (Exploratory Pilot):** `3 / 8` đúng (`37.50%`) với V1 (`5 / 5` ca sai có điểm `> 95%`, TB nhóm sai `98.74%`). Chỉ là quan sát thăm dò, không dùng làm benchmark chính thức hay chọn checkpoint.
            """
        )

        st.markdown("#### 1. So sánh hồi cứu V1 vs V2 trên cả hai miền dữ liệu")
        shown_v1v2 = v1_v2_df.rename(
            columns={
                "domain": "Tập kiểm thử",
                "model_version": "Phiên bản",
                "accuracy": "Accuracy",
                "macro_f1_supported": "Macro F1 (lớp có GT)",
                "macro_f1_all10": "Macro F1 (10 lớp)",
                "top3_accuracy": "Top-3 Acc",
                "ece_15_bins": "ECE (15 bins)",
                "nll": "NLL",
                "correct_count": "Đúng",
                "incorrect_count": "Sai",
            }
        )
        st.dataframe(
            shown_v1v2,
            hide_index=True,
            width="stretch",
            alt="Bảng so sánh chỉ số hồi cứu giữa MobileNetV3-Small V1 và V2 trên PlantVillage Test và PlantDoc Test.",
        )

        paired_pd = v2_eval_sum.get("paired_analysis", {}).get("plantdoc_test", {})
        if paired_pd:
            pc1, pc2, pc3, pc4 = st.columns(4)
            pc1.metric("PlantDoc Đúng (V1 → V2)", f"{paired_pd.get('both_correct', 0) + paired_pd.get('v1_wrong_v2_right', 0)}/68")
            pc2.metric("V1 sai → V2 sửa đúng", f"+{paired_pd.get('v1_wrong_v2_right', 0)} ảnh")
            pc3.metric("V1 đúng → V2 sai", f"-{paired_pd.get('v1_right_v2_wrong', 0)} ảnh")
            ci_diff = paired_pd.get("bootstrap_95ci_diff", [0.0, 0.0])
            pc4.metric("Chênh lệch Accuracy (95% CI)", f"{paired_pd.get('accuracy_diff_v2_minus_v1', 0.0)*100:+.2f}%")
            pc4.caption(f"Bootstrap 95% CI: [{ci_diff[0]*100:+.1f}%, {ci_diff[1]*100:+.1f}%]")

        # Grouped bar chart across PlantVillage & PlantDoc
        pd_rows = v1_v2_df[v1_v2_df["domain"].str.contains("PlantDoc")].set_index("model_version")
        if "V1" in pd_rows.index and "V2" in pd_rows.index:
            metrics_pd = ["accuracy", "macro_f1_supported", "top3_accuracy", "ece_15_bins"]
            labels_pd = ["Accuracy", "Macro F1 (8 lớp)", "Top-3 Acc", "ECE (thấp hơn tốt hơn)"]
            fig_gd = go.Figure(
                data=[
                    go.Bar(name="V1 (PlantVillage gốc)", x=labels_pd, y=[float(pd_rows.loc["V1", m]) for m in metrics_pd], marker_color="#B45309"),
                    go.Bar(name="V2 (Mixed-Domain)", x=labels_pd, y=[float(pd_rows.loc["V2", m]) for m in metrics_pd], marker_color="#14532D"),
                ]
            )
            fig_gd.update_layout(
                title="Chuyển biến chỉ số trên tập ngoài PlantDoc Test (n=68, 8 lớp có ground truth)",
                barmode="group",
                template="plotly_white",
                height=380,
                yaxis=dict(range=[0, 1.05]),
            )
            st.plotly_chart(
                fig_gd,
                width="stretch",
                alt="Biểu đồ cột so sánh Accuracy, Macro F1, Top-3 và ECE giữa V1 và V2 trên PlantDoc Test.",
            )

        st.markdown("#### 2. Quá trình huấn luyện hỗn hợp V2 (50% PlantVillage / 50% PlantDoc Train)")
        lc_plot = get_optional_plot_path("v2_learning_curves.png")
        if lc_plot is not None:
            st.image(
                str(lc_plot),
                caption="Đường cong huấn luyện V2 (10 epoch, chọn Epoch 8 theo Validation Combined Score S với sàn PV_Val ≥ 0.94).",
                width="stretch",
                alt="Biểu đồ 4 khung đường cong Loss, Macro F1, Accuracy và Learning Rate của quá trình tinh chỉnh hỗn hợp V2.",
            )

        if v2_pd_cm is not None:
            st.markdown("#### 3. Ma trận nhầm lẫn & Hiệu năng từng lớp V1 vs V2 trên PlantDoc Test")
            st.plotly_chart(
                build_confusion_matrix_chart(
                    v2_pd_cm, class_mapping=class_mapping, normalized=False, model_title="MobileNetV3-Small V2 — PlantDoc Test"
                ),
                width="stretch",
                alt="Ma trận nhầm lẫn V2 trên 68 ảnh PlantDoc Test giữ đủ 10 lớp dự đoán đầu ra.",
            )

        v1_pd_rep = cached_v1_plantdoc_classification_report()
        v2_pd_rep = cached_v2_plantdoc_classification_report()
        if v1_pd_rep is not None and v2_pd_rep is not None:
            merged_pd_rep = v2_pd_rep[
                ["class_index", "display_label_vi", "canonical_label_en", "support", "f1_score"]
            ].rename(
                columns={
                    "class_index": "Mã",
                    "display_label_vi": "Tên tiếng Việt",
                    "canonical_label_en": "Tên tiếng Anh",
                    "support": "Support Test",
                    "f1_score": "V2 F1-score",
                }
            )
            v1_f1_map = {int(r["class_index"]): float(r["f1_score"]) for _, r in v1_pd_rep.iterrows()}
            merged_pd_rep["V1 F1-score"] = merged_pd_rep["Mã"].map(lambda i: round(v1_f1_map.get(int(i), 0.0), 4))
            merged_pd_rep["V2 F1-score"] = merged_pd_rep["V2 F1-score"].astype(float).round(4)
            merged_pd_rep["Chênh lệch F1"] = (merged_pd_rep["V2 F1-score"] - merged_pd_rep["V1 F1-score"]).round(4)
            merged_pd_rep = merged_pd_rep[
                ["Mã", "Tên tiếng Việt", "Tên tiếng Anh", "Support Test", "V1 F1-score", "V2 F1-score", "Chênh lệch F1"]
            ]
            st.dataframe(
                merged_pd_rep,
                hide_index=True,
                width="stretch",
                alt="Bảng so sánh F1-score từng lớp giữa V1 và V2 trên 68 ảnh PlantDoc Test.",
            )

        st.markdown("#### 4. Phân tích quá tự tin (Calibration) & Độ bền vững trên PlantVillage Val (`n=100`)")
        col_oc, col_rob = st.columns(2, gap="large")
        with col_oc:
            if oc_comp:
                pd_oc_v1 = oc_comp["plantdoc"]["v1"]
                pd_oc_v2 = oc_comp["plantdoc"]["v2"]
                st.markdown(
                    f"- **AUROC phân tách đúng/sai (PlantDoc Test):** V1 `{pd_oc_v1['score_correctness_auroc']:.4f}` → V2 **`{pd_oc_v2['score_correctness_auroc']:.4f}`**.\n"
                    "- **Số ca đoán sai có điểm ≥ ngưỡng (PlantDoc Test):**\n"
                    f"  - Ngưỡng `0.70`: V1 bỏ sót `34/47` (`72.3%`) → V2 còn **`{pd_oc_v2['thresholds'][0]['incorrect_above_or_equal']}/34` (`{pd_oc_v2['thresholds'][0]['incorrect_missed_pct']}%`)**.\n"
                    f"  - Ngưỡng `0.95`: V1 bỏ sót `22/47` (`46.8%`) → V2 còn **`{pd_oc_v2['thresholds'][3]['incorrect_above_or_equal']}/34` (`{pd_oc_v2['thresholds'][3]['incorrect_missed_pct']}%`)**."
                )
                if temp_cal:
                    st.caption(
                        f"Temperature Scaling thử nghiệm trên Validation (T = {temp_cal['fitted_temperature']:.4f}): "
                        f"giảm ECE PlantDoc ({temp_cal['plantdoc_test_retrospective']['raw']['ece_15_bins']:.4f} → {temp_cal['plantdoc_test_retrospective']['temp_scaled']['ece_15_bins']:.4f}) "
                        f"nhưng làm tăng ECE PlantVillage ({temp_cal['plantvillage_test_retrospective']['raw']['ece_15_bins']:.4f} → {temp_cal['plantvillage_test_retrospective']['temp_scaled']['ece_15_bins']:.4f}); "
                        "không sửa argmax và không phát hiện ảnh OOD."
                    )
        with col_rob:
            if rob_comp:
                rob_df = pd.DataFrame(rob_comp["scenarios"])[
                    ["label", "v1_accuracy", "v2_accuracy", "acc_delta_v2_minus_v1"]
                ].rename(
                    columns={
                        "label": "Kịch bản biến đổi (n=100 Val)",
                        "v1_accuracy": "V1 Acc",
                        "v2_accuracy": "V2 Acc",
                        "acc_delta_v2_minus_v1": "Chênh lệch",
                    }
                )
                st.dataframe(
                    rob_df,
                    hide_index=True,
                    width="stretch",
                    alt="Bảng đối chiếu độ bền vững của V1 và V2 dưới các phép biến đổi sáng, tương phản, nén JPEG, thu nhỏ tỷ lệ và thay phông nền.",
                )

        st.warning(
            "Hạn chế còn tồn tại: PlantDoc Test nhỏ (`n=68`), khuyết hoàn toàn `Target Spot`, không có `Spider Mites` trong tập Test, nhãn ảnh web có thể chưa đồng nhất về bệnh học, và cả V1 lẫn V2 đều chưa có bộ phát hiện OOD đáng tin cậy. Không kết luận mô hình đã đạt chuẩn chẩn đoán nông nghiệp ngoài thực địa.",
            icon=":material/warning:",
        )
