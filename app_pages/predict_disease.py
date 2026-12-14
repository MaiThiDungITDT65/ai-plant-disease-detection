"""Trang 2 — Nhận diện bệnh trên lá cà chua và trực quan hóa Grad-CAM."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import streamlit as st

from src.artifact_loader import (
    TOMATO_CATEGORY_INFO_VI,
    cached_class_mapping,
    cached_deployment_selection,
    cached_predictor_bundle,
    discover_local_sample_images,
    get_model_version_registry,
    resolve_checkpoint_path,
    run_locked_prediction,
)
from src.gradcam import GRADCAM_DISCLAIMER_VI, overlay_heatmap_on_rgb
from src.inference import (
    ImageValidationError,
    MAX_DECODED_PIXELS,
    MAX_UPLOAD_BYTES,
    SCORE_LABEL_VI,
    validate_and_load_image,
)
from src.ui_components import (
    build_top3_scores_chart,
    render_capture_guidance,
    render_closed_set_warning,
    render_missing_model_guidance,
    render_page_header,
)

LOW_SCORE_UI_HEURISTIC = 0.70

render_page_header(
    title="Nhận diện bệnh trên lá cà chua",
    subtitle=(
        "Tải ảnh lá cà chua (JPG/JPEG/PNG) hoặc chọn ảnh mẫu cục bộ để phân loại "
        "bằng MobileNetV3-Small và xem giải thích Grad-CAM."
    ),
    badge_text="Suy luận CPU cục bộ",
)
render_closed_set_warning()
render_capture_guidance()

checkpoint_path = resolve_checkpoint_path()
deployment_sel = cached_deployment_selection()
model_registry = get_model_version_registry()

selected_model_entry = model_registry[0]
if len(model_registry) > 1:
    label_to_entry = {e["display_label"]: e for e in model_registry}
    chosen_model_label = st.selectbox(
        label="Phiên bản mô hình suy luận (mặc định chốt từ Validation)",
        options=list(label_to_entry.keys()),
        index=0,
        help="Chuyển đổi giữa mô hình mặc định và mô hình đối chứng sẽ xóa kết quả dự đoán cũ.",
    )
    selected_model_entry = label_to_entry[chosen_model_label]
    checkpoint_path = selected_model_entry["path"]
    if deployment_sel and not deployment_sel.get("v2_accepted", False) and selected_model_entry["version_id"] == "v2":
        st.info(
            "V2 chưa vượt ngưỡng chấp nhận Validation nên V1 vẫn là mặc định; V2 đang chạy ở chế độ đối chứng.",
            icon=":material/info:",
        )
else:
    checkpoint_path = selected_model_entry["path"]

selected_version_tag = str(selected_model_entry.get("version_id", "v1")).upper()
selected_sha256 = str(selected_model_entry.get("sha256", ""))
st.caption(
    f"Mô hình đang kích hoạt: **MobileNetV3-Small {selected_version_tag}** — "
    f"{selected_model_entry.get('description', '')}"
    + (f" (`SHA-256: {selected_sha256[:12]}...`)" if selected_sha256 else "")
)

bundle = None
model_load_error: str | None = None
try:
    if not selected_model_entry.get("exists", False) and not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy tệp trọng số mô hình tại '{checkpoint_path}'. "
            "Ứng dụng không tự ý thay thế bằng mô hình khác hoặc mô hình chưa huấn luyện."
        )
    bundle = cached_predictor_bundle(
        str(checkpoint_path),
        checkpoint_sha256=selected_sha256,
        model_version=selected_model_entry.get("version_id", "v1"),
    )
except FileNotFoundError as exc:
    model_load_error = str(exc)
    render_missing_model_guidance(str(checkpoint_path))
except Exception as exc:  # noqa: BLE001
    model_load_error = str(exc)
    st.error(f"Lỗi khi nạp mô hình: {exc}", icon=":material/error:")

class_mapping = cached_class_mapping() or []

input_col, info_col = st.columns([1.15, 0.85], gap="large")

raw_bytes: bytes | None = None
source_description: str = ""
upload_read_error: str | None = None

with input_col:
    source_mode = st.segmented_control(
        label="Nguồn ảnh đầu vào",
        options=["Tải ảnh từ thiết bị", "Chọn ảnh mẫu cục bộ"],
        default="Tải ảnh từ thiết bị",
    )

    if source_mode == "Tải ảnh từ thiết bị":
        uploaded = st.file_uploader(
            label=f"Chọn tệp ảnh JPG, JPEG hoặc PNG (tối đa {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
            help=(
                f"Hệ thống kiểm tra chữ ký định dạng thực tế, xoay EXIF an toàn, "
                f"chuyển RGB và giới hạn tối đa {MAX_DECODED_PIXELS:,} điểm ảnh."
            ),
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            source_description = f"Tệp tải lên: `{uploaded.name}` ({len(raw_bytes) / 1024:.1f} KB)"
    else:
        local_samples, raw_available = discover_local_sample_images(max_per_class=1)
        if not raw_available or not local_samples:
            st.info(
                "Thư mục dữ liệu ảnh gốc (`data/raw/color/`) chưa có sẵn trong môi trường này nên "
                "thư viện ảnh mẫu cục bộ đang tạm ẩn. Bạn vẫn có thể tải trực tiếp ảnh JPG/PNG từ thiết bị "
                "hoặc chạy `python scripts/download_dataset.py` nếu muốn tải PlantVillage cục bộ.",
                icon=":material/folder_off:",
            )
        else:
            sample_options = {
                f"[{s['class_index']}] {s['display_label_vi']} — {s['sample_id']}": s
                for s in local_samples
            }
            selected_key = st.selectbox(
                label="Chọn 1 ảnh đại diện từ tập huấn luyện cục bộ (10 lớp)",
                options=list(sample_options.keys()),
            )
            chosen_sample = sample_options[selected_key]
            raw_bytes = chosen_sample["local_path"].read_bytes()
            source_description = (
                f"Ảnh mẫu tập Train: `{chosen_sample['sample_id']}` — "
                f"Nhãn gốc: **{chosen_sample['display_label_vi']}** (`{chosen_sample['canonical_label_en']}`)"
            )

# Session-scoped stale prediction reset whenever active image OR active model changes
current_digest = hashlib.sha256(raw_bytes).hexdigest() if raw_bytes is not None else None
active_model_identity = f"{selected_version_tag}:{selected_sha256}"
if (
    st.session_state.get("pred_image_digest") != current_digest
    or st.session_state.get("pred_model_identity") != active_model_identity
):
    st.session_state["pred_image_digest"] = current_digest
    st.session_state["pred_model_identity"] = active_model_identity
    st.session_state["pred_result"] = None
    st.session_state["pred_target_cache"] = {}
    st.session_state["pred_error"] = None

validated_rgb = None
validated_meta: dict[str, Any] | None = None
if raw_bytes is not None:
    try:
        validated_rgb, validated_meta = validate_and_load_image(raw_bytes)
    except ImageValidationError as exc:
        upload_read_error = str(exc)

with info_col:
    with st.container(border=True):
        st.subheader("Xem trước ảnh đầu vào")
        if upload_read_error:
            st.error(f"Ảnh không hợp lệ: {upload_read_error}", icon=":material/broken_image:")
        elif validated_rgb is not None and validated_meta is not None:
            st.image(
                validated_rgb,
                caption=source_description,
                width=280,
                alt="Ảnh lá cà chua đầu vào đã được xác thực định dạng và chuẩn hóa hướng EXIF.",
            )
            st.caption(
                f"Định dạng thực: **{validated_meta['decoded_format']}** | "
                f"Kích thước: **{validated_meta['oriented_width']}×{validated_meta['oriented_height']} px** | "
                f"Chế độ gốc: `{validated_meta['original_mode']}` | "
                f"EXIF xoay: {'Có' if validated_meta['exif_orientation_applied'] else 'Không'}"
            )
        else:
            st.caption("Hãy tải lên một ảnh lá cà chua hoặc chọn ảnh mẫu cục bộ để bắt đầu.")

with input_col:
    can_analyze = (
        bundle is not None
        and model_load_error is None
        and raw_bytes is not None
        and upload_read_error is None
    )
    if st.button(
        label="Phân tích hình ảnh",
        type="primary",
        icon=":material/search_insights:",
        disabled=not can_analyze,
    ):
        assert bundle is not None and raw_bytes is not None
        with st.spinner("Đang suy luận và tạo bản đồ nhiệt Grad-CAM..."):
            try:
                res = run_locked_prediction(
                    bundle,
                    raw_bytes,
                    include_gradcam=True,
                    target_class=None,
                )
                st.session_state["pred_result"] = res
                gcam_info = res.get("gradcam") or {}
                t_cls = int(gcam_info.get("target_class", res["predicted_class_index"]))
                st.session_state["pred_target_cache"] = {t_cls: res}
                st.session_state["pred_error"] = None
            except ImageValidationError as exc:
                st.session_state["pred_result"] = None
                st.session_state["pred_error"] = str(exc)
            except Exception as exc:  # noqa: BLE001
                st.session_state["pred_result"] = None
                st.session_state["pred_error"] = f"Lỗi suy luận cục bộ: {exc}"

if st.session_state.get("pred_error"):
    st.error(st.session_state["pred_error"], icon=":material/error:")

pred_result: dict[str, Any] | None = st.session_state.get("pred_result")
if pred_result is not None and raw_bytes is not None:
    st.divider()
    st.subheader("Kết quả phân loại")

    r_left, r_right = st.columns([1.0, 1.15], gap="large")
    top1_score_pct = float(pred_result["top1_score"]) * 100.0
    lat = pred_result.get("latency_ms", {})
    model_meta = pred_result.get("model_metadata", {})

    active_ver_tag = (bundle.model_version if bundle is not None else selected_version_tag).upper()
    with r_left:
        with st.container(border=True):
            st.badge(
                f"Mô hình: {model_meta.get('architecture', 'mobilenet_v3_small')} ({active_ver_tag})",
                color="green",
                icon=":material/memory:",
            )
            st.markdown(f"### {pred_result['predicted_label_vi']}")
            st.caption(
                f"Nhãn tiếng Anh: **{pred_result['predicted_label_en']}** "
                f"(Mã lớp `{pred_result['predicted_class_index']}`)"
            )
            st.metric(SCORE_LABEL_VI, f"{top1_score_pct:.2f}%")
            m2, m3 = st.columns(2)
            m2.metric("Phân loại E2E", f"{lat.get('total_classification_ms', 0.0):.1f} ms")
            m3.metric("Grad-CAM", f"{lat.get('gradcam_ms', 0.0):.1f} ms")

            st.caption(
                f"Giải mã & tiền xử lý: {lat.get('decode_preprocess_ms', 0.0):.2f} ms | "
                f"Lan truyền thẳng: {lat.get('model_forward_ms', 0.0):.2f} ms. "
                f"Lưu ý: `{SCORE_LABEL_VI}` là đầu ra **Softmax thô** mặc định (cộng bằng 100%, không tự áp dụng Temperature Scaling — "
                "phân tích `T = 1.8587` chỉ lưu ở mục nghiên cứu); ngay cả mức điểm ≥ 70% hoặc ≥ 95% vẫn có thể xuất hiện trên ảnh thực địa "
                "bị dự đoán sai và không phát hiện được ảnh OOD."
            )

            if float(pred_result["top1_score"]) < LOW_SCORE_UI_HEURISTIC:
                st.warning(
                    f"{SCORE_LABEL_VI} Top-1 ({top1_score_pct:.2f}%) đang thấp hơn ngưỡng minh họa "
                    f"giao diện {LOW_SCORE_UI_HEURISTIC * 100:.0f}%. Lưu ý: ngưỡng {LOW_SCORE_UI_HEURISTIC:.2f} "
                    "chỉ là gợi ý trực quan của UI, không phải ngưỡng kiểm chứng từ chối ảnh ngoài phân bố (OOD).",
                    icon=":material/help:",
                )

    with r_right:
        top3_fig = build_top3_scores_chart(pred_result["top3_predictions"])
        st.plotly_chart(
            top3_fig,
            width="stretch",
            alt="Biểu đồ ngang Top-3 điểm dự đoán của mô hình cho ảnh lá cà chua đầu vào.",
        )

    with st.expander("Xem điểm dự đoán của mô hình cho cả 10 lớp"):
        import pandas as pd

        all_df = pd.DataFrame(pred_result["all_class_scores"]).sort_values(
            "score", ascending=False
        )
        all_df["Điểm dự đoán (%)"] = (all_df["score"] * 100.0).round(3)
        st.dataframe(
            all_df[
                ["class_index", "display_label_vi", "canonical_label_en", "Điểm dự đoán (%)"]
            ].rename(
                columns={
                    "class_index": "Mã lớp",
                    "display_label_vi": "Tên tiếng Việt",
                    "canonical_label_en": "Tên tiếng Anh",
                }
            ),
            hide_index=True,
            width="stretch",
            alt="Bảng điểm dự đoán của mô hình trên toàn bộ 10 lớp lá cà chua.",
        )

    st.divider()
    st.subheader("Giải thích trực quan bằng Grad-CAM")

    active_mapping = class_mapping or [
        {
            "class_index": item["class_index"],
            "display_label_vi": item["display_label_vi"],
            "canonical_label_en": item["canonical_label_en"],
        }
        for item in pred_result["all_class_scores"]
    ]
    target_labels = [
        f"[{int(r['class_index'])}] {r['display_label_vi']} ({r['canonical_label_en']})"
        for r in sorted(active_mapping, key=lambda item: int(item["class_index"]))
    ]
    default_target_idx = int(pred_result["predicted_class_index"])

    ctrl1, ctrl2 = st.columns([1.2, 1.0], gap="large")
    with ctrl1:
        selected_target_label = st.selectbox(
            label="Lớp mục tiêu cho bản đồ nhiệt Grad-CAM",
            options=target_labels,
            index=default_target_idx,
        )
    with ctrl2:
        overlay_alpha = st.slider(
            label="Độ đậm lớp phủ Grad-CAM (alpha)",
            min_value=0.10,
            max_value=0.85,
            value=0.45,
            step=0.05,
        )

    selected_target_idx = int(selected_target_label.split("]")[0].lstrip("["))
    target_cache: dict[int, dict[str, Any]] = st.session_state.get("pred_target_cache", {})
    if selected_target_idx not in target_cache and bundle is not None:
        with st.spinner("Đang tính Grad-CAM cho lớp mục tiêu đã chọn..."):
            target_cache[selected_target_idx] = run_locked_prediction(
                bundle,
                raw_bytes,
                include_gradcam=True,
                target_class=selected_target_idx,
            )
            st.session_state["pred_target_cache"] = target_cache

    gcam_bundle = target_cache.get(selected_target_idx, pred_result).get("gradcam")
    if gcam_bundle is not None:
        st.caption(
            f"Đang giải thích lớp mục tiêu: **[{gcam_bundle['target_class']}] "
            f"{gcam_bundle['target_label_vi']}** (`{gcam_bundle['target_label_en']}`) | "
            f"Lớp chập mục tiêu: `{gcam_bundle['target_layer_name']}` | "
            f"Kích thước activation: `{tuple(gcam_bundle['activation_shape'])}`"
        )

        if not gcam_bundle.get("heatmap_finite", True) or not gcam_bundle.get("is_nonzero_map", False):
            st.warning(
                "Bản đồ nhiệt Grad-CAM cho lớp mục tiêu này bằng 0 hoặc không có gradient hữu hạn, "
                "không có vùng kích hoạt dương rõ ràng để định vị.",
                icon=":material/warning:",
            )
        else:
            raw_heatmap = np.asarray(gcam_bundle["raw_heatmap"], dtype=np.float32)
            model_input_rgb = np.asarray(gcam_bundle["model_input_rgb"], dtype=np.uint8)
            heatmap_rgb, reblended_overlay = overlay_heatmap_on_rgb(
                model_input_rgb,
                raw_heatmap,
                alpha=float(overlay_alpha),
            )

            g1, g2, g3 = st.columns(3, gap="medium")
            with g1:
                st.image(
                    model_input_rgb,
                    caption="1. Ảnh đầu vào của mô hình (224×224 RGB)",
                    width="stretch",
                    alt="Ảnh lá cà chua đầu vào 224x224 tương ứng trực tiếp với tensor đưa vào mô hình.",
                )
            with g2:
                st.image(
                    heatmap_rgb,
                    caption="2. Bản đồ nhiệt Grad-CAM (JET)",
                    width="stretch",
                    alt="Bản đồ nhiệt Grad-CAM chuẩn hóa thể hiện mức độ đóng góp của từng vùng ảnh.",
                )
            with g3:
                st.image(
                    reblended_overlay,
                    caption=f"3. Lớp phủ Grad-CAM (alpha = {overlay_alpha:.2f})",
                    width="stretch",
                    alt="Ảnh phủ Grad-CAM chồng lên ảnh đầu vào 224x224 của mô hình.",
                )

        st.info(GRADCAM_DISCLAIMER_VI, icon=":material/info:")

    st.divider()
    st.subheader("Thông tin tham khảo về nhóm vừa dự đoán")
    raw_dir = str(pred_result["predicted_raw_dir"])
    cat_info = TOMATO_CATEGORY_INFO_VI.get(raw_dir)
    if cat_info:
        with st.container(border=True):
            st.markdown(f"**{pred_result['predicted_label_vi']}** (`{pred_result['predicted_label_en']}`)")
            st.markdown(f"- **Tác nhân / Đặc trưng nhận diện:** {cat_info['cause']}")
            st.markdown(f"- **Dấu hiệu thị giác thường gặp trên lá:** {cat_info['symptoms']}")
            st.markdown(f"- **Lưu ý học thuật & thực hành:** {cat_info['notes']}")
            st.caption(
                "Nguồn tham khảo mô tả triệu chứng: tài liệu khuyến nông đại học (UMN Extension, "
                "Cornell Vegetable MD Online, UF/IFAS Extension). Cần xác nhận chuyên gia trước mọi quyết định canh tác."
            )
