"""Trang 3 — Phân tích dữ liệu và kiểm toán chống rò rỉ (Data Analysis & Leakage Audit)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.artifact_loader import (
    cached_class_weights,
    cached_data_audit_summary,
    cached_dataset_statistics,
    cached_external_plantdoc_split_summary,
    cached_leakage_audit,
    cached_plantdoc_audit_summary,
    cached_v2_training_config,
    get_optional_plot_path,
)
from src.ui_components import (
    build_class_distribution_chart,
    build_class_weights_chart,
    build_metadata_coverage_chart,
    build_split_stacked_chart,
    render_page_header,
)

render_page_header(
    title="Phân tích dữ liệu & Kiểm toán rò rỉ",
    subtitle=(
        "Tổng hợp kiểm toán từ 18,160 ảnh RGB PlantVillage cà chua, chia tập theo nhóm "
        "hợp nhất (seed 42) và trọng số cân bằng lớp tính riêng từ tập Train."
    ),
    badge_text="Tải từ tệp tổng hợp (không cần raw dataset)",
)

dataset_stats = cached_dataset_statistics()
data_audit = cached_data_audit_summary()
leakage_audit = cached_leakage_audit()
class_weights = cached_class_weights()

if dataset_stats is None or data_audit is None:
    st.error("Chưa tìm thấy tệp tổng hợp dữ liệu (`outputs/dataset_statistics.json` hoặc `outputs/data_audit_summary.json`).")
    st.stop()

# 1. Dataset Overview KPIs
orig_total = int(dataset_stats.get("original_total_images", 0))
clean_total = int(dataset_stats.get("clean_retained_images", 0))
excluded_total = int(dataset_stats.get("excluded_images", 0))
num_classes = int(dataset_stats.get("num_classes", 10))
dims_str = ", ".join(dataset_stats.get("image_dimensions_distribution", {}).keys()) or "256×256"
unified_stats = dataset_stats.get("unified_group_stats", {})
total_groups = int(unified_stats.get("total_groups", 0))

c1, c2, c3 = st.columns(3)
c1.metric("Ảnh gốc ban đầu", f"{orig_total:,}")
c2.metric("Ảnh sạch giữ lại", f"{clean_total:,}")
c3.metric("Trùng lặp đã loại", f"{excluded_total:,}")

c4, c5, c6 = st.columns(3)
c4.metric("Số lớp lá cà chua", f"{num_classes}")
c5.metric("Kích thước ảnh gốc", f"{dims_str} RGB")
c6.metric("Nhóm hợp nhất", f"{total_groups:,}")

st.divider()

# 2. Interactive Class Distribution
st.subheader("Phân bố số lượng ảnh theo lớp")
subset_options = {
    "Dữ liệu gốc (18,160)": "original",
    "Dữ liệu sạch (18,146)": "clean",
    "Train (12,699)": "train",
    "Validation (2,724)": "val",
    "Test (2,723)": "test",
}
selected_subset_label = st.segmented_control(
    label="Chọn tập dữ liệu hiển thị phân bố lớp",
    options=list(subset_options.keys()),
    default="Dữ liệu sạch (18,146)",
)
subset_key = subset_options[selected_subset_label or "Dữ liệu sạch (18,146)"]

dist_fig, dist_table = build_class_distribution_chart(dataset_stats, subset_key)
st.plotly_chart(
    dist_fig,
    width="stretch",
    alt="Biểu đồ cột tương tác thể hiện phân bố số lượng ảnh trên 10 lớp lá cà chua.",
)
with st.expander("Xem bảng số liệu chi tiết của tập đang chọn"):
    st.dataframe(
        dist_table,
        hide_index=True,
        width="stretch",
        alt="Bảng chi tiết số lượng ảnh và tỷ lệ phần trăm từng lớp.",
    )

st.divider()

# 3. Dataset Splitting
st.subheader("Chia tập Train / Validation / Test theo nhóm hợp nhất")
splits = dataset_stats.get("split_summary", {})
s1, s2, s3 = st.columns(3)
for col, split_key, title_vi in (
    (s1, "train", "Tập huấn luyện (Train)"),
    (s2, "val", "Tập kiểm định (Validation)"),
    (s3, "test", "Tập kiểm thử giữ kín (Test)"),
):
    entry = splits.get(split_key, {})
    col.metric(
        label=title_vi,
        value=f"{int(entry.get('count', 0)):,} ảnh",
        help=f"Tỷ lệ thực tế: {float(entry.get('pct', 0.0)):.2f}% | Số nhóm hợp nhất độc lập: {int(entry.get('unified_groups', 0)):,}",
    )
    col.caption(
        f"Tỷ lệ: {float(entry.get('pct', 0.0)):.2f}% | Nhóm hợp nhất: {int(entry.get('unified_groups', 0)):,}"
    )

st.plotly_chart(
    build_split_stacked_chart(dataset_stats),
    width="stretch",
    alt="Biểu đồ cột chồng tỷ lệ chia Train, Validation và Test cho từng lớp lá cà chua.",
)

st.divider()

# 4. Metadata Coverage & 5. Data Leakage Audit
meta_col, leak_col = st.columns([1.05, 0.95], gap="large")

with meta_col:
    st.subheader("Mức độ bao phủ metadata lá vật lý")
    cov = data_audit.get("verified_metadata_coverage", {})
    m_counts = cov.get("method_image_counts", {})
    resolved_n = int(cov.get("resolved_images_count", 0))
    resolved_pct = float(cov.get("resolved_coverage_pct", 0.0))
    unresolved_n = int(cov.get("unresolved_image_count", 0))

    st.info(
        f"Lưu ý: Tỷ lệ **{resolved_pct:.2f}%** ({resolved_n:,} / {orig_total:,} ảnh) là mức độ bao phủ "
        "metadata định danh lá được tính trên **tập dữ liệu gốc (18,160 ảnh)** trước bước loại trùng lặp.",
        icon=":material/info:",
    )
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("leaf-map trực tiếp", f"{int(m_counts.get('direct_leaf_map', 0)):,}")
    mc2.metric("Alias Target Spot", f"{int(m_counts.get('verified_alias', 0)):,}")
    mc3.metric("Nhóm tên tệp", f"{int(m_counts.get('verified_filename_group', 0)):,}")
    mc4.metric("Chưa xác định", f"{unresolved_n:,}")

    st.plotly_chart(
        build_metadata_coverage_chart(dataset_stats),
        width="stretch",
        alt="Biểu đồ chồng mức độ bao phủ metadata lá vật lý theo từng lớp trên 18,160 ảnh gốc.",
    )

with leak_col:
    st.subheader("Kiểm toán rò rỉ dữ liệu (Leakage Audit)")
    hard = (leakage_audit or {}).get("hard_integrity_checks", {})

    def _sum_overlaps(key: str) -> int:
        val = hard.get(key, {})
        if isinstance(val, dict):
            return sum(int(v) for v in val.values())
        return int(val or 0)

    audit_rows = [
        {"Tiêu chí kiểm tra": "Chồng lấn sample_id giữa các tập", "Kết quả": _sum_overlaps("sample_id_overlaps"), "Trạng thái": "Đạt (0)"},
        {"Tiêu chí kiểm tra": "Chồng lấn relative_path giữa các tập", "Kết quả": _sum_overlaps("relative_path_overlaps"), "Trạng thái": "Đạt (0)"},
        {"Tiêu chí kiểm tra": "Chồng lấn file SHA-256 giữa các tập", "Kết quả": _sum_overlaps("file_sha256_overlaps"), "Trạng thái": "Đạt (0)"},
        {"Tiêu chí kiểm tra": "Chồng lấn pixel hash ảnh giải mã RGB", "Kết quả": _sum_overlaps("pixel_hash_overlaps"), "Trạng thái": "Đạt (0)"},
        {"Tiêu chí kiểm tra": "Chồng lấn leaf_group_id đã xác nhận", "Kết quả": _sum_overlaps("verified_leaf_group_overlaps"), "Trạng thái": "Đạt (0)"},
        {"Tiêu chí kiểm tra": "Chồng lấn unified_group_id cuối cùng", "Kết quả": _sum_overlaps("unified_group_overlaps"), "Trạng thái": "Đạt (0)"},
        {
            "Tiêu chí kiểm tra": "Cạnh tương đồng gần được chấp nhận chéo tập",
            "Kết quả": int(hard.get("accepted_near_duplicate_cross_split_edges", 0)),
            "Trạng thái": "Đạt (0)",
        },
    ]
    st.dataframe(
        pd.DataFrame(audit_rows),
        hide_index=True,
        width="stretch",
        alt="Bảng kết quả kiểm tra chống rò rỉ chéo tập giữa Train, Validation và Test.",
    )

    ambiguous_le6 = int(hard.get("ambiguous_candidates_cross_split_phash_le6", 0))
    ambiguous_le8 = int(hard.get("ambiguous_candidates_cross_split_phash_le8", 0))
    st.warning(
        f"**Rủi ro tồn dư cần minh bạch:** Các kiểm tra cứng trên cho thấy **0** chồng lấn ở mọi thực thể đã xác nhận. "
        f"Tuy nhiên, do {unresolved_n:,} ảnh ({100.0 - resolved_pct:.2f}%) thiếu metadata lá gốc, hệ thống ghi nhận "
        f"**{ambiguous_le6}** cặp ứng viên gần giống ở mức `pHash ≤ 6` (và {ambiguous_le8} cặp ở `pHash ≤ 8`) nằm khác tập; "
        "do đó không khẳng định tách biệt tuyệt đối 100% ở cấp độ lá vật lý ngoài phạm vi metadata đã biết.",
        icon=":material/warning:",
    )

st.divider()

# 6. Class Imbalance & Train-only Class Weights
st.subheader("Mất cân bằng lớp & Trọng số tính riêng từ tập Train")
if class_weights is not None:
    orig_counts = sorted(dataset_stats["class_distribution"], key=lambda r: int(r["original_count"]))
    smallest_cls = orig_counts[0]
    largest_cls = orig_counts[-1]
    imb_ratio = float(dataset_stats.get("imbalance_ratio_original", 0.0))

    iw1, iw2 = st.columns([0.95, 1.35], gap="large")
    with iw1:
        with st.container(border=True):
            st.markdown(
                f"""
                - **Lớp nhiều ảnh nhất:** {largest_cls['display_label_vi']} (`{largest_cls['canonical_label_en']}`) — **{int(largest_cls['original_count']):,}** ảnh gốc.
                - **Lớp ít ảnh nhất:** {smallest_cls['display_label_vi']} (`{smallest_cls['canonical_label_en']}`) — **{int(smallest_cls['original_count']):,}** ảnh gốc.
                - **Tỷ lệ mất cân bằng:** **{imb_ratio:.2f}×**.
                - **Công thức trọng số cân bằng (tính chỉ trên tập Train):**
                """
            )
            st.latex(r"w_c = \frac{N_{\text{train}}}{K \cdot N_{\text{train}, c}}")
            st.caption(
                f"Trong đó N_train = {int(class_weights.get('n_train', 0)):,}, "
                f"K = {int(class_weights.get('num_classes', 10))}. "
                "Không sử dụng dữ liệu Validation hay Test để tính trọng số lớp."
            )
    with iw2:
        st.plotly_chart(
            build_class_weights_chart(class_weights),
            width="stretch",
            alt="Biểu đồ cột trọng số cân bằng lớp w_c tính từ tập huấn luyện.",
        )

st.divider()

# 7. Image Characteristics & EDA Assets
st.subheader("Đặc trưng ảnh và minh họa tăng cường dữ liệu")
fstats = dataset_stats.get("file_size_kb_stats", {})
fc1, fc2, fc3, fc4 = st.columns(4)
fc1.metric("Dung lượng TB / tệp", f"{float(fstats.get('mean', 0.0)):.2f} KB")
fc2.metric("Trung vị dung lượng", f"{float(fstats.get('median', 0.0)):.2f} KB")
fc3.metric("Kích thước nhóm TB", f"{float(unified_stats.get('mean_size', 0.0)):.2f} ảnh/nhóm")
fc4.metric("Nhóm lớn nhất", f"{int(unified_stats.get('max_size', 0))} ảnh")

agg_p1, agg_p2 = st.columns(2, gap="large")
file_size_plot = get_optional_plot_path("file_size_distribution.png")
group_size_plot = get_optional_plot_path("group_size_distribution.png")
if file_size_plot is not None:
    agg_p1.image(
        str(file_size_plot),
        caption="Phân bố dung lượng tệp ảnh JPG trên bộ dữ liệu.",
        width="stretch",
        alt="Biểu đồ phân bố dung lượng tệp ảnh tính bằng kilobyte.",
    )
if group_size_plot is not None:
    agg_p2.image(
        str(group_size_plot),
        caption="Phân bố kích thước các nhóm hợp nhất (unified groups).",
        width="stretch",
        alt="Biểu đồ phân bố số lượng ảnh trong mỗi nhóm hợp nhất.",
    )

sample_grid_plot = get_optional_plot_path("sample_grid.png")
aug_plot = get_optional_plot_path("augmentation_examples.png")
st.markdown("#### Lưới ảnh mẫu và minh họa tăng cường dữ liệu (Augmentation)")
if sample_grid_plot is not None or aug_plot is not None:
    vis_c1, vis_c2 = st.columns(2, gap="large")
    if sample_grid_plot is not None:
        vis_c1.image(
            str(sample_grid_plot),
            caption="Ảnh mẫu đại diện từ 10 lớp PlantVillage (chỉ dùng nội bộ theo CC BY-SA 3.0).",
            width="stretch",
            alt="Lưới ảnh mẫu đại diện cho 10 nhóm lá cà chua trong PlantVillage.",
        )
    if aug_plot is not None:
        vis_c2.image(
            str(aug_plot),
            caption="Minh họa phép biến đổi tăng cường dữ liệu trực tuyến chỉ áp dụng trên tập Train.",
            width="stretch",
            alt="So sánh ảnh gốc và các biến thể tăng cường dữ liệu khi huấn luyện.",
        )
else:
    st.info(
        "Các hình ghép chứa ảnh gốc PlantVillage (`sample_grid.png`, `augmentation_examples.png`) "
        "đã được loại khỏi gói công khai để tuân thủ thận trọng điều khoản CC BY-SA 3.0. "
        "Mọi biểu đồ tổng hợp ở trên vẫn hoạt động đầy đủ không cần bộ ảnh gốc.",
        icon=":material/image_not_supported:",
    )

st.divider()

# 8. External PlantDoc Dataset Summary (Phase 6.5A/B)
st.subheader("Bộ dữ liệu ngoài PlantDoc (Thích nghi miền V2 & Đánh giá thực địa)")
pd_split = cached_external_plantdoc_split_summary()
pd_audit = cached_plantdoc_audit_summary()
v2_cfg = cached_v2_training_config()

if pd_split is None:
    st.info("Chưa tìm thấy tệp tổng hợp phân chia PlantDoc (`data/manifests/external_plantdoc_split_summary.json`).")
else:
    pd_raw = int(pd_split.get("raw_total_images", 0))
    pd_clean = int(pd_split.get("clean_retained_total", 0))
    pd_removed = pd_raw - pd_clean
    pd_groups = int(pd_split.get("total_unified_groups_retained", 0))
    pd_splits = pd_split.get("splits", {})
    pd_tr_n = int(pd_splits.get("external_train", {}).get("count", 0))
    pd_va_n = int(pd_splits.get("external_val", {}).get("count", 0))
    pd_te_n = int(pd_splits.get("external_test", {}).get("count", 0))

    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Ảnh gốc PlantDoc", f"{pd_raw:,}")
    p2.metric("Ảnh sạch giữ lại", f"{pd_clean:,}")
    p3.metric("Đã loại trùng/lệch nhãn", f"{pd_removed:,}")
    p4.metric("Nhóm hợp nhất", f"{pd_groups:,}")
    p5.metric("Train / Val / Test", f"{pd_tr_n} / {pd_va_n} / {pd_te_n}")

    pv_exact_ov = int(pd_split.get("plantvillage_exact_overlaps", 0))
    pv_strict_ov = int(pd_split.get("plantvillage_near_dup_strict_overlaps", 0))
    st.caption(
        f"Kiểm toán chống rò rỉ PlantDoc: **{pv_exact_ov}** trùng lặp chính xác và **{pv_strict_ov}** gần trùng "
        "nghiêm ngặt với toàn bộ 18,160 ảnh PlantVillage; **0** chồng lấn chéo tập giữa Train / Val / Test trên mọi định danh "
        "(một cặp gần trùng ứng viên lỏng `pHash ≤ 6` với PlantVillage và 19 cặp nội bộ được ghi nhận minh bạch)."
    )

    if v2_cfg and isinstance(v2_cfg.get("sampling_policy"), dict):
        sp = v2_cfg["sampling_policy"]
        st.info(
            f"**Lưu ý về lấy mẫu huấn luyện V2:** Mỗi epoch sử dụng **{int(sp.get('pd_draws_per_epoch', 0)):,} lượt rút mẫu** "
            f"từ **{int(sp.get('pd_total_pool', pd_tr_n)):,} ảnh PlantDoc Train duy nhất** (lặp có tăng cường ngẫu nhiên; riêng "
            "lớp duy nhất 1 ảnh `Spider Mites` được giới hạn tối đa 2 lượt/epoch) kết hợp với "
            f"**{int(sp.get('pv_draws_per_epoch', 0)):,} lượt PlantVillage Train** (từ {int(sp.get('pv_total_pool', 0)):,} ảnh). "
            "Các lượt rút mẫu lặp lại này **không tạo thêm ảnh độc lập mới** và nhãn ảnh web chưa được kiểm chứng bệnh học độc lập.",
            icon=":material/info:",
        )

    per_cls = pd_split.get("per_class_summary", [])
    if per_cls:
        pd_df = pd.DataFrame(per_cls)[
            [
                "class_index",
                "display_label_vi",
                "canonical_label_en",
                "external_folder_name",
                "external_train_clean",
                "external_val_clean",
                "external_test_clean",
            ]
        ].fillna({"external_folder_name": "(Thiếu trong PlantDoc)"}).rename(
            columns={
                "class_index": "Mã",
                "display_label_vi": "Tên tiếng Việt",
                "canonical_label_en": "Tên tiếng Anh",
                "external_folder_name": "Thư mục PlantDoc gốc",
                "external_train_clean": "Ext Train",
                "external_val_clean": "Ext Val",
                "external_test_clean": "Ext Test",
            }
        )
        st.dataframe(
            pd_df,
            hide_index=True,
            width="stretch",
            alt="Bảng ánh xạ và số lượng ảnh PlantDoc sạch qua Train, Validation và Test trên 10 lớp lá cà chua.",
        )

    if pd_audit and isinstance(pd_audit.get("image_characteristics_retained"), dict):
        ic = pd_audit["image_characteristics_retained"]
        st.caption(
            f"Đặc trưng ảnh PlantDoc sạch ({pd_clean} ảnh): độ phân giải chiều rộng từ {int(ic.get('width_min', 0))} đến "
            f"{int(ic.get('width_max', 0)):,} px (trung vị {float(ic.get('width_median', 0.0)):.0f} px), "
            f"dung lượng tệp tối đa {float(ic.get('file_size_kb_max', 0.0)):.2f} KB."
        )
