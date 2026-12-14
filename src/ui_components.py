"""Reusable Streamlit UI components and Plotly chart builders for PlantCare AI."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.artifact_loader import (
    compute_normalized_confusion_matrix,
    get_missing_model_instructions_md,
)
from src.inference import EDUCATIONAL_DISCLAIMER_VI, SCORE_LABEL_VI

PRIMARY_FOREST_GREEN = "#14532D"
PRIMARY_GREEN = "#16A34A"
MEDIUM_GREEN = "#15803D"
MINT_GREEN = "#86EFAC"
LIGHT_GREEN_BG = "#F0FDF4"
TEAL_ACCENT = "#0D9488"
WARNING_AMBER = "#B45309"
SLATE_TEXT = "#0F172A"
MUTED_TEXT = "#64748B"
BORDER_COLOR = "#E2E8F0"

CLOSED_SET_WARNING_VI = (
    "Mô hình chỉ phân loại 10 nhóm lá cà chua đã học. "
    "Ảnh cây khác hoặc ảnh không phù hợp vẫn có thể nhận được điểm dự đoán cao."
)


def apply_clean_layout_styles() -> None:
    """Apply subtle academic styling without overriding Streamlit native widgets."""
    st.markdown(
        """
        <style>
        .plantcare-hero {
            background-color: #F0FDF4;
            border: 1px solid #BBF7D0;
            border-left: 5px solid #14532D;
            border-radius: 0.6rem;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
        }
        .plantcare-hero h1 {
            color: #14532D;
            font-size: 1.75rem;
            margin: 0 0 0.25rem 0;
        }
        .plantcare-hero p {
            color: #0F172A;
            margin: 0.2rem 0;
            line-height: 1.5;
        }
        .plantcare-step-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #16A34A;
            border-radius: 0.5rem;
            padding: 0.7rem 0.65rem;
            height: 100%;
        }
        .plantcare-step-num {
            color: #14532D;
            font-weight: 700;
            font-size: 0.8rem;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }
        .plantcare-step-title {
            color: #0F172A;
            font-weight: 600;
            font-size: 0.92rem;
            margin-bottom: 0.2rem;
        }
        .plantcare-step-desc {
            color: #475569;
            font-size: 0.8rem;
            line-height: 1.35;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge_text: str | None = None) -> None:
    """Render a consistent header across all four pages."""
    if badge_text:
        st.badge(badge_text, color="green", icon=":material/verified:")
    st.title(title)
    st.caption(subtitle)


def render_educational_disclaimer() -> None:
    """Render concise academic/educational disclaimer."""
    st.warning(EDUCATIONAL_DISCLAIMER_VI, icon=":material/warning:")


def render_closed_set_warning() -> None:
    """Render exact closed-set tomato leaf warning required on Page 2."""
    st.warning(
        CLOSED_SET_WARNING_VI
        + " Kết quả 98.13% trên tập PlantVillage phòng thí nghiệm không áp dụng cho ảnh chụp ngẫu nhiên ngoài thực địa hay tải từ internet; điểm Softmax cao không bảo chứng dự đoán đúng.",
        icon=":material/info:",
    )


def render_capture_guidance() -> None:
    """Render conservative image capture guidance without promising guaranteed accuracy."""
    with st.expander("Hướng dẫn chụp / chọn ảnh lá cà chua (khuyến nghị minh họa)", expanded=False):
        st.markdown(
            """
            1. **Chụp cận cảnh một lá cà chua:** Đặt một lá duy nhất ở trung tâm và chiếm phần lớn khung hình.
            2. **Hiển thị rõ triệu chứng:** Đảm bảo các vết đốm, mốc hoặc vùng biến dạng nhìn thấy rõ ràng.
            3. **Tránh bóng đổ gắt:** Ưu tiên ánh sáng đều, tránh chói nắng hoặc tối quá mức.
            4. **Tránh nền quá rối & vật thể lạ:** Hạn chế bàn tay, đất đá, chậu cây hoặc nhiều lá chồng lấp phía sau.
            5. **Ảnh đủ sắc nét:** Tránh ảnh bị rung mờ hoặc nén chất lượng quá thấp.

            *Lưu ý quan trọng:* Hướng dẫn trên chỉ giúp ảnh đầu vào tiệm cận hơn với điều kiện chụp của tập huấn luyện PlantVillage; **không đảm bảo mô hình sẽ dự đoán chính xác** trên ảnh thực địa hoặc ảnh tải từ internet.
            """
        )


def render_missing_model_guidance(missing_path: str) -> None:
    """Display clear setup instructions when local model weights are missing."""
    st.error(
        f"Không thể chạy nhận diện trực tiếp vì chưa tìm thấy tệp mô hình: `{missing_path}`.",
        icon=":material/error:",
    )
    with st.container(border=True):
        st.subheader("Hướng dẫn tái lập mô hình cục bộ")
        st.markdown(get_missing_model_instructions_md())


def _base_plotly_layout(fig: go.Figure, title: str, height: int = 400) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color=PRIMARY_FOREST_GREEN, size=15)),
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color=SLATE_TEXT, size=12),
        height=height,
        margin=dict(l=20, r=20, t=52, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def build_class_distribution_chart(
    dataset_stats: dict[str, Any],
    subset_key: str,
) -> tuple[go.Figure, pd.DataFrame]:
    """Build interactive class distribution bar chart and table for selected split."""
    class_dist = pd.DataFrame(dataset_stats["class_distribution"]).sort_values("class_index")
    split_dist = pd.DataFrame(dataset_stats["split_distribution"]).sort_values("class_index")
    merged = class_dist.merge(
        split_dist[["class_index", "train_count", "val_count", "test_count"]],
        on="class_index",
        how="left",
    )

    key_map = {
        "original": ("original_count", "Phân bố số lượng ảnh gốc theo lớp (18,160 ảnh)", PRIMARY_FOREST_GREEN),
        "clean": ("clean_retained_count", "Phân bố số lượng ảnh sạch giữ lại (18,146 ảnh)", PRIMARY_GREEN),
        "train": ("train_count", "Phân bố tập huấn luyện — Train (12,699 ảnh)", MEDIUM_GREEN),
        "val": ("val_count", "Phân bố tập kiểm định — Validation (2,724 ảnh)", TEAL_ACCENT),
        "test": ("test_count", "Phân bố tập kiểm thử — Test (2,723 ảnh)", "#047857"),
    }
    col, title, bar_color = key_map[subset_key]
    total = max(int(merged[col].sum()), 1)
    merged["selected_count"] = merged[col].astype(int)
    merged["share_pct"] = (merged["selected_count"] / total) * 100.0
    merged["label_short"] = merged.apply(
        lambda r: f"[{int(r['class_index'])}] {r['display_label_vi']}", axis=1
    )

    fig = go.Figure(
        data=[
            go.Bar(
                x=merged["label_short"],
                y=merged["selected_count"],
                marker_color=bar_color,
                text=merged["selected_count"],
                textposition="outside",
                customdata=np.stack(
                    [merged["canonical_label_en"], merged["share_pct"]], axis=1
                ),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Nhãn EN: %{customdata[0]}<br>"
                    "Số lượng ảnh: %{y:,}<br>"
                    "Tỷ lệ: %{customdata[1]:.2f}%<extra></extra>"
                ),
            )
        ]
    )
    _base_plotly_layout(fig, title, height=430)
    fig.update_xaxes(title_text="Nhóm lá cà chua", tickangle=-28)
    fig.update_yaxes(title_text="Số lượng ảnh", rangemode="tozero")

    table_df = merged[
        ["class_index", "display_label_vi", "canonical_label_en", "selected_count", "share_pct"]
    ].rename(
        columns={
            "class_index": "Mã lớp",
            "display_label_vi": "Tên tiếng Việt",
            "canonical_label_en": "Tên tiếng Anh",
            "selected_count": "Số ảnh",
            "share_pct": "Tỷ lệ (%)",
        }
    )
    table_df["Tỷ lệ (%)"] = table_df["Tỷ lệ (%)"].round(2)
    return fig, table_df


def build_split_stacked_chart(dataset_stats: dict[str, Any]) -> go.Figure:
    """Build per-class stacked bar chart comparing Train / Val / Test proportions."""
    df = pd.DataFrame(dataset_stats["split_distribution"]).sort_values("class_index")
    labels = [f"[{int(r.class_index)}] {r.display_label_vi}" for r in df.itertuples()]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Train (~70%)",
                x=labels,
                y=df["train_pct"],
                marker_color=PRIMARY_FOREST_GREEN,
                customdata=df["train_count"],
                hovertemplate="%{x}<br>Train: %{customdata:,} ảnh (%{y:.2f}%)<extra></extra>",
            ),
            go.Bar(
                name="Validation (~15%)",
                x=labels,
                y=df["val_pct"],
                marker_color=PRIMARY_GREEN,
                customdata=df["val_count"],
                hovertemplate="%{x}<br>Validation: %{customdata:,} ảnh (%{y:.2f}%)<extra></extra>",
            ),
            go.Bar(
                name="Test (~15%)",
                x=labels,
                y=df["test_pct"],
                marker_color=TEAL_ACCENT,
                customdata=df["test_count"],
                hovertemplate="%{x}<br>Test: %{customdata:,} ảnh (%{y:.2f}%)<extra></extra>",
            ),
        ]
    )
    _base_plotly_layout(
        fig, "Tỷ lệ chia Train / Validation / Test theo từng lớp (dữ liệu sạch)", height=420
    )
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="Nhóm lá cà chua", tickangle=-28)
    fig.update_yaxes(title_text="Tỷ lệ (%)", range=[0, 105])
    return fig


def build_metadata_coverage_chart(dataset_stats: dict[str, Any]) -> go.Figure:
    """Build stacked bar chart of leaf-group metadata coverage on original 18,160 images."""
    df = pd.DataFrame(dataset_stats["metadata_coverage"]).sort_values("class_index")
    labels = [f"[{int(r.class_index)}] {r.canonical_label_en}" for r in df.itertuples()]

    fig = go.Figure(
        data=[
            go.Bar(
                name="leaf-map.json trực tiếp",
                x=labels,
                y=df["direct_leaf_map"],
                marker_color=PRIMARY_FOREST_GREEN,
            ),
            go.Bar(
                name="Alias Target Spot đã kiểm chứng",
                x=labels,
                y=df["verified_alias"],
                marker_color=PRIMARY_GREEN,
            ),
            go.Bar(
                name="Nhóm tên tệp đã kiểm chứng",
                x=labels,
                y=df["verified_filename_group"],
                marker_color=TEAL_ACCENT,
            ),
            go.Bar(
                name="Chưa xác định (unresolved)",
                x=labels,
                y=df["unresolved"],
                marker_color="#CBD5E1",
            ),
        ]
    )
    _base_plotly_layout(
        fig, "Mức độ bao phủ metadata định danh lá gốc trên 18,160 ảnh ban đầu", height=420
    )
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="Nhóm lá cà chua", tickangle=-28)
    fig.update_yaxes(title_text="Số lượng ảnh gốc")
    return fig


def build_class_weights_chart(class_weights_data: dict[str, Any]) -> go.Figure:
    """Plot inverse-frequency class weights derived strictly from the training split."""
    df = pd.DataFrame(class_weights_data["weights"]).sort_values("class_index")
    labels = [f"[{int(r.class_index)}] {r.display_label_vi}" for r in df.itertuples()]
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=df["class_weight"],
                marker_color=PRIMARY_FOREST_GREEN,
                text=[f"{w:.2f}" for w in df["class_weight"]],
                textposition="outside",
                customdata=df["train_count"],
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Số ảnh Train: %{customdata:,}<br>"
                    "Trọng số lớp: %{y:.4f}<extra></extra>"
                ),
            )
        ]
    )
    _base_plotly_layout(
        fig, "Trọng số cân bằng lớp tính riêng từ tập Train (Weighted Cross-Entropy)", height=400
    )
    fig.update_xaxes(title_text="Nhóm lá cà chua", tickangle=-28)
    fig.update_yaxes(title_text="Trọng số (weight_c)", rangemode="tozero")
    return fig


def build_top3_scores_chart(top3: list[dict[str, Any]]) -> go.Figure:
    """Build horizontal bar chart of Top-3 prediction scores."""
    ordered = list(reversed(top3))
    labels = [f"{r['display_label_vi']}<br>({r['canonical_label_en']})" for r in ordered]
    scores_pct = [float(r["score"]) * 100.0 for r in ordered]
    colors = [MEDIUM_GREEN if idx < len(ordered) - 1 else PRIMARY_FOREST_GREEN for idx in range(len(ordered))]

    fig = go.Figure(
        data=[
            go.Bar(
                orientation="h",
                y=labels,
                x=scores_pct,
                marker_color=colors,
                text=[f"{v:.2f}%" for v in scores_pct],
                textposition="auto",
                hovertemplate="%{y}<br>" + SCORE_LABEL_VI + ": %{x:.2f}%<extra></extra>",
            )
        ]
    )
    _base_plotly_layout(fig, f"Top-3 {SCORE_LABEL_VI}", height=260)
    fig.update_xaxes(title_text=f"{SCORE_LABEL_VI} (%)", range=[0, 108])
    fig.update_yaxes(title_text="")
    return fig


def build_training_curves_chart(
    history_df: pd.DataFrame,
    model_id: str,
    best_global_epoch: int,
    transition_epoch: float | None = None,
) -> go.Figure:
    """Build 2x2 interactive training/validation curves with best-epoch & transition markers."""
    x_col = "global_epoch" if "global_epoch" in history_df.columns else "epoch"
    x_vals = history_df[x_col].astype(int)

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Loss huấn luyện & kiểm định",
            "Độ chính xác (Accuracy)",
            "Macro F1 (chỉ số chọn mô hình)",
            "Tốc độ học (Learning Rate)",
        ),
        vertical_spacing=0.18,
        horizontal_spacing=0.10,
    )

    # Row 1, Col 1: Loss
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=history_df["train_loss"],
            mode="lines+markers",
            name="Train Loss",
            line=dict(color=TEAL_ACCENT, width=2),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=history_df["val_loss"],
            mode="lines+markers",
            name="Val Loss",
            line=dict(color=PRIMARY_FOREST_GREEN, width=2.5),
        ),
        row=1,
        col=1,
    )

    # Row 1, Col 2: Accuracy
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=history_df["train_accuracy"],
            mode="lines+markers",
            name="Train Acc",
            line=dict(color=TEAL_ACCENT, width=2),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=history_df["val_accuracy"],
            mode="lines+markers",
            name="Val Acc",
            line=dict(color=PRIMARY_FOREST_GREEN, width=2.5),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    # Row 2, Col 1: Macro F1 + best epoch highlight
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=history_df["train_macro_f1"],
            mode="lines+markers",
            name="Train Macro F1",
            line=dict(color=TEAL_ACCENT, width=2),
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=history_df["val_macro_f1"],
            mode="lines+markers",
            name="Val Macro F1",
            line=dict(color=PRIMARY_FOREST_GREEN, width=2.5),
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    best_rows = history_df[history_df[x_col].astype(int) == int(best_global_epoch)]
    if not best_rows.empty:
        best_f1 = float(best_rows.iloc[0]["val_macro_f1"])
        fig.add_trace(
            go.Scatter(
                x=[int(best_global_epoch)],
                y=[best_f1],
                mode="markers",
                name=f"Best Epoch ({best_global_epoch})",
                marker=dict(color=WARNING_AMBER, size=13, symbol="star"),
            ),
            row=2,
            col=1,
        )

    # Row 2, Col 2: Learning Rates
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=history_df["lr_classifier"],
            mode="lines+markers",
            name="LR Classifier",
            line=dict(color=PRIMARY_GREEN, width=2),
        ),
        row=2,
        col=2,
    )
    if "lr_backbone" in history_df.columns and (history_df["lr_backbone"] > 0).any():
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=history_df["lr_backbone"],
                mode="lines+markers",
                name="LR Backbone",
                line=dict(color=WARNING_AMBER, width=2, dash="dot"),
            ),
            row=2,
            col=2,
        )

    if transition_epoch is not None:
        for r in (1, 2):
            for c in (1, 2):
                fig.add_vline(
                    x=transition_epoch,
                    line_dash="dash",
                    line_color=WARNING_AMBER,
                    line_width=1.5,
                    row=r,
                    col=c,
                )

    title_model = (
        "MobileNetV3-Small (Stage 1 Đóng băng Ep 1–5 → Stage 2 Fine-tune Ep 6–15)"
        if model_id == "mobilenet_v3_small"
        else "Custom CNN (Huấn luyện từ đầu, 15 epoch)"
    )
    _base_plotly_layout(fig, f"Quá trình huấn luyện: {title_model}", height=620)
    fig.update_xaxes(title_text="Epoch", dtick=1)
    return fig


def build_confusion_matrix_chart(
    cm_df: pd.DataFrame,
    class_mapping: list[dict[str, Any]],
    normalized: bool = False,
    model_title: str = "MobileNetV3-Small",
) -> go.Figure:
    """Build interactive confusion matrix heatmap with required Vietnamese axis titles."""
    ordered_map = sorted(class_mapping, key=lambda r: int(r["class_index"]))
    raw_names = [r["raw_dir_name"] for r in ordered_map]
    short_labels = [f"[{int(r['class_index'])}] {r['display_label_vi']}" for r in ordered_map]

    aligned_raw = cm_df.reindex(index=raw_names, columns=raw_names).fillna(0)
    if normalized:
        matrix_df = compute_normalized_confusion_matrix(aligned_raw)
        z_vals = matrix_df.to_numpy(dtype=float)
        text_vals = [[f"{v:.1f}%" for v in row] for row in z_vals]
        hover = "Thực tế: %{y}<br>Dự đoán: %{x}<br>Tỷ lệ theo hàng: %{z:.2f}%<extra></extra>"
        title = f"Ma trận nhầm lẫn chuẩn hóa theo hàng (%) — {model_title}"
        zmax = 100.0
    else:
        z_vals = aligned_raw.to_numpy(dtype=int)
        text_vals = [[f"{v}" for v in row] for row in z_vals]
        hover = "Thực tế: %{y}<br>Dự đoán: %{x}<br>Số mẫu: %{z}<extra></extra>"
        title = f"Ma trận nhầm lẫn (Số lượng thực tế) — {model_title}"
        zmax = float(max(int(z_vals.max()), 1)) if z_vals.size > 0 else 1.0

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=z_vals,
                x=short_labels,
                y=short_labels,
                text=text_vals,
                texttemplate="%{text}",
                textfont=dict(size=10),
                colorscale="Greens",
                zmin=0.0,
                zmax=zmax,
                hovertemplate=hover,
            )
        ]
    )
    _base_plotly_layout(fig, title, height=580)
    fig.update_xaxes(title_text="Nhãn dự đoán", tickangle=-32, side="bottom")
    fig.update_yaxes(title_text="Nhãn thực tế", autorange="reversed")
    return fig


def build_reliability_diagram_chart(calibration_summary: dict[str, Any]) -> go.Figure:
    """Build interactive 15-bin reliability diagram comparing MobileNetV3-Small & Custom CNN."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 1.0],
            mode="lines",
            name="Hiệu chuẩn lý tưởng (y = x)",
            line=dict(color=MUTED_TEXT, width=1.8, dash="dash"),
        )
    )

    series_specs = [
        ("mobilenet_v3_small", "MobileNetV3-Small (ECE = 0.0056)", PRIMARY_FOREST_GREEN, "circle"),
        ("custom_cnn", "Custom CNN (ECE = 0.0214)", TEAL_ACCENT, "diamond"),
    ]
    for model_key, fallback_label, color, symbol in series_specs:
        entry = calibration_summary.get(model_key)
        if not isinstance(entry, dict):
            continue
        ece = entry.get("ece")
        label = (
            f"{'MobileNetV3-Small' if model_key == 'mobilenet_v3_small' else 'Custom CNN'} "
            f"(ECE = {ece:.4f})"
            if ece is not None
            else fallback_label
        )
        non_empty = [b for b in entry.get("bins", []) if int(b.get("count", 0)) > 0]
        xs = [float(b["mean_score"]) for b in non_empty]
        ys = [float(b["accuracy"]) for b in non_empty]
        counts = [int(b["count"]) for b in non_empty]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2.4),
                marker=dict(size=8, symbol=symbol),
                customdata=counts,
                hovertemplate=(
                    f"<b>{label}</b><br>"
                    "Điểm trung bình bin: %{x:.3f}<br>"
                    "Độ chính xác thực tế: %{y:.3f}<br>"
                    "Số mẫu trong bin: %{customdata}<extra></extra>"
                ),
            )
        )

    _base_plotly_layout(fig, "Biểu đồ độ tin cậy (Reliability Diagram — 15 bins)", height=430)
    fig.update_xaxes(title_text=f"{SCORE_LABEL_VI} trung bình", range=[0, 1.03])
    fig.update_yaxes(title_text="Độ chính xác quan sát trên tập Test", range=[0, 1.03])
    return fig


def build_score_distribution_chart(predictions_df: pd.DataFrame, model_title: str) -> go.Figure:
    """Histogram of Top-1 prediction scores split by correct vs incorrect predictions."""
    is_correct = predictions_df["is_correct"].astype(str).str.lower() == "true"
    correct_scores = predictions_df.loc[is_correct, "top1_score"].astype(float)
    wrong_scores = predictions_df.loc[~is_correct, "top1_score"].astype(float)

    fig = go.Figure(
        data=[
            go.Histogram(
                x=correct_scores,
                nbinsx=25,
                name=f"Dự đoán đúng ({len(correct_scores):,})",
                marker_color=PRIMARY_GREEN,
                opacity=0.75,
            ),
            go.Histogram(
                x=wrong_scores,
                nbinsx=25,
                name=f"Dự đoán sai ({len(wrong_scores):,})",
                marker_color=WARNING_AMBER,
                opacity=0.85,
            ),
        ]
    )
    _base_plotly_layout(
        fig, f"Phân bố {SCORE_LABEL_VI} trên tập Test — {model_title}", height=380
    )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text=f"Top-1 {SCORE_LABEL_VI}", range=[0.2, 1.02])
    fig.update_yaxes(title_text="Số lượng ảnh (thang log để dễ quan sát nhóm sai)", type="log")
    return fig


def build_latency_benchmark_chart(benchmark_data: dict[str, Any]) -> go.Figure:
    """Horizontal bar chart comparing CPU latency breakdown on batch size 1."""
    mn = benchmark_data.get("mobilenet_v3_small", {})
    cc = benchmark_data.get("custom_cnn", {})

    rows = [
        ("Custom CNN — Forward + Preprocess (BS=1)", cc.get("end_to_end_classification_bs1", {}).get("mean_ms", 0.0), TEAL_ACCENT),
        ("MobileNetV3 — Decode & Preprocess", mn.get("decode_preprocess_bs1", {}).get("mean_ms", 0.0), MINT_GREEN),
        ("MobileNetV3 — Model Forward (BS=1)", mn.get("model_forward_bs1", {}).get("mean_ms", 0.0), PRIMARY_GREEN),
        ("MobileNetV3 — Phân loại E2E (BS=1)", mn.get("end_to_end_classification_bs1", {}).get("mean_ms", 0.0), MEDIUM_GREEN),
        ("MobileNetV3 — Chỉ Grad-CAM (BS=1)", mn.get("gradcam_explain_only_bs1", {}).get("mean_ms", 0.0), "#047857"),
        ("MobileNetV3 — Phân loại E2E + Grad-CAM", mn.get("end_to_end_with_gradcam_bs1", {}).get("mean_ms", 0.0), PRIMARY_FOREST_GREEN),
    ]
    labels = [r[0] for r in rows]
    means = [float(r[1]) for r in rows]
    colors = [r[2] for r in rows]

    fig = go.Figure(
        data=[
            go.Bar(
                orientation="h",
                y=labels,
                x=means,
                marker_color=colors,
                text=[f"{m:.2f} ms" for m in means],
                textposition="outside",
                hovertemplate="%{y}<br>Độ trễ trung bình: %{x:.3f} ms<extra></extra>",
            )
        ]
    )
    _base_plotly_layout(
        fig, "Độ trễ suy luận CPU trung bình (Batch size = 1, AMD Ryzen 7 8845H, 8 luồng)", height=380
    )
    fig.update_xaxes(title_text="Thời gian (ms)", range=[0, max(means) * 1.22 if means else 30])
    fig.update_yaxes(title_text="")
    return fig
