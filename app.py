"""PlantCare AI — Streamlit multipage application entrypoint."""

from __future__ import annotations

import streamlit as st

from src.artifact_loader import get_deployment_selection_data
from src.config import ASSETS_DIR
from src.ui_components import apply_clean_layout_styles


def main() -> None:
    st.set_page_config(layout="wide")
    apply_clean_layout_styles()

    logo_path = ASSETS_DIR / "plantcare_logo.svg"
    if logo_path.is_file():
        st.logo(str(logo_path))

    pages = [
        st.Page(
            "app_pages/overview.py",
            title="Tổng quan",
            icon=":material/eco:",
            url_path="tong-quan",
            default=True,
        ),
        st.Page(
            "app_pages/predict_disease.py",
            title="Nhận diện bệnh",
            icon=":material/biotech:",
            url_path="nhan-dien-benh",
        ),
        st.Page(
            "app_pages/data_analysis.py",
            title="Phân tích dữ liệu",
            icon=":material/bar_chart:",
            url_path="phan-tich-du-lieu",
        ),
        st.Page(
            "app_pages/model_evaluation.py",
            title="Đánh giá mô hình",
            icon=":material/monitoring:",
            url_path="danh-gia-mo-hinh",
        ),
    ]

    current_page = st.navigation(pages, position="sidebar")

    with st.sidebar:
        st.markdown("### PlantCare AI")
        st.caption("Nhận diện bệnh lá cà chua (10 lớp) bằng Deep Learning & Grad-CAM.")
        dep_sel = get_deployment_selection_data() or {}
        active_ver = str(dep_sel.get("selected_deployment_version", "v1")).upper()
        st.success(
            f"Mô hình mặc định: MobileNetV3-Small {active_ver} (CPU)",
            icon=":material/memory:",
        )
        st.divider()
        st.caption(
            "Nguyên mẫu học thuật phục vụ portfolio AI. "
            "Không dùng cho chẩn đoán bệnh học nông nghiệp chuyên nghiệp."
        )
        st.caption("Tác giả: Mai Thi Dung | 12/2026")

    current_page.run()


if __name__ == "__main__":
    main()
