# -*- coding: utf-8 -*-
"""
轻量化 UI 主入口 (src/ui/app.py)
仅负责全局页面配置、侧边栏导航、Provider 选择与活动项目切换，不包含业务实现细节。
"""
import streamlit as st

from src.providers.registry import ProviderRegistry
from src.storage.project_store import ProjectStore
from src.ui.pages import (
    render_analyze_page,
    render_collect_page,
    render_generate_page,
    render_history_page,
)
from src.ui.styles import apply_custom_css


def main() -> None:
    st.set_page_config(
        page_title="Viral Engine · 爆款视频复刻工作台",
        page_icon="🎬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_custom_css()

    store = ProjectStore(base_dir="data")
    providers = ProviderRegistry.available_names()

    with st.sidebar:
        st.title("🎬 Viral Engine")
        page = st.radio(
            "工作台导航",
            options=[
                "📥 数据采集与导入",
                "🧠 爆款拆解与改写",
                "🎬 分镜生图与生视频",
                "📂 项目工作空间与历史",
            ],
        )

        st.divider()
        st.subheader("📌 当前活动项目")
        projects = store.list_projects()
        proj_ids = [p["project_id"] for p in projects]
        proj_titles = {p["project_id"]: f"{p['title'][:18]} ({p['project_id'][5:13]})" for p in projects}

        active_id = st.session_state.get("active_project_id")
        if active_id not in proj_ids:
            active_id = proj_ids[0] if proj_ids else None
            st.session_state["active_project_id"] = active_id

        if proj_ids:
            selected_id = st.selectbox(
                "切换活动项目",
                options=proj_ids,
                index=proj_ids.index(active_id) if active_id in proj_ids else 0,
                format_func=lambda pid: proj_titles.get(pid, pid),
            )
            st.session_state["active_project_id"] = selected_id
        else:
            st.caption("尚未创建项目，请先在采集页选中视频。")

        st.divider()
        st.subheader("🔌 AI 引擎配置 (Provider)")
        llm_provider = st.selectbox("文本拆解 / 改写引擎", providers, index=0, key="cfg_llm_prov")
        vision_provider = st.selectbox("视觉理解引擎", providers, index=0, key="cfg_vis_prov")
        image_provider = st.selectbox("分镜生图引擎", providers, index=0, key="cfg_img_prov")
        video_provider = st.selectbox("分镜视频引擎", providers, index=0, key="cfg_vid_prov")

    active_state = store.load_state(st.session_state["active_project_id"]) if st.session_state.get("active_project_id") else None

    if page == "📥 数据采集与导入":
        render_collect_page(store)
    elif page == "🧠 爆款拆解与改写":
        if not active_state:
            st.info("👈 请先前往 **「📥 数据采集与导入」** 选中视频创建项目，或在 **「📂 项目工作空间与历史」** 打开已有项目。")
        else:
            render_analyze_page(store, active_state, llm_provider=llm_provider, vision_provider=vision_provider)
    elif page == "🎬 分镜生图与生视频":
        if not active_state:
            st.info("👈 请先创建或打开一个项目。")
        else:
            render_generate_page(store, active_state, image_provider=image_provider, video_provider=video_provider)
    else:
        render_history_page(store)


if __name__ == "__main__":
    main()
