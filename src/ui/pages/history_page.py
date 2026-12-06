# -*- coding: utf-8 -*-
"""
页面 4：项目工作空间与历史回看 (history_page.py)
管理新版 data/projects/<project_id>/ 项目，同时兼容浏览历史旧版 data/analysis_results/analysis_*.json。
"""
import json
import os

import streamlit as st

from src.storage.project_store import ProjectStore
from src.ui.styles import render_step_badges


def render_history_page(store: ProjectStore) -> None:
    st.header("📂 项目工作空间与历史记录")

    tab_new, tab_legacy = st.tabs(["📁 新版项目工作空间 (data/projects)", "📜 历史旧版拆解记录 (analysis_*.json)"])

    with tab_new:
        projects = store.list_projects()
        if not projects:
            st.info("暂无新版项目记录。请前往 **「📥 数据采集与项目导入」** 创建一个项目。")
        else:
            for item in projects:
                with st.container(border=True):
                    c1, c2 = st.columns([4, 1], vertical_alignment="center")
                    with c1:
                        st.markdown(f"**{item['title']}**")
                        st.caption(
                            f"ID: `{item['project_id']}` ｜ 来源: `{item['source']}` ｜ "
                            f"分镜: {item['shots_count']} ｜ 已生图: {item['images_ready']} ｜ 已生视频: {item['videos_ready']} ｜ "
                            f"更新: {item['updated_at']}"
                        )
                    with c2:
                        if st.button("打开并继续", type="primary", key=f"open_{item['project_id']}", use_container_width=True):
                            st.session_state["active_project_id"] = item["project_id"]
                            st.success(f"已切换当前活动项目为 `{item['project_id']}`，请前往拆解或生成页继续操作。")
                    st_obj = store.load_state(item["project_id"])
                    if st_obj:
                        render_step_badges(st_obj.step_status)

    with tab_legacy:
        legacy_files = store.list_legacy_analyses()
        if not legacy_files:
            st.info("暂无旧版 `analysis_*.json` 记录。")
        else:
            chosen = st.selectbox(
                "选择旧版历史分析文件",
                options=legacy_files,
                format_func=lambda p: os.path.basename(p),
            )
            data = store.load_legacy_analysis(chosen)
            if data:
                v_info = data.get("video_info", {})
                results = data.get("results", {})
                st.markdown(f"### {v_info.get('title', '未命名')}")
                st.caption(f"原记录时间：{data.get('timestamp', '未知')} ｜ 链接：{v_info.get('video_url', '')}")
                if results.get("script_analysis"):
                    with st.expander("🏗️ 剧本结构拆解", expanded=True):
                        st.markdown(results["script_analysis"])
                if results.get("viral_analysis"):
                    with st.expander("🔥 爆款/八维分析"):
                        try:
                            st.json(json.loads(results["viral_analysis"]) if isinstance(results["viral_analysis"], str) else results["viral_analysis"])
                        except Exception:
                            st.markdown(str(results["viral_analysis"]))
                if results.get("director_output"):
                    with st.expander("🎬 编导与分镜生成"):
                        st.markdown(results["director_output"])
                if results.get("style_rewrite"):
                    with st.expander("🧬 爆款仿写剧本"):
                        st.markdown(results["style_rewrite"])
