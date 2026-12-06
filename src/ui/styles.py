# -*- coding: utf-8 -*-
"""UI 统一样式与公共渲染组件（纯展示逻辑，无业务编排）。"""
import json
from pathlib import Path
from typing import Dict

import streamlit as st

from src.domain.models import AnalysisResult, ProjectState, StepStatus

STEP_LABELS = {
    "plot_record": "剧情整理",
    "script_analysis": "剧本拆解",
    "viral_analysis": "八维评估",
    "director_output": "编导分镜",
    "visual_dna": "视觉基因",
    "style_rewrite": "风格改写",
    "shot_prompts": "分镜提炼",
    "image_generation": "分镜生图",
    "video_generation": "分镜视频",
}

STATUS_ICON = {
    StepStatus.PENDING: "⚪",
    StepStatus.RUNNING: "🔵",
    StepStatus.COMPLETED: "✅",
    StepStatus.FAILED: "❌",
    StepStatus.SKIPPED: "⏭️",
}


def apply_custom_css() -> None:
    st.markdown(
        """
        <style>
            html, body, [class*="css"] {
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Microsoft YaHei", sans-serif !important;
                color: #1E293B;
            }
            .stApp { background-color: #F8FAFC; }
            [data-testid="stSidebar"] {
                background-color: #FFFFFF;
                border-right: 1px solid #E2E8F0;
            }
            .block-container { padding-top: 2rem !important; max-width: 1120px !important; }
            .stButton > button[kind="primary"] {
                background: linear-gradient(135deg, #3B82F6 0%, #2563EB 100%) !important;
                color: #FFFFFF !important;
                border-radius: 10px !important;
                border: none !important;
                font-weight: 600 !important;
            }
            #MainMenu, footer { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_step_badges(step_status: Dict[str, StepStatus]) -> None:
    cols = st.columns(len(STEP_LABELS))
    for idx, (key, label) in enumerate(STEP_LABELS.items()):
        st_val = step_status.get(key, StepStatus.PENDING)
        icon = STATUS_ICON.get(st_val, "⚪")
        cols[idx].markdown(f"<div style='text-align:center;font-size:12px'>{icon}<br/>{label}</div>", unsafe_allow_html=True)


def render_analysis_result(analysis: AnalysisResult) -> None:
    if analysis.plot_record:
        with st.expander("📝 1. 剧情记录（逐秒分镜）", expanded=False):
            st.markdown(analysis.plot_record)
    if analysis.script_analysis:
        with st.expander("🏗️ 2. 剧本结构与表现层拆解", expanded=True):
            st.markdown(analysis.script_analysis)
    if analysis.viral_analysis_raw:
        with st.expander("🔥 3. 八维爆款因子分析", expanded=False):
            if analysis.viral_analysis is not None:
                st.json(analysis.viral_analysis.model_dump())
            else:
                try:
                    st.json(json.loads(analysis.viral_analysis_raw))
                except Exception:
                    st.markdown(analysis.viral_analysis_raw)
    if analysis.director_output:
        with st.expander("🎬 4. 编导脚本与 AI 分镜表", expanded=False):
            st.markdown(analysis.director_output)


def render_project_banner(state: ProjectState) -> None:
    st.caption(f"当前项目：`{state.project_id}` ｜ 来源：`{state.video.source}` ｜ 更新于：`{state.updated_at}`")
    st.markdown(f"**目标视频**：{state.video.title}")
    render_step_badges(state.step_status)
    if state.last_error:
        st.warning(f"最近异常记录：{state.last_error}")


def load_image_for_display(local_path: str | None, remote_url: str | None):
    """优先展示本地持久化资产，其次回退远端 URL。"""
    if local_path and Path(local_path).is_file():
        return local_path
    return remote_url
