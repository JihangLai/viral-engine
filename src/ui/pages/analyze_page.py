# -*- coding: utf-8 -*-
"""
页面 2：爆款拆解与同风格改写 (analyze_page.py)
支持步骤级断点续传、单步强制重跑、逐帧视觉拆解与结构化分镜列表微调。
"""
import os
import time
from pathlib import Path

import streamlit as st

from src.domain.models import ProjectState, ShotPrompt, StepStatus
from src.pipeline.runner import PipelineRunner
from src.providers.registry import ProviderRegistry
from src.sources.local_video import LocalVideoSource
from src.storage.project_store import ProjectStore
from src.ui.styles import render_analysis_result, render_project_banner


def render_analyze_page(store: ProjectStore, state: ProjectState, llm_provider: str, vision_provider: str) -> None:
    st.header("🧠 爆款拆解与同风格改写")
    render_project_banner(state)
    st.divider()

    # ==================== 阶段 A：爆款拆解 ====================
    st.subheader("阶段一：四维爆款拆解（支持断点续传）")
    col_m1, col_m2, col_m3 = st.columns([2, 1, 1], vertical_alignment="bottom")
    with col_m1:
        mode = st.radio(
            "拆解模式",
            options=["text", "visual"],
            format_func=lambda x: "📄 文本/元数据拆解（快速）" if x == "text" else "🎥 本地视频逐帧视觉拆解（ffmpeg）",
            horizontal=True,
        )
    with col_m2:
        fps = st.number_input("抽帧帧率 (fps)", min_value=0.2, max_value=2.0, value=1.0, step=0.2, disabled=(mode != "visual"))
    with col_m3:
        force_analysis = st.checkbox("强制重跑全部步骤", value=False)

    if mode == "visual":
        if state.video.local_video_path and Path(state.video.local_video_path).is_file():
            st.caption(f"已绑定本地视频：`{state.video.local_video_path}`")
        uploaded_v = st.file_uploader("上传/替换待逐帧拆解的视频文件", type=["mp4", "mov", "mkv"], key="analyze_vid_upload")
        if uploaded_v:
            saved_v = store.save_bytes(state.project_id, "source", f"video_{int(time.time())}_{uploaded_v.name}", uploaded_v.read())
            state.video.local_video_path = saved_v
            state.video.duration_ms = LocalVideoSource.probe_duration_ms(saved_v)
            store.save_state(state)
            st.success(f"已保存本地视频：{os.path.basename(saved_v)}")

    if st.button("🚀 运行 / 续跑爆款拆解", type="primary"):
        progress_box = st.empty()
        try:
            llm = ProviderRegistry.get_llm(llm_provider)
            vision = ProviderRegistry.get_vision(vision_provider) if mode == "visual" else None
            runner = PipelineRunner(store=store, llm=llm, vision=vision)
            with st.spinner("正在执行爆款拆解管线（每完成一步自动落盘）..."):
                runner.run_analysis(
                    state=state,
                    mode=mode,
                    fps=float(fps),
                    force=force_analysis,
                    on_progress=lambda step, msg: progress_box.info(f"⏳ {msg}"),
                )
            progress_box.success("✅ 爆款拆解 4 步全部完成并已自动落盘！")
            st.rerun()
        except Exception as e:
            st.error(f"拆解执行失败（前序已完成步骤已自动保存，可直接点按钮续跑）：{e}")

    render_analysis_result(state.analysis)

    # ==================== 阶段 B：视觉基因 + 同风格改写 + 结构化分镜 ====================
    st.divider()
    st.subheader("阶段二：参考图视觉基因提取与同风格剧本改写")

    if state.step_status.get("director_output") != StepStatus.COMPLETED and not state.analysis.script_analysis:
        st.info("请先完成上方「阶段一：爆款拆解」，再进行同风格剧本改写。")
        return

    c_ref1, c_ref2 = st.columns([1, 2])
    with c_ref1:
        uploaded_img = st.file_uploader("上传新主体参考图（自动落盘 refs/）", type=["png", "jpg", "jpeg", "webp"], key="ref_img_up")
        if state.rewrite.reference_image_path and Path(state.rewrite.reference_image_path).is_file():
            st.image(state.rewrite.reference_image_path, caption="当前已保存参考图", use_container_width=True)
    with c_ref2:
        manual_desc = st.text_area(
            "主体视觉描述（可留空自动由视觉模型提取，或直接手动填写/修改）",
            value=state.rewrite.visual_dna or "",
            height=180,
            placeholder="上传参考图后自动提取七维 Visual DNA，也可直接输入产品/人物外观描述...",
        )
        force_rewrite = st.checkbox("强制重新生成改写剧本与分镜", value=False)

    if st.button("✨ 执行同风格改写并提取结构化分镜", type="primary"):
        progress_box = st.empty()
        try:
            llm = ProviderRegistry.get_llm(llm_provider)
            vision = ProviderRegistry.get_vision(vision_provider) if (uploaded_img and not manual_desc.strip()) else None
            runner = PipelineRunner(store=store, llm=llm, vision=vision)

            img_bytes = uploaded_img.read() if uploaded_img else None
            img_name = uploaded_img.name if uploaded_img else "reference.png"
            mime = uploaded_img.type if uploaded_img else "image/png"

            with st.spinner("正在执行风格改写与结构化分镜提炼..."):
                runner.run_rewrite(
                    state=state,
                    ref_image_bytes=img_bytes,
                    ref_image_filename=img_name,
                    ref_mime_type=mime,
                    manual_description=manual_desc if manual_desc.strip() != (state.rewrite.visual_dna or "").strip() else "",
                    force=force_rewrite,
                    on_progress=lambda step, msg: progress_box.info(f"⏳ {msg}"),
                )
            progress_box.success(f"✅ 改写完成！已提炼 {len(state.rewrite.shots)} 个结构化分镜。")
            st.rerun()
        except Exception as e:
            st.error(f"风格改写失败：{e}")

    if state.rewrite.rewrite_script:
        with st.expander("🧬 同风格复刻剧本", expanded=True):
            st.markdown(state.rewrite.rewrite_script)

    if state.rewrite.shots:
        st.markdown(f"#### 📋 结构化分镜提示词列表（共 {len(state.rewrite.shots)} 镜，可编辑保存）")
        edited_shots = []
        for s in state.rewrite.shots:
            with st.expander(f"镜头 {s.shot_id}｜{s.title} ({s.time_range or '未标注时长'})", expanded=False):
                vp = st.text_area("绘图提示词 (visual_prompt)", value=s.visual_prompt, key=f"vp_{state.project_id}_{s.shot_id}", height=90)
                vid_p = st.text_area("视频运镜提示词 (video_prompt)", value=s.video_prompt, key=f"vidp_{state.project_id}_{s.shot_id}", height=70)
                edited_shots.append(
                    ShotPrompt(
                        shot_id=s.shot_id,
                        title=s.title,
                        time_range=s.time_range,
                        visual_prompt=vp,
                        video_prompt=vid_p,
                        narration=s.narration,
                        camera=s.camera,
                    )
                )
        if st.button("💾 保存分镜提示词修改"):
            state.rewrite.shots = edited_shots
            store.save_state(state)
            st.success("✅ 分镜提示词修改已持久化，可前往 **「🎬 分镜生图与生视频」** 开始生产素材。")
