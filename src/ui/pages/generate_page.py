# -*- coding: utf-8 -*-
"""
页面 3：分镜生图与分镜生视频 (generate_page.py)
支持并发批量生图、单镜重绘、异步视频任务生成，所有生成资产自动落盘本地项目目录。
"""
from pathlib import Path

import streamlit as st

from src.domain.models import ProjectState, StepStatus
from src.pipeline.runner import PipelineRunner
from src.providers.registry import ProviderRegistry
from src.storage.project_store import ProjectStore
from src.ui.styles import load_image_for_display, render_project_banner


def render_generate_page(store: ProjectStore, state: ProjectState, image_provider: str, video_provider: str) -> None:
    st.header("🎬 分镜生图与分镜生视频")
    render_project_banner(state)
    st.divider()

    if not state.rewrite.shots:
        st.info("当前项目尚未提取结构化分镜列表，请先前往 **「🧠 爆款拆解与改写」** 完成风格改写与分镜提炼。")
        return

    # ==================== 批量并发生图控制栏 ====================
    st.subheader(f"🖼️ 分镜图片生成（当前引擎：`{image_provider}`）")
    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.5], vertical_alignment="bottom")
    with c1:
        img_size = st.selectbox("图片分辨率", ["2048x2048", "1024x1024", "1440x2560", "2560x1440"], index=0)
    with c2:
        max_workers = st.number_input("并发线程数", min_value=1, max_value=6, value=3)
    with c3:
        use_ref = st.checkbox("注入参考图约束", value=bool(state.rewrite.reference_image_path))
    with c4:
        only_missing = st.checkbox("仅补齐未成功分镜", value=True)

    if st.button("🚀 一键并发生成分镜图（自动落盘）", type="primary"):
        try:
            img_prov = ProviderRegistry.get_image(image_provider)
            runner = PipelineRunner(store=store, image=img_prov)
            with st.spinner("正在并发生成分镜图并下载到本地 images/ 目录..."):
                runner.run_images(
                    state=state,
                    size=img_size,
                    max_workers=int(max_workers),
                    use_reference_image=use_ref,
                    only_missing=only_missing,
                )
            st.success("✅ 批量生图执行完成！")
            st.rerun()
        except Exception as e:
            st.error(f"批量生图失败：{e}")

    st.divider()

    # 索引当前已生成资产
    asset_map = {a.shot_id: a for a in state.assets}

    for shot in state.rewrite.shots:
        asset = asset_map.get(shot.shot_id)
        with st.container(border=True):
            left, right = st.columns([1.1, 1.5])
            with left:
                st.markdown(f"**镜头 {shot.shot_id}**：{shot.title} `{shot.time_range}`")
                img_src = load_image_for_display(
                    asset.local_image_path if asset else None,
                    asset.image_url if asset else None,
                )
                if img_src:
                    st.image(img_src, caption=f"镜头 {shot.shot_id} ({'本地持久化' if asset and asset.local_image_path else '远端URL'})", use_container_width=True)
                else:
                    st.caption("尚未生成分镜图片")
                if asset and asset.image_error:
                    st.error(f"生图错误：{asset.image_error}")

                if st.button("🖼️ 生成 / 重绘本镜图片", key=f"gen_img_{state.project_id}_{shot.shot_id}"):
                    try:
                        img_prov = ProviderRegistry.get_image(image_provider)
                        runner = PipelineRunner(store=store, image=img_prov)
                        with st.spinner(f"正在生成镜头 {shot.shot_id} 图片..."):
                            runner.run_single_image(
                                state=state,
                                shot_id=shot.shot_id,
                                size=img_size,
                                use_reference_image=use_ref,
                            )
                        st.rerun()
                    except Exception as e:
                        st.error(f"单镜生图失败：{e}")

            with right:
                st.caption("绘图提示词")
                st.code(shot.visual_prompt, language=None)
                vid_prompt = st.text_area(
                    "视频运镜提示词",
                    value=(asset.video_prompt if asset and asset.video_prompt else shot.video_prompt) or shot.visual_prompt,
                    height=85,
                    key=f"vp_run_{state.project_id}_{shot.shot_id}",
                )
                use_i2v = st.checkbox(
                    "以本镜图片作为首帧 (I2V)",
                    value=bool(img_src),
                    key=f"i2v_{state.project_id}_{shot.shot_id}",
                )

                if st.button(f"🎬 生成视频（引擎：{video_provider}）", type="primary", key=f"gen_vid_{state.project_id}_{shot.shot_id}"):
                    try:
                        vid_prov = ProviderRegistry.get_video(video_provider)
                        runner = PipelineRunner(store=store, video=vid_prov)
                        with st.spinner(f"正在提交并轮询镜头 {shot.shot_id} 视频任务..."):
                            res_asset = runner.run_single_video(
                                state=state,
                                shot_id=shot.shot_id,
                                prompt_override=vid_prompt,
                                use_generated_image=use_i2v,
                            )
                        if res_asset.video_status == StepStatus.COMPLETED:
                            st.success(f"✅ 镜头 {shot.shot_id} 视频已生成并落盘！")
                        else:
                            st.error(f"视频生成失败：{res_asset.video_error}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"视频生成异常：{e}")

                if asset:
                    if asset.local_video_path and Path(asset.local_video_path).is_file():
                        st.video(asset.local_video_path)
                        st.caption(f"本地文件：`{asset.local_video_path}`")
                    elif asset.video_url:
                        st.video(asset.video_url)
                        st.caption(f"远端链接：{asset.video_url}")
                    elif asset.video_error:
                        st.error(f"视频错误：{asset.video_error}")
