# -*- coding: utf-8 -*-
"""
工作流编排引擎 (PipelineRunner)
特性：
- 统一编排「拆解 -> 视觉DNA -> 风格改写 -> 分镜提炼 -> 并发生图 -> 异步生视频」全链路
- 步骤级状态机与原子持久化（ProjectStore），天然支持断点续传与单步重跑
- 彻底与 UI 框架解耦，支持在 Streamlit / CLI / 单元测试中直接运行
"""
from pathlib import Path
from typing import Callable, List, Optional

from src.domain.models import ProjectState, ShotAsset, StepStatus
from src.pipeline.analyzer import VideoAnalyzerStage
from src.pipeline.media_generator import MediaGeneratorStage
from src.pipeline.rewriter import StyleRewriterStage
from src.providers.base import AsyncVideoProvider, ImageProvider, LLMProvider, VisionProvider
from src.sources.local_video import LocalVideoSource
from src.storage.project_store import ProjectStore

ProgressCallback = Callable[[str, str], None]


class PipelineRunner:
    def __init__(
        self,
        store: ProjectStore,
        llm: Optional[LLMProvider] = None,
        vision: Optional[VisionProvider] = None,
        image: Optional[ImageProvider] = None,
        video: Optional[AsyncVideoProvider] = None,
    ):
        self.store = store
        self.llm = llm
        self.vision = vision
        self.image = image
        self.video = video

    @staticmethod
    def _notify(cb: Optional[ProgressCallback], step: str, msg: str) -> None:
        if cb:
            cb(step, msg)

    def run_analysis(
        self,
        state: ProjectState,
        mode: str = "text",
        fps: float = 1.0,
        force: bool = False,
        on_progress: Optional[ProgressCallback] = None,
    ) -> ProjectState:
        """
        运行爆款拆解 4 步（支持断点续传：已完成步骤默认跳过，force=True 可强制重跑）。
        mode='text' 使用元数据+官方高质量文本；mode='visual' 先抽帧再逐帧视觉识别。
        """
        if not self.llm:
            raise RuntimeError("运行拆解管线需要配置 LLMProvider")
        stage = VideoAnalyzerStage(llm=self.llm, vision=self.vision)
        state.analysis.mode = mode

        # 准备剧情整理输入
        if mode == "visual":
            if not state.video.local_video_path:
                raise ValueError("视觉拆解模式需要提供本地视频文件路径 (video.local_video_path)")
            if force or not state.analysis.frame_descriptions:
                self._notify(on_progress, "frames", "正在使用 ffmpeg 抽取关键帧并逐帧视觉识别...")
                frames_dir = str(self.store.subdir(state.project_id, "frames"))
                frame_paths = LocalVideoSource.extract_frames(state.video.local_video_path, frames_dir, fps=fps)
                if not frame_paths:
                    raise RuntimeError("无法提取视频帧，请确认 ffmpeg 可用且视频有效。")
                descriptions, frame_text = stage.describe_frames(frame_paths)
                state.analysis.frame_paths = frame_paths
                state.analysis.frame_descriptions = descriptions
                total_secs = len(descriptions)
                self.store.save_state(state)
            else:
                lines = [
                    f"时间范围：t={i}s~t={i+1}s\n画面视觉记录：\n{d}\n"
                    for i, d in enumerate(state.analysis.frame_descriptions)
                ]
                frame_text = "\n".join(lines)
                total_secs = len(state.analysis.frame_descriptions)
        else:
            frame_text, total_secs = stage.build_text_input(state.video)

        # Step 1: 剧情整理
        if force or state.step_status.get("plot_record") != StepStatus.COMPLETED or not state.analysis.plot_record:
            state.mark_step("plot_record", StepStatus.RUNNING)
            self.store.save_state(state)
            self._notify(on_progress, "plot_record", "步骤 1/4：正在整理逐秒剧情记录...")
            try:
                state.analysis.plot_record = stage.run_plot_record(frame_text, total_seconds=total_secs)
                state.mark_step("plot_record", StepStatus.COMPLETED)
            except Exception as e:
                state.mark_step("plot_record", StepStatus.FAILED, str(e))
                self.store.save_state(state)
                raise
            self.store.save_state(state)

        # Step 2: 剧本结构拆解
        if force or state.step_status.get("script_analysis") != StepStatus.COMPLETED or not state.analysis.script_analysis:
            state.mark_step("script_analysis", StepStatus.RUNNING)
            self.store.save_state(state)
            self._notify(on_progress, "script_analysis", "步骤 2/4：正在拆解剧本结构与视听表现...")
            try:
                state.analysis.script_analysis = stage.run_script_analysis(state.analysis.plot_record)
                state.mark_step("script_analysis", StepStatus.COMPLETED)
            except Exception as e:
                state.mark_step("script_analysis", StepStatus.FAILED, str(e))
                self.store.save_state(state)
                raise
            self.store.save_state(state)

        # Step 3: 八维爆款分析 JSON
        if force or state.step_status.get("viral_analysis") != StepStatus.COMPLETED or not state.analysis.viral_analysis_raw:
            state.mark_step("viral_analysis", StepStatus.RUNNING)
            self.store.save_state(state)
            self._notify(on_progress, "viral_analysis", "步骤 3/4：正在执行八维爆款因子评估...")
            try:
                raw_json, report = stage.run_viral_analysis(
                    state.analysis.plot_record, state.analysis.script_analysis
                )
                state.analysis.viral_analysis_raw = raw_json
                state.analysis.viral_analysis = report
                state.mark_step("viral_analysis", StepStatus.COMPLETED)
            except Exception as e:
                state.mark_step("viral_analysis", StepStatus.FAILED, str(e))
                self.store.save_state(state)
                raise
            self.store.save_state(state)

        # Step 4: 编导分镜输出
        if force or state.step_status.get("director_output") != StepStatus.COMPLETED or not state.analysis.director_output:
            state.mark_step("director_output", StepStatus.RUNNING)
            self.store.save_state(state)
            self._notify(on_progress, "director_output", "步骤 4/4：正在生成编导脚本与 AI 分镜表...")
            try:
                state.analysis.director_output = stage.run_director_output(
                    state.analysis.plot_record,
                    state.analysis.script_analysis,
                    state.analysis.viral_analysis_raw,
                )
                state.mark_step("director_output", StepStatus.COMPLETED)
            except Exception as e:
                state.mark_step("director_output", StepStatus.FAILED, str(e))
                self.store.save_state(state)
                raise
            self.store.save_state(state)

        return state

    def run_rewrite(
        self,
        state: ProjectState,
        ref_image_bytes: Optional[bytes] = None,
        ref_image_filename: str = "reference.png",
        ref_mime_type: str = "image/png",
        manual_description: str = "",
        force: bool = False,
        on_progress: Optional[ProgressCallback] = None,
    ) -> ProjectState:
        """执行参考图视觉基因提取 -> 同风格剧本改写 -> 结构化分镜提示词提取。"""
        if not self.llm:
            raise RuntimeError("运行风格改写需要配置 LLMProvider")
        stage = StyleRewriterStage(llm=self.llm, vision=self.vision)

        # 保存参考图到本地 refs/（不再把大段 base64 塞进 JSON）
        if ref_image_bytes:
            saved_ref = self.store.save_bytes(state.project_id, "refs", ref_image_filename, ref_image_bytes)
            state.rewrite.reference_image_path = saved_ref
            self.store.save_state(state)

        # Step 5: 视觉 DNA 提取
        if manual_description.strip():
            state.rewrite.visual_dna = manual_description.strip()
            state.mark_step("visual_dna", StepStatus.COMPLETED)
            self.store.save_state(state)
        elif ref_image_bytes and (force or state.step_status.get("visual_dna") != StepStatus.COMPLETED or not state.rewrite.visual_dna):
            state.mark_step("visual_dna", StepStatus.RUNNING)
            self.store.save_state(state)
            self._notify(on_progress, "visual_dna", "正在提取参考图七维视觉基因 (Visual DNA)...")
            try:
                state.rewrite.visual_dna = stage.extract_visual_dna(ref_image_bytes, mime_type=ref_mime_type)
                state.mark_step("visual_dna", StepStatus.COMPLETED)
            except Exception as e:
                state.mark_step("visual_dna", StepStatus.FAILED, str(e))
                self.store.save_state(state)
                raise
            self.store.save_state(state)

        visual_desc = state.rewrite.visual_dna or "未提供参考图，请保持主体风格统一"

        # Step 6: 同风格剧本改写
        if force or state.step_status.get("style_rewrite") != StepStatus.COMPLETED or not state.rewrite.rewrite_script:
            state.mark_step("style_rewrite", StepStatus.RUNNING)
            self.store.save_state(state)
            self._notify(on_progress, "style_rewrite", "正在生成同风格复刻剧本...")
            try:
                state.rewrite.rewrite_script = stage.generate_rewrite_script(state.analysis, visual_desc)
                state.mark_step("style_rewrite", StepStatus.COMPLETED)
            except Exception as e:
                state.mark_step("style_rewrite", StepStatus.FAILED, str(e))
                self.store.save_state(state)
                raise
            self.store.save_state(state)

        # Step 7: 结构化分镜提示词提取
        if force or state.step_status.get("shot_prompts") != StepStatus.COMPLETED or not state.rewrite.shots:
            state.mark_step("shot_prompts", StepStatus.RUNNING)
            self.store.save_state(state)
            self._notify(on_progress, "shot_prompts", "正在提炼结构化分镜绘图与视频提示词...")
            try:
                state.rewrite.shots = stage.extract_structured_shots(state.rewrite.rewrite_script, visual_desc)
                state.mark_step("shot_prompts", StepStatus.COMPLETED)
            except Exception as e:
                state.mark_step("shot_prompts", StepStatus.FAILED, str(e))
                self.store.save_state(state)
                raise
            self.store.save_state(state)

        return state

    def run_images(
        self,
        state: ProjectState,
        size: str = "2048x2048",
        max_workers: int = 3,
        use_reference_image: bool = True,
        only_missing: bool = False,
        on_shot_done: Optional[Callable[[ShotAsset], None]] = None,
    ) -> List[ShotAsset]:
        """并发生成全部分镜图并自动落盘。"""
        gen = MediaGeneratorStage(store=self.store, image_provider=self.image)
        ref_bytes = None
        if use_reference_image and state.rewrite.reference_image_path:
            p = Path(state.rewrite.reference_image_path)
            if p.is_file():
                ref_bytes = p.read_bytes()

        state.mark_step("image_generation", StepStatus.RUNNING)
        self.store.save_state(state)
        assets = gen.generate_all_images(
            state=state,
            ref_image_bytes=ref_bytes,
            size=size,
            max_workers=max_workers,
            only_missing=only_missing,
            on_shot_done=on_shot_done,
        )
        all_ok = bool(assets) and all(not a.image_error for a in assets)
        state.mark_step(
            "image_generation",
            StepStatus.COMPLETED if all_ok else StepStatus.FAILED,
            "" if all_ok else "部分或全部分镜图生成失败",
        )
        self.store.save_state(state)
        return assets

    def run_single_image(
        self,
        state: ProjectState,
        shot_id: int,
        size: str = "2048x2048",
        use_reference_image: bool = True,
    ) -> ShotAsset:
        gen = MediaGeneratorStage(store=self.store, image_provider=self.image)
        shot = next((s for s in state.rewrite.shots if s.shot_id == shot_id), None)
        if not shot:
            raise ValueError(f"未找到分镜 shot_id={shot_id}")
        ref_bytes = None
        if use_reference_image and state.rewrite.reference_image_path:
            p = Path(state.rewrite.reference_image_path)
            if p.is_file():
                ref_bytes = p.read_bytes()
        return gen.generate_shot_image(state=state, shot=shot, ref_image_bytes=ref_bytes, size=size)

    def run_single_video(
        self,
        state: ProjectState,
        shot_id: int,
        prompt_override: str = "",
        use_generated_image: bool = True,
        poll_interval: float = 5.0,
        timeout_seconds: float = 300.0,
    ) -> ShotAsset:
        gen = MediaGeneratorStage(store=self.store, video_provider=self.video)
        state.mark_step("video_generation", StepStatus.RUNNING)
        self.store.save_state(state)
        asset = gen.generate_shot_video(
            state=state,
            shot_id=shot_id,
            prompt_override=prompt_override,
            use_generated_image=use_generated_image,
            poll_interval=poll_interval,
            timeout_seconds=timeout_seconds,
        )
        state.mark_step(
            "video_generation",
            StepStatus.COMPLETED if asset.video_status == StepStatus.COMPLETED else StepStatus.FAILED,
            asset.video_error or "",
        )
        self.store.save_state(state)
        return asset
