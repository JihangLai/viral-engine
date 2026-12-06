# -*- coding: utf-8 -*-
"""
领域模型层 (Domain Layer)
使用 Pydantic v2 定义各环节强类型数据契约，消除模块间脆弱的自然语言与隐式字典传递。
"""
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class VideoItem(BaseModel):
    """统一的视频元数据契约（兼容 CLI / 爬虫 CSV / 本地上传）。"""

    aweme_id: str = ""
    title: str = "未命名视频"
    video_url: str = ""
    tags: str = ""
    heat: int = 0
    duration_ms: int = 0
    high_quality_text: str = ""
    local_video_path: str = ""
    source: str = "unknown"  # douyin_cli | douyin_crawler | csv | local_video
    extra: Dict[str, Any] = Field(default_factory=dict)

    @property
    def duration_sec(self) -> int:
        if self.duration_ms and self.duration_ms > 0:
            return max(1, int(round(self.duration_ms / 1000)))
        return 0

    @property
    def duration_str(self) -> str:
        sec = self.duration_sec
        if sec <= 0:
            return "未知"  # 0 不是 0 秒，是没拿到时长；别再显示误导人的 00:00
        return f"{sec // 60:02d}:{sec % 60:02d}"


class ViralAnalysisReport(BaseModel):
    """结构化爆款八维评估报告（与 VIRAL_ANALYSIS Prompt 对齐）。"""

    is_viral_candidate: bool = False
    viral_reasons: List[Dict[str, Any]] = Field(default_factory=list)
    retention_mechanics: List[Dict[str, Any]] = Field(default_factory=list)
    hook_blueprints: List[Dict[str, Any]] = Field(default_factory=list)
    emotion_curve: Dict[str, Any] = Field(default_factory=dict)
    copywriting_essence: List[str] = Field(default_factory=list)
    editing_essence: List[str] = Field(default_factory=list)
    do_not_copy: List[str] = Field(default_factory=list)
    portable_playbook: Dict[str, Any] = Field(default_factory=dict)


class AnalysisResult(BaseModel):
    """爆款拆解阶段的完整产出。"""

    mode: str = "text"  # text | visual
    plot_record: str = ""
    script_analysis: str = ""
    viral_analysis_raw: str = ""
    viral_analysis: Optional[ViralAnalysisReport] = None
    director_output: str = ""
    frame_paths: List[str] = Field(default_factory=list)
    frame_descriptions: List[str] = Field(default_factory=list)


class ShotPrompt(BaseModel):
    """单个分镜的结构化提示词契约（取代脆弱的正则解析）。"""

    shot_id: int
    title: str = ""
    time_range: str = ""
    visual_prompt: str = ""
    video_prompt: str = ""
    narration: str = ""
    camera: str = ""


class RewriteResult(BaseModel):
    """同风格剧本改写与分镜提示词提取产出。"""

    reference_image_path: str = ""
    visual_dna: str = ""
    rewrite_script: str = ""
    shots: List[ShotPrompt] = Field(default_factory=list)


class ShotAsset(BaseModel):
    """单个分镜的图片与视频生成资产记录（支持本地持久化路径）。"""

    shot_id: int
    prompt: str = ""
    video_prompt: str = ""
    image_url: Optional[str] = None
    local_image_path: Optional[str] = None
    image_provider: str = ""
    image_error: Optional[str] = None
    video_url: Optional[str] = None
    local_video_path: Optional[str] = None
    video_task_id: Optional[str] = None
    video_provider: str = ""
    video_status: StepStatus = StepStatus.PENDING
    video_error: Optional[str] = None
    updated_at: str = Field(default_factory=now_iso)


class ProjectState(BaseModel):
    """一次完整爆款复刻工作流的持久化项目状态根对象。"""

    project_id: str
    created_at: str = Field(default_factory=now_iso)
    updated_at: str = Field(default_factory=now_iso)
    video: VideoItem
    step_status: Dict[str, StepStatus] = Field(
        default_factory=lambda: {
            "plot_record": StepStatus.PENDING,
            "script_analysis": StepStatus.PENDING,
            "viral_analysis": StepStatus.PENDING,
            "director_output": StepStatus.PENDING,
            "visual_dna": StepStatus.PENDING,
            "style_rewrite": StepStatus.PENDING,
            "shot_prompts": StepStatus.PENDING,
            "image_generation": StepStatus.PENDING,
            "video_generation": StepStatus.PENDING,
        }
    )
    analysis: AnalysisResult = Field(default_factory=AnalysisResult)
    rewrite: RewriteResult = Field(default_factory=RewriteResult)
    assets: List[ShotAsset] = Field(default_factory=list)
    last_error: str = ""

    def mark_step(self, step_name: str, status: StepStatus, error: str = "") -> None:
        self.step_status[step_name] = status
        self.updated_at = now_iso()
        if error:
            self.last_error = f"[{step_name}] {error}"
        elif status == StepStatus.COMPLETED:
            self.last_error = ""
