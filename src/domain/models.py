# -*- coding: utf-8 -*-
"""
领域模型层 (Domain Layer)
使用 Pydantic v2 定义抖音视频元数据与 ReAct 拆解智能体结果的强类型契约。
"""
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class AgentCallMode(str, Enum):
    """智能体大模型调用方式：直接写入 API 或使用 Muse 兼容接口调用。"""

    API = "api"
    MUSE = "muse"


class VideoItem(BaseModel):
    """统一的抖音视频元数据契约（兼容开放 CLI / Playwright 爬虫 CSV / 链接直提）。"""

    aweme_id: str = ""
    title: str = "未命名视频"
    video_url: str = ""
    tags: str = ""
    heat: int = 0
    duration_ms: int = 0
    high_quality_text: str = ""
    source: str = "unknown"  # douyin_cli | douyin_crawler | csv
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
            return "未知"
        return f"{sec // 60:02d}:{sec % 60:02d}"


class AgentStepTrace(BaseModel):
    """记录 ReAct 智能体单步推理轨迹（Action / Action Input / Observation）。"""

    step: int
    tool: str = ""
    tool_input: str = ""
    log: str = ""
    observation: str = ""


class AgentRunResult(BaseModel):
    """LangChain ReAct 视频拆解智能体的标准化输出结果。"""

    query: str
    final_answer: str
    mode: AgentCallMode
    model: str = ""
    base_url: str = ""
    created_at: str = Field(default_factory=now_iso)
    video: Optional[VideoItem] = None
    steps: List[AgentStepTrace] = Field(default_factory=list)
    raw_output: Dict[str, Any] = Field(default_factory=dict)
