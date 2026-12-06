# -*- coding: utf-8 -*-
"""
AI 引擎适配层抽象基类 (Providers Layer)
将文本推理、视觉理解、分镜生图、异步生视频解耦为 4 个正交接口，
使火山引擎、Muse、OpenAI 或本地模型均可通过实现适配器即插即用。
"""
import json
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from pydantic import BaseModel

from src.domain.models import StepStatus


class ProviderError(Exception):
    """AI Provider 调用异常。"""


def strip_json_block(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


def parse_json_lenient(text: str) -> Any:
    """容错解析 LLM 输出的 JSON（自动剥离 Markdown 代码围栏与前后缀噪音）。"""
    raw = (text or "").strip()
    if not raw:
        raise ProviderError("LLM returned empty JSON content")
    for candidate in (raw, strip_json_block(raw)):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    # 尝试截取最外层 JSON 对象或数组
    for start_ch, end_ch in (("{", "}"), ("[", "]")):
        s_idx = raw.find(start_ch)
        e_idx = raw.rfind(end_ch)
        if s_idx != -1 and e_idx > s_idx:
            try:
                return json.loads(raw[s_idx : e_idx + 1])
            except json.JSONDecodeError:
                pass
    raise ProviderError(f"无法解析 JSON 输出: {raw[:200]}")


class ImageGenOutput(BaseModel):
    ok: bool = False
    url: Optional[str] = None
    b64_json: Optional[str] = None
    provider: str = ""
    model: str = ""
    error: Optional[str] = None


class VideoTaskResult(BaseModel):
    task_id: str = ""
    status: StepStatus = StepStatus.PENDING
    video_url: Optional[str] = None
    provider: str = ""
    model: str = ""
    error: Optional[str] = None
    raw: Optional[Dict[str, Any]] = None


class LLMProvider(ABC):
    provider_name: str = "base"

    @abstractmethod
    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str:
        raise NotImplementedError


class VisionProvider(ABC):
    provider_name: str = "base"

    @abstractmethod
    def analyze_image(
        self,
        image_bytes: bytes,
        user_prompt: str,
        system_prompt: str = "",
        mime_type: str = "image/jpeg",
    ) -> str:
        raise NotImplementedError


class ImageProvider(ABC):
    provider_name: str = "base"

    @abstractmethod
    def generate_image(
        self,
        prompt: str,
        size: str = "2048x2048",
        ref_image_bytes: Optional[bytes] = None,
        **kwargs,
    ) -> ImageGenOutput:
        raise NotImplementedError


class AsyncVideoProvider(ABC):
    """
    异步视频生成接口：
    标准范式为 submit_video_task -> poll_video_task，同时提供阻塞等待便捷方法 generate_video。
    """

    provider_name: str = "base"

    @abstractmethod
    def submit_video_task(
        self,
        prompt: str,
        image_url: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        **kwargs,
    ) -> VideoTaskResult:
        raise NotImplementedError

    @abstractmethod
    def poll_video_task(self, task_id: str) -> VideoTaskResult:
        raise NotImplementedError

    def generate_video(
        self,
        prompt: str,
        image_url: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        poll_interval: float = 5.0,
        timeout_seconds: float = 300.0,
        **kwargs,
    ) -> VideoTaskResult:
        submitted = self.submit_video_task(
            prompt=prompt, image_url=image_url, image_bytes=image_bytes, **kwargs
        )
        if submitted.status in (StepStatus.COMPLETED, StepStatus.FAILED) or not submitted.task_id:
            return submitted

        deadline = time.time() + timeout_seconds
        last = submitted
        while time.time() < deadline:
            time.sleep(poll_interval)
            last = self.poll_video_task(submitted.task_id)
            if last.status in (StepStatus.COMPLETED, StepStatus.FAILED):
                return last

        last.status = StepStatus.FAILED
        last.error = f"视频生成任务轮询超时（>{int(timeout_seconds)}s），task_id={submitted.task_id}"
        return last
