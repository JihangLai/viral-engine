# -*- coding: utf-8 -*-
"""
火山引擎 (Volcengine / Ark) AI Provider 实现
- VolcengineLLMProvider: 豆包大语言模型 (Chat Completions + 自动指数退避重试)
- VolcengineVisionProvider: 豆包多模态视觉模型
- VolcengineImageProvider: Seedream 图片生成 (修复旧版 IMAGE_GEN_MODEL 未导入及硬编码问题)
- VolcengineVideoProvider: Seedance 异步任务视频生成 (/contents/generations/tasks)
"""
import base64
import logging
from typing import Any, Dict, List, Optional

import requests
from openai import OpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config.secrets import (
    DOUBAO_API_KEY,
    DOUBAO_BASE_URL,
    DOUBAO_MODEL,
    IMAGE_GEN_API_KEY,
    IMAGE_GEN_BASE_URL,
    IMAGE_GEN_MODEL,
    VIDEO_GEN_API_KEY,
    VIDEO_GEN_BASE_URL,
    VIDEO_GEN_MODEL,
)
from src.domain.models import StepStatus
from src.providers.base import (
    AsyncVideoProvider,
    ImageGenOutput,
    ImageProvider,
    LLMProvider,
    ProviderError,
    VideoTaskResult,
    VisionProvider,
)

logger = logging.getLogger(__name__)


class VolcengineLLMProvider(LLMProvider):
    provider_name = "volcengine"

    def __init__(self, api_key: str = "", base_url: str = "", model: str = ""):
        self.api_key = api_key or DOUBAO_API_KEY
        self.base_url = base_url or DOUBAO_BASE_URL
        self.model = model or DOUBAO_MODEL
        if not self.api_key:
            raise ProviderError("DOUBAO_API_KEY 未配置，请检查 .env 文件。")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((ConnectionError, TimeoutError)),
        reraise=True,
    )
    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = self.client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content
            if not content:
                raise ProviderError("火山引擎 LLM 返回空内容")
            return content.strip()
        except (ConnectionError, TimeoutError):
            raise
        except Exception as e:
            msg = str(e)
            if "RateLimitError" in msg or "429" in msg:
                logger.warning("Volcengine LLM rate limited, retrying: %s", msg)
                raise ConnectionError(msg) from e
            raise ProviderError(f"火山引擎 LLM 调用失败: {msg}") from e


class VolcengineVisionProvider(VisionProvider):
    provider_name = "volcengine"

    def __init__(self, api_key: str = "", base_url: str = "", model: str = ""):
        self.api_key = api_key or DOUBAO_API_KEY
        self.base_url = base_url or DOUBAO_BASE_URL
        self.model = model or DOUBAO_MODEL
        if not self.api_key:
            raise ProviderError("DOUBAO_API_KEY 未配置，无法调用视觉模型。")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def analyze_image(
        self,
        image_bytes: bytes,
        user_prompt: str,
        system_prompt: str = "",
        mime_type: str = "image/jpeg",
    ) -> str:
        if mime_type not in ("image/jpeg", "image/png", "image/webp", "image/gif"):
            mime_type = "image/jpeg"
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                ],
            }
        )
        try:
            resp = self.client.chat.completions.create(model=self.model, messages=messages)
            content = resp.choices[0].message.content
            if not content:
                raise ProviderError("视觉模型返回空内容")
            return content.strip()
        except Exception as e:
            raise ProviderError(f"视觉分析失败: {e}") from e


class VolcengineImageProvider(ImageProvider):
    provider_name = "volcengine"

    def __init__(self, api_key: str = "", base_url: str = "", model: str = ""):
        self.api_key = api_key or IMAGE_GEN_API_KEY
        self.base_url = base_url or IMAGE_GEN_BASE_URL
        self.model = model or IMAGE_GEN_MODEL or "doubao-seedream-3-0-t2i-250415"
        if not self.api_key:
            raise ProviderError("IMAGE_GEN_API_KEY 未配置，无法调用生图模型。")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def generate_image(
        self,
        prompt: str,
        size: str = "2048x2048",
        ref_image_bytes: Optional[bytes] = None,
        **kwargs,
    ) -> ImageGenOutput:
        model = kwargs.get("model") or self.model
        extra_body: Dict[str, Any] = {}
        if ref_image_bytes:
            b64 = base64.b64encode(ref_image_bytes).decode("utf-8")
            extra_body["image"] = f"data:image/png;base64,{b64}"
        try:
            resp = self.client.images.generate(
                model=model,
                prompt=prompt,
                size=size,
                quality=kwargs.get("quality", "standard"),
                n=1,
                extra_body=extra_body or None,
            )
            item = resp.data[0]
            return ImageGenOutput(
                ok=True,
                url=getattr(item, "url", None),
                b64_json=getattr(item, "b64_json", None),
                provider=self.provider_name,
                model=model,
            )
        except Exception as e:
            err_msg = str(e)
            if "ClosedEndpoint" in err_msg:
                err_msg = f"火山方舟模型端点 '{model}' 已关闭或未开通，请在 .env 更新 IMAGE_GEN_MODEL 或切换 Provider。"
            return ImageGenOutput(
                ok=False,
                provider=self.provider_name,
                model=model,
                error=err_msg,
            )


class VolcengineVideoProvider(AsyncVideoProvider):
    """
    火山方舟 Seedance 异步视频生成适配器：
    使用 Ark 标准任务接口 POST /contents/generations/tasks + GET /contents/generations/tasks/{id}。
    """

    provider_name = "volcengine"

    def __init__(self, api_key: str = "", base_url: str = "", model: str = ""):
        self.api_key = api_key or VIDEO_GEN_API_KEY
        self.base_url = (base_url or VIDEO_GEN_BASE_URL).rstrip("/")
        self.model = model or VIDEO_GEN_MODEL
        if not self.api_key:
            raise ProviderError("VIDEO_GEN_API_KEY 未配置，无法调用视频生成模型。")

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def submit_video_task(
        self,
        prompt: str,
        image_url: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        **kwargs,
    ) -> VideoTaskResult:
        model = kwargs.get("model") or self.model
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        if image_url:
            content.append({"type": "image_url", "image_url": {"url": image_url}})
        elif image_bytes:
            b64 = base64.b64encode(image_bytes).decode("utf-8")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

        payload: Dict[str, Any] = {"model": model, "content": content}
        url = f"{self.base_url}/contents/generations/tasks"
        try:
            resp = requests.post(url, headers=self._headers(), json=payload, timeout=30)
            data = resp.json() if resp.content else {}
            if resp.status_code >= 400:
                err = data.get("error", {}).get("message") if isinstance(data, dict) else resp.text
                return VideoTaskResult(
                    status=StepStatus.FAILED,
                    provider=self.provider_name,
                    model=model,
                    error=f"提交视频任务失败 ({resp.status_code}): {err}",
                    raw=data if isinstance(data, dict) else None,
                )
            task_id = str(data.get("id") or data.get("task_id") or "")
            return VideoTaskResult(
                task_id=task_id,
                status=StepStatus.RUNNING if task_id else StepStatus.FAILED,
                provider=self.provider_name,
                model=model,
                error=None if task_id else f"响应缺少 task_id: {data}",
                raw=data if isinstance(data, dict) else None,
            )
        except Exception as e:
            return VideoTaskResult(
                status=StepStatus.FAILED,
                provider=self.provider_name,
                model=model,
                error=f"视频任务提交异常: {e}",
            )

    def poll_video_task(self, task_id: str) -> VideoTaskResult:
        url = f"{self.base_url}/contents/generations/tasks/{task_id}"
        try:
            resp = requests.get(url, headers=self._headers(), timeout=30)
            data = resp.json() if resp.content else {}
            if resp.status_code >= 400:
                err = data.get("error", {}).get("message") if isinstance(data, dict) else resp.text
                return VideoTaskResult(
                    task_id=task_id,
                    status=StepStatus.FAILED,
                    provider=self.provider_name,
                    model=self.model,
                    error=f"查询视频任务失败 ({resp.status_code}): {err}",
                    raw=data if isinstance(data, dict) else None,
                )
            raw_status = str(data.get("status", "")).lower()
            if raw_status in ("succeeded", "completed", "success"):
                content = data.get("content") or {}
                video_url = content.get("video_url") or data.get("video_url")
                return VideoTaskResult(
                    task_id=task_id,
                    status=StepStatus.COMPLETED,
                    video_url=video_url,
                    provider=self.provider_name,
                    model=self.model,
                    raw=data,
                )
            if raw_status in ("failed", "cancelled", "canceled", "expired"):
                err = data.get("error", {}).get("message") if isinstance(data.get("error"), dict) else data.get("error")
                return VideoTaskResult(
                    task_id=task_id,
                    status=StepStatus.FAILED,
                    provider=self.provider_name,
                    model=self.model,
                    error=str(err or f"视频任务状态: {raw_status}"),
                    raw=data,
                )
            return VideoTaskResult(
                task_id=task_id,
                status=StepStatus.RUNNING,
                provider=self.provider_name,
                model=self.model,
                raw=data,
            )
        except Exception as e:
            return VideoTaskResult(
                task_id=task_id,
                status=StepStatus.FAILED,
                provider=self.provider_name,
                model=self.model,
                error=f"轮询视频任务异常: {e}",
            )
