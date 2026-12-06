# -*- coding: utf-8 -*-
"""
Muse 引擎即插即用适配器 (Muse Provider)
支持通过 .env 配置无缝接入 Muse 的文本、视觉、生图与异步生视频能力：
- MUSE_API_KEY
- MUSE_BASE_URL
- MUSE_LLM_MODEL / MUSE_VISION_MODEL / MUSE_IMAGE_MODEL / MUSE_VIDEO_MODEL
- MUSE_VIDEO_SUBMIT_PATH (默认 /videos/generations)
- MUSE_VIDEO_POLL_PATH   (默认 /videos/generations/{task_id})
"""
import base64
import os
from typing import Any, Dict, List, Optional

import requests
from openai import OpenAI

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


def _muse_cfg(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


class MuseLLMProvider(LLMProvider):
    provider_name = "muse"

    def __init__(self, api_key: str = "", base_url: str = "", model: str = ""):
        self.api_key = api_key or _muse_cfg("MUSE_API_KEY")
        self.base_url = base_url or _muse_cfg("MUSE_BASE_URL")
        self.model = model or _muse_cfg("MUSE_LLM_MODEL")
        if not self.api_key or not self.base_url:
            raise ProviderError("请在 .env 中配置 MUSE_API_KEY 与 MUSE_BASE_URL 后再启用 Muse。")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = self.client.chat.completions.create(**kwargs)
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            raise ProviderError(f"Muse LLM 调用失败: {e}") from e


class MuseVisionProvider(VisionProvider):
    provider_name = "muse"

    def __init__(self, api_key: str = "", base_url: str = "", model: str = ""):
        self.api_key = api_key or _muse_cfg("MUSE_API_KEY")
        self.base_url = base_url or _muse_cfg("MUSE_BASE_URL")
        self.model = model or _muse_cfg("MUSE_VISION_MODEL") or _muse_cfg("MUSE_LLM_MODEL")
        if not self.api_key or not self.base_url:
            raise ProviderError("请在 .env 中配置 MUSE_API_KEY 与 MUSE_BASE_URL。")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def analyze_image(
        self,
        image_bytes: bytes,
        user_prompt: str,
        system_prompt: str = "",
        mime_type: str = "image/jpeg",
    ) -> str:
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
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            raise ProviderError(f"Muse 视觉分析失败: {e}") from e


class MuseImageProvider(ImageProvider):
    provider_name = "muse"

    def __init__(self, api_key: str = "", base_url: str = "", model: str = ""):
        self.api_key = api_key or _muse_cfg("MUSE_API_KEY")
        self.base_url = base_url or _muse_cfg("MUSE_BASE_URL")
        self.model = model or _muse_cfg("MUSE_IMAGE_MODEL")
        if not self.api_key or not self.base_url:
            raise ProviderError("请在 .env 中配置 MUSE_API_KEY 与 MUSE_BASE_URL。")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def generate_image(
        self,
        prompt: str,
        size: str = "1024x1024",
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
            return ImageGenOutput(ok=False, provider=self.provider_name, model=model, error=f"Muse 生图失败: {e}")


class MuseVideoProvider(AsyncVideoProvider):
    """Muse 异步视频任务适配器（可按实际 Muse 接口路径自定义提交与轮询端点）。"""

    provider_name = "muse"

    def __init__(self, api_key: str = "", base_url: str = "", model: str = ""):
        self.api_key = api_key or _muse_cfg("MUSE_API_KEY")
        self.base_url = (base_url or _muse_cfg("MUSE_BASE_URL")).rstrip("/")
        self.model = model or _muse_cfg("MUSE_VIDEO_MODEL")
        self.submit_path = _muse_cfg("MUSE_VIDEO_SUBMIT_PATH", "/videos/generations")
        self.poll_path = _muse_cfg("MUSE_VIDEO_POLL_PATH", "/videos/generations/{task_id}")
        if not self.api_key or not self.base_url:
            raise ProviderError("请在 .env 中配置 MUSE_API_KEY 与 MUSE_BASE_URL。")

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def submit_video_task(
        self,
        prompt: str,
        image_url: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        **kwargs,
    ) -> VideoTaskResult:
        payload: Dict[str, Any] = {"model": kwargs.get("model") or self.model, "prompt": prompt}
        if image_url:
            payload["image_url"] = image_url
        elif image_bytes:
            payload["image"] = f"data:image/png;base64,{base64.b64encode(image_bytes).decode('utf-8')}"
        try:
            resp = requests.post(f"{self.base_url}{self.submit_path}", headers=self._headers(), json=payload, timeout=30)
            data = resp.json() if resp.content else {}
            if resp.status_code >= 400:
                return VideoTaskResult(
                    status=StepStatus.FAILED,
                    provider=self.provider_name,
                    model=self.model,
                    error=f"Muse 视频任务提交失败 ({resp.status_code}): {data}",
                    raw=data if isinstance(data, dict) else None,
                )
            direct_url = data.get("video_url") or (data.get("data") or {}).get("video_url") if isinstance(data, dict) else None
            if direct_url:
                return VideoTaskResult(
                    task_id=str(data.get("id") or data.get("task_id") or "sync"),
                    status=StepStatus.COMPLETED,
                    video_url=direct_url,
                    provider=self.provider_name,
                    model=self.model,
                    raw=data,
                )
            task_id = str(data.get("task_id") or data.get("id") or (data.get("data") or {}).get("task_id") or "")
            return VideoTaskResult(
                task_id=task_id,
                status=StepStatus.RUNNING if task_id else StepStatus.FAILED,
                provider=self.provider_name,
                model=self.model,
                error=None if task_id else f"Muse 响应缺少 task_id: {data}",
                raw=data if isinstance(data, dict) else None,
            )
        except Exception as e:
            return VideoTaskResult(status=StepStatus.FAILED, provider=self.provider_name, model=self.model, error=str(e))

    def poll_video_task(self, task_id: str) -> VideoTaskResult:
        url = f"{self.base_url}{self.poll_path.format(task_id=task_id)}"
        try:
            resp = requests.get(url, headers=self._headers(), timeout=30)
            data = resp.json() if resp.content else {}
            if resp.status_code >= 400:
                return VideoTaskResult(
                    task_id=task_id,
                    status=StepStatus.FAILED,
                    provider=self.provider_name,
                    model=self.model,
                    error=f"Muse 查询失败 ({resp.status_code}): {data}",
                )
            inner = data.get("data") if isinstance(data.get("data"), dict) else data
            st = str(inner.get("status", "")).lower()
            if st in ("succeeded", "completed", "success", "done"):
                return VideoTaskResult(
                    task_id=task_id,
                    status=StepStatus.COMPLETED,
                    video_url=inner.get("video_url") or inner.get("url"),
                    provider=self.provider_name,
                    model=self.model,
                    raw=data,
                )
            if st in ("failed", "error", "canceled", "cancelled"):
                return VideoTaskResult(
                    task_id=task_id,
                    status=StepStatus.FAILED,
                    provider=self.provider_name,
                    model=self.model,
                    error=str(inner.get("error") or inner.get("message") or st),
                    raw=data,
                )
            return VideoTaskResult(task_id=task_id, status=StepStatus.RUNNING, provider=self.provider_name, model=self.model, raw=data)
        except Exception as e:
            return VideoTaskResult(task_id=task_id, status=StepStatus.FAILED, provider=self.provider_name, model=self.model, error=str(e))
