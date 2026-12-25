# -*- coding: utf-8 -*-
"""
Gemini API 提示词生图适配模块（基于官方 google-genai SDK Interactions API）。

设计约束：
1. 所有 API Key 与模型名称均由 `.env` 或显式参数传入，源码严禁硬编码任何密钥或具体模型 ID；
2. 遵循官方 `google-genai` SDK `client.interactions.create` 规范，使用 `response_format` 精确控制
   `aspect_ratio`（默认 9:16 竖屏）与 `image_size`（默认 1K）；
3. 生成的参考图原子写入本地 `data/generated_images/` 目录（已被 `.gitignore` 忽略），
   同时支持在提示词中自动融合全片「全局一致性锚点」，确保跨镜头人物与场景统一。
"""
import base64
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import secrets

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GENERATED_IMAGES_DIR = PROJECT_ROOT / "data" / "generated_images"

ALLOWED_ASPECT_RATIOS = {
    "9:16",
    "16:9",
    "1:1",
    "3:4",
    "4:3",
    "2:3",
    "3:2",
    "4:5",
    "5:4",
    "21:9",
}
ALLOWED_IMAGE_SIZES = {"1K", "2K", "4K", "8K"}
MIME_TO_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
}
ASPECT_TO_OPENAI_SIZE = {
    "9:16": "1024x1792",
    "3:4": "1024x1792",
    "2:3": "1024x1792",
    "4:5": "1024x1792",
    "16:9": "1792x1024",
    "4:3": "1792x1024",
    "3:2": "1792x1024",
    "5:4": "1792x1024",
    "21:9": "1792x1024",
    "1:1": "1024x1024",
}


def _sanitize_error_text(err: Any, *secrets_to_mask: str) -> str:
    text = str(err or "").strip()
    for sec in secrets_to_mask:
        if sec and len(sec) >= 8:
            text = text.replace(sec, "[REDACTED]")
    text = re.sub(r"\bsk-[A-Za-z0-9_\-]{12,}\b", "[REDACTED]", text)
    text = re.sub(r"\bAIza[0-9A-Za-z_\-]{20,}\b", "[REDACTED]", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:420] + ("..." if len(text) > 420 else "")


class GeminiImageError(RuntimeError):
    """Gemini 提示词生图配置缺失、依赖未安装或生成失败时抛出。"""


def _sanitize_slug(raw: str, fallback: str = "shot", max_len: int = 24) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "", str(raw or "")).strip("_-")
    return cleaned[:max_len] if cleaned else fallback


def _clean_t2i_prompt(prompt_text: str) -> str:
    """清理提示词末尾的 Midjourney 风格 `--ar 9:16` 参数（画幅已由 response_format.aspect_ratio 精确控制）。"""
    text = (prompt_text or "").strip()
    return re.sub(r"\s*--ar\s+\S+\s*$", "", text, flags=re.IGNORECASE).strip()


def compose_t2i_prompt(
    t2i_prompt: str = "",
    global_anchors: str = "",
    extra_note: str = "",
    per_second: str = "",
) -> str:
    """优先使用专属「首帧生图提示词（T2I）」融合全局一致性锚点生成首帧参考图；缺省时回退使用逐秒拆解时间轴。"""
    base = _clean_t2i_prompt(t2i_prompt)
    timeline = (per_second or "").strip()

    parts: List[str] = []
    if base:
        parts.append(base)
    elif timeline:
        parts.append(
            "请严格依据以下逐秒拆解时间轴（聚焦第 1 秒初始画面的主体状态、服饰材质、构图景别、光影色调与环境置景）"
            "生成一张电影级高清静态首帧参考图（不要在画面中添加多余文字或时间轴标注）：\n"
            + timeline
        )
    else:
        raise GeminiImageError("首帧生图提示词与逐秒拆解时间轴不能同时为空。")

    anchors = (global_anchors or "").strip()
    if anchors:
        # 过滤非视觉元信息行（如总时长/镜头数）并剥离 Markdown 装饰符号，避免稀释图像主体权重
        compact_lines: List[str] = []
        for raw_line in anchors.splitlines():
            s = raw_line.strip()
            if not s or s.startswith("##") or "视频基础信息" in s:
                continue
            cleaned = re.sub(r"^[-\*\s]+", "", s)
            cleaned = cleaned.replace("**", "").replace("`", "").strip()
            if cleaned:
                compact_lines.append(cleaned)
        if compact_lines:
            parts.append("Visual consistency anchors:\n" + "\n".join(compact_lines[:4]))
    if (extra_note or "").strip():
        parts.append("Additional art direction:\n" + extra_note.strip())
    return "\n\n".join(parts)


def _extract_image_from_interaction(interaction: Any) -> Tuple[bytes, str, str]:
    """从 Interactions API 响应中提取生成的图片二进制、MIME 类型与可选伴随文本。"""
    caption = str(getattr(interaction, "output_text", "") or "").strip()

    # 1. 优先使用官方 SDK 便捷属性 output_image
    out_img = getattr(interaction, "output_image", None)
    if out_img is not None:
        raw_data = getattr(out_img, "data", None)
        mime = str(getattr(out_img, "mime_type", None) or "image/png").strip().lower()
        if raw_data:
            img_bytes = raw_data if isinstance(raw_data, (bytes, bytearray)) else base64.b64decode(raw_data)
            return bytes(img_bytes), mime, caption

    # 2. 兼容遍历 steps -> model_output -> content
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) != "model_output":
            continue
        for item in getattr(step, "content", None) or []:
            if getattr(item, "type", None) == "image" and getattr(item, "data", None):
                raw_data = item.data
                mime = str(getattr(item, "mime_type", None) or "image/png").strip().lower()
                img_bytes = raw_data if isinstance(raw_data, (bytes, bytearray)) else base64.b64decode(raw_data)
                return bytes(img_bytes), mime, caption

    # 3. 兼容部分版本返回的 outputs 列表
    for item in getattr(interaction, "outputs", None) or []:
        if getattr(item, "type", None) == "image" and getattr(item, "data", None):
            raw_data = item.data
            mime = str(getattr(item, "mime_type", None) or "image/png").strip().lower()
            img_bytes = raw_data if isinstance(raw_data, (bytes, bytearray)) else base64.b64decode(raw_data)
            return bytes(img_bytes), mime, caption

    raise GeminiImageError(
        f"模型未返回图像数据（可能触发安全过滤或模型不支持图像输出）。文本响应：{caption[:200] or '无'}"
    )


class GeminiImageGenerator:
    """首帧参考图生图客户端：支持 Google Gemini 官方协议与标准 OpenAI 兼容 /v1/images/generations 双协议。"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        aspect_ratio: Optional[str] = None,
        image_size: Optional[str] = None,
        output_dir: Optional[str] = None,
        provider: Optional[str] = None,
        openai_api_key: Optional[str] = None,
        openai_base_url: Optional[str] = None,
        openai_model: Optional[str] = None,
    ):
        self.api_key = (secrets.GEMINI_API_KEY if api_key is None else api_key).strip()
        self.model = (secrets.GEMINI_IMAGE_MODEL if model is None else model).strip()
        self.openai_api_key = (secrets.IMAGE_API_KEY if openai_api_key is None else openai_api_key).strip()
        self.openai_base_url = (secrets.IMAGE_BASE_URL if openai_base_url is None else openai_base_url).strip().rstrip("/")
        self.openai_model = (secrets.IMAGE_MODEL if openai_model is None else openai_model).strip()
        self.provider_pref = (secrets.IMAGE_PROVIDER if provider is None else provider).strip().lower() or "auto"
        self.aspect_ratio = (
            (secrets.GEMINI_IMAGE_ASPECT_RATIO if aspect_ratio is None else aspect_ratio).strip() or "9:16"
        )
        self.image_size = (
            (secrets.GEMINI_IMAGE_SIZE if image_size is None else image_size).strip().upper() or "1K"
        )
        self.output_dir = Path(output_dir) if output_dir else DEFAULT_GENERATED_IMAGES_DIR

    @property
    def active_provider(self) -> str:
        if self.provider_pref in ("gemini", "openai_compat"):
            return self.provider_pref
        if self.api_key and self.model:
            return "gemini"
        if self.openai_api_key and self.openai_base_url and self.openai_model:
            return "openai_compat"
        return "gemini"

    @property
    def active_model(self) -> str:
        return self.openai_model if self.active_provider == "openai_compat" else self.model

    @property
    def configured(self) -> bool:
        if self.active_provider == "openai_compat":
            return bool(self.openai_api_key and self.openai_base_url and self.openai_model)
        return bool(self.api_key and self.model)

    def validate(self) -> None:
        if self.active_provider == "openai_compat":
            missing = []
            if not self.openai_api_key:
                missing.append("IMAGE_API_KEY")
            if not self.openai_base_url:
                missing.append("IMAGE_BASE_URL")
            if not self.openai_model:
                missing.append("IMAGE_MODEL")
            if missing:
                raise GeminiImageError(
                    f"OpenAI 兼容生图缺少必要配置：{', '.join(missing)}。请在本地 .env 中填写。"
                )
        else:
            missing = []
            if not self.api_key:
                missing.append("GEMINI_API_KEY")
            if not self.model:
                missing.append("GEMINI_IMAGE_MODEL")
            if missing:
                raise GeminiImageError(
                    f"首帧生图缺少必要配置：{', '.join(missing)}（或改配 IMAGE_BASE_URL + IMAGE_MODEL 使用 OpenAI 兼容生图）。请在本地 .env 中填写。"
                )
        if self.aspect_ratio not in ALLOWED_ASPECT_RATIOS:
            raise GeminiImageError(
                f"不支持的画幅比例 {self.aspect_ratio!r}，可选：{', '.join(sorted(ALLOWED_ASPECT_RATIOS))}"
            )
        if self.image_size not in ALLOWED_IMAGE_SIZES:
            raise GeminiImageError(
                f"不支持的分辨率档位 {self.image_size!r}，可选：{', '.join(sorted(ALLOWED_IMAGE_SIZES))}"
            )

    def _generate_via_openai_compat(self, final_prompt: str, ar: str, http_client_override: Any = None) -> Tuple[bytes, str, str]:
        """调用标准 OpenAI 兼容 /v1/images/generations 接口生成图片（兼容 b64_json 与 url 返回）。"""
        import httpx

        endpoint = (
            self.openai_base_url
            if self.openai_base_url.endswith("/images/generations")
            else f"{self.openai_base_url}/images/generations"
        )
        size_str = ASPECT_TO_OPENAI_SIZE.get(ar, "1024x1792")
        payload = {
            "model": self.openai_model,
            "prompt": final_prompt,
            "n": 1,
            "size": size_str,
            "response_format": "b64_json",
        }
        headers = {
            "Authorization": f"Bearer {self.openai_api_key}",
            "Content-Type": "application/json",
        }
        try:
            if http_client_override is not None:
                resp = http_client_override.post(endpoint, json=payload, headers=headers)
            else:
                with httpx.Client(timeout=180.0, trust_env=not secrets.LLM_BYPASS_PROXY) as cli:
                    resp = cli.post(endpoint, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:  # noqa: BLE001
            raise GeminiImageError(
                f"调用 OpenAI 兼容生图接口失败: {_sanitize_error_text(exc, self.openai_api_key)}"
            ) from exc

        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list) or not items:
            raise GeminiImageError("OpenAI 兼容生图接口未返回图像列表。")
        first = items[0] if isinstance(items[0], dict) else {}
        if first.get("b64_json"):
            return base64.b64decode(first["b64_json"]), "image/png", str(first.get("revised_prompt") or "")
        if first.get("url"):
            try:
                if http_client_override is not None:
                    img_resp = http_client_override.get(first["url"])
                else:
                    with httpx.Client(timeout=120.0, trust_env=not secrets.LLM_BYPASS_PROXY) as cli:
                        img_resp = cli.get(first["url"])
                img_resp.raise_for_status()
                mime = (img_resp.headers.get("content-type") or "image/png").split(";")[0].strip().lower()
                return bytes(img_resp.content), mime, str(first.get("revised_prompt") or "")
            except Exception as exc:  # noqa: BLE001
                raise GeminiImageError(
                    f"下载 OpenAI 兼容生图 URL 失败: {_sanitize_error_text(exc, self.openai_api_key)}"
                ) from exc
        raise GeminiImageError("OpenAI 兼容生图响应中既无 b64_json 也无 url 字段。")

    def generate(
        self,
        prompt: str = "",
        global_anchors: str = "",
        extra_note: str = "",
        per_second: str = "",
        film_id: str = "",
        shot_index: int = 1,
        aspect_ratio: Optional[str] = None,
        image_size: Optional[str] = None,
        client_override: Any = None,
    ) -> Dict[str, Any]:
        """优先按专属首帧生图提示词（T2I）调用当前激活的生图协议生成参考图并原子落盘。"""
        ar = (aspect_ratio or self.aspect_ratio or "9:16").strip()
        sz = (image_size or self.image_size or "1K").strip().upper()
        self.aspect_ratio = ar
        self.image_size = sz
        self.validate()

        final_prompt = compose_t2i_prompt(
            t2i_prompt=prompt,
            global_anchors=global_anchors,
            extra_note=extra_note,
            per_second=per_second,
        )

        provider = self.active_provider
        used_model = self.active_model
        if provider == "openai_compat":
            img_bytes, mime_type, caption = self._generate_via_openai_compat(
                final_prompt=final_prompt,
                ar=ar,
                http_client_override=client_override,
            )
        else:
            if client_override is not None:
                client = client_override
            else:
                try:
                    from google import genai
                except ImportError as exc:
                    raise GeminiImageError(
                        "未安装官方 google-genai SDK，请运行：pip install -U google-genai"
                    ) from exc

                http_opts: Dict[str, Any] = {"timeout": 300_000}
                if sz == "8K":
                    http_opts["api_version"] = "v1beta"
                client = genai.Client(api_key=self.api_key, http_options=http_opts)

            response_format: Dict[str, Any] = {
                "type": "image",
                "aspect_ratio": ar,
                "image_size": sz,
            }

            try:
                interaction = client.interactions.create(
                    model=self.model,
                    input=final_prompt,
                    response_format=response_format,
                )
            except Exception as exc:  # noqa: BLE001
                raise GeminiImageError(
                    f"调用 Gemini 生图接口失败: {_sanitize_error_text(exc, self.api_key)}"
                ) from exc

            img_bytes, mime_type, caption = _extract_image_from_interaction(interaction)
        if not img_bytes:
            raise GeminiImageError("生图接口返回了空图像内容。")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        ext = MIME_TO_EXT.get(mime_type, ".png")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = _sanitize_slug(film_id, fallback="film", max_len=16)
        rand = uuid.uuid4().hex[:6]
        file_name = f"gen_{slug}_shot{max(1, int(shot_index)):02d}_{ts}_{rand}{ext}"
        target_path = self.output_dir / file_name
        tmp_path = self.output_dir / f".tmp_{file_name}"

        try:
            with open(tmp_path, "wb") as f:
                f.write(img_bytes)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, target_path)
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            raise GeminiImageError(f"保存生成图片失败: {exc}") from exc

        return {
            "ok": True,
            "provider": provider,
            "file_name": file_name,
            "file_path": str(target_path),
            "mime_type": mime_type,
            "size_bytes": len(img_bytes),
            "model": used_model,
            "aspect_ratio": ar,
            "image_size": sz,
            "caption": caption,
            "prompt_used": final_prompt,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
