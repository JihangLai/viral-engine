# -*- coding: utf-8 -*-
"""
Gemini 多模态视频生成适配模块（基于官方 google-genai SDK Interactions API）。

设计约束：
1. 所有 API Key 与视频模型名称均由 `.env` 或显式参数传入，源码严禁硬编码密钥或具体模型 ID；
2. 遵循官方 `google-genai` SDK `client.interactions.create` 规范，通过 `response_format` 精确控制
   `aspect_ratio`（9:16 / 16:9）、`resolution`（360p / 720p / 1080p / 4k）与 `duration`（3s~15s）；
3. 支持“文生视频”与“首帧参考图生视频”（自然语言绑定首帧，默认单镜连续拍摄避免模型擅自硬切）；
4. 生成的 MP4 视频原子写入本地 `data/generated_videos/` 目录（已被 `.gitignore` 忽略）。
"""
import base64
import mimetypes
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import secrets

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GENERATED_VIDEOS_DIR = PROJECT_ROOT / "data" / "generated_videos"

ALLOWED_VIDEO_RESOLUTIONS = {"360p", "720p", "1080p", "4k"}
MIN_VIDEO_DURATION_SEC = 3
MAX_VIDEO_DURATION_SEC = 15


class GeminiVideoError(RuntimeError):
    """Gemini 多模态视频生成配置缺失、参数不合法或接口调用失败时抛出。"""


def _sanitize_slug(raw: str, fallback: str = "film", max_len: int = 16) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "", str(raw or "")).strip("_-")
    return cleaned[:max_len] if cleaned else fallback


def _normalize_video_aspect_ratio(raw: str) -> str:
    """将常见画幅比例归一为视频模型原生支持的 9:16（竖屏）或 16:9（横屏）。"""
    val = (raw or "").strip()
    if val in ("9:16", "16:9"):
        return val
    if val in ("3:4", "4:5", "2:3"):
        return "9:16"
    if val in ("4:3", "3:2", "21:9"):
        return "16:9"
    return "9:16"


def _normalize_duration_sec(raw: Any, default_sec: int = 5) -> int:
    try:
        s = str(raw if raw is not None else default_sec).strip().lower().rstrip("s")
        val = int(round(float(s))) if s else default_sec
    except (ValueError, TypeError):
        val = default_sec
    return max(MIN_VIDEO_DURATION_SEC, min(MAX_VIDEO_DURATION_SEC, val))


def _sanitize_error_text(err: Any, api_key: str = "") -> str:
    text = str(err or "").strip()
    if api_key and len(api_key) >= 8:
        text = text.replace(api_key, "[REDACTED]")
    text = re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[REDACTED]", text)
    text = re.sub(r"([?&](?:key|api_key|access_token)=)[^&\s\"'<>()]+", r"\1[REDACTED]", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:480] + ("..." if len(text) > 480 else "")


def compose_i2v_prompt(
    director_prompt: str = "",
    global_anchors: str = "",
    first_frame_attached: bool = False,
    extra_note: str = "",
) -> str:
    """将编导级运镜时间轴与全局视觉锚点组装为面向多模态视频模型的自然语言指令。"""
    body = (director_prompt or "").strip()
    if not body:
        raise GeminiVideoError("用于视频生成的导演运镜脚本不能为空。")

    parts: List[str] = []
    if first_frame_attached:
        parts.append(
            "Use this image as the starting frame. Keep the subject appearance, composition, lighting, and color palette "
            "strictly faithful to the starting frame in a single continuous unbroken shot without unwanted scene cuts."
        )
    else:
        parts.append("Generate this scene in a single continuous unbroken shot without unwanted scene cuts.")

    parts.append(body)

    anchors = (global_anchors or "").strip()
    if anchors:
        compact_lines: List[str] = []
        for raw_line in anchors.splitlines():
            s = raw_line.strip()
            if not s or s.startswith("##") or "视频基础信息" in s:
                continue
            cleaned = re.sub(r"^[-\*\s]+", "", s).replace("**", "").replace("`", "").strip()
            if cleaned:
                compact_lines.append(cleaned)
        if compact_lines:
            parts.append("Visual consistency anchors:\n" + "\n".join(compact_lines[:4]))

    if (extra_note or "").strip():
        parts.append("Additional direction:\n" + extra_note.strip())

    return "\n\n".join(parts)


def _extract_video_bytes(interaction: Any, client: Any) -> bytes:
    """兼容从 interaction.output_video 的 URI（SDK 下载）或内联 base64 提取 MP4 字节。"""
    out_vid = getattr(interaction, "output_video", None)
    if out_vid is not None:
        uri = getattr(out_vid, "uri", None)
        if uri:
            data = client.files.download(file=uri)
            if data:
                return bytes(data)
        raw_data = getattr(out_vid, "data", None)
        if raw_data:
            return bytes(raw_data) if isinstance(raw_data, (bytes, bytearray)) else base64.b64decode(raw_data)

    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) != "model_output":
            continue
        for item in getattr(step, "content", None) or []:
            if getattr(item, "type", None) != "video":
                continue
            uri = getattr(item, "uri", None)
            if uri:
                data = client.files.download(file=uri)
                if data:
                    return bytes(data)
            raw_data = getattr(item, "data", None)
            if raw_data:
                return bytes(raw_data) if isinstance(raw_data, (bytes, bytearray)) else base64.b64decode(raw_data)

    for item in getattr(interaction, "outputs", None) or []:
        if getattr(item, "type", None) != "video":
            continue
        uri = getattr(item, "uri", None)
        if uri:
            data = client.files.download(file=uri)
            if data:
                return bytes(data)
        raw_data = getattr(item, "data", None)
        if raw_data:
            return bytes(raw_data) if isinstance(raw_data, (bytes, bytearray)) else base64.b64decode(raw_data)

    caption = str(getattr(interaction, "output_text", "") or "").strip()
    raise GeminiVideoError(
        f"视频模型未返回视频内容（可能触发安全审核、地区限制或模型不支持视频输出）。文本响应：{caption[:200] or '无'}"
    )


class GeminiVideoGenerator:
    """基于官方 google-genai SDK 的多模态视频生成客户端（支持首帧图生视频与文生视频）。"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        aspect_ratio: Optional[str] = None,
        resolution: Optional[str] = None,
        duration_sec: Optional[int] = None,
        output_dir: Optional[str] = None,
    ):
        self.api_key = (secrets.GEMINI_API_KEY if api_key is None else api_key).strip()
        self.model = (secrets.GEMINI_VIDEO_MODEL if model is None else model).strip()
        self.aspect_ratio = _normalize_video_aspect_ratio(
            secrets.GEMINI_IMAGE_ASPECT_RATIO if aspect_ratio is None else aspect_ratio
        )
        self.resolution = (
            (secrets.GEMINI_VIDEO_RESOLUTION if resolution is None else resolution).strip().lower() or "360p"
        )
        self.duration_sec = _normalize_duration_sec(
            secrets.GEMINI_VIDEO_DURATION if duration_sec is None else duration_sec,
            default_sec=5,
        )
        self.output_dir = Path(output_dir) if output_dir else DEFAULT_GENERATED_VIDEOS_DIR

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.model)

    def validate(self) -> None:
        missing = []
        if not self.api_key:
            missing.append("GEMINI_API_KEY")
        if not self.model:
            missing.append("GEMINI_VIDEO_MODEL")
        if missing:
            raise GeminiVideoError(
                f"多模态视频直连缺少必要配置：{', '.join(missing)}。请在本地 .env 中填写（或通过前端高级参数传入）。"
            )
        if self.resolution not in ALLOWED_VIDEO_RESOLUTIONS:
            raise GeminiVideoError(
                f"不支持的视频分辨率 {self.resolution!r}，可选：{', '.join(sorted(ALLOWED_VIDEO_RESOLUTIONS))}"
            )
        if not (MIN_VIDEO_DURATION_SEC <= self.duration_sec <= MAX_VIDEO_DURATION_SEC):
            raise GeminiVideoError(
                f"视频时长需在 {MIN_VIDEO_DURATION_SEC}~{MAX_VIDEO_DURATION_SEC} 秒之间，当前为 {self.duration_sec}s。"
            )

    def generate(
        self,
        prompt: str = "",
        global_anchors: str = "",
        extra_note: str = "",
        first_frame_path: Optional[str] = None,
        film_id: str = "",
        shot_index: int = 1,
        aspect_ratio: Optional[str] = None,
        resolution: Optional[str] = None,
        duration_sec: Optional[int] = None,
        timeout_sec: int = 600,
        client_override: Any = None,
    ) -> Dict[str, Any]:
        """调用多模态视频生成 API，优先结合本镜定稿首帧图与编导运镜脚本生成 MP4 并原子落盘。"""
        if aspect_ratio is not None:
            self.aspect_ratio = _normalize_video_aspect_ratio(aspect_ratio)
        if resolution is not None and resolution.strip():
            self.resolution = resolution.strip().lower()
        if duration_sec is not None:
            self.duration_sec = _normalize_duration_sec(duration_sec, default_sec=self.duration_sec)
        self.validate()

        input_parts: List[Dict[str, Any]] = []
        used_first_frame = ""
        if first_frame_path:
            ff = Path(first_frame_path)
            if ff.is_file() and ff.stat().st_size > 0:
                mime, _ = mimetypes.guess_type(str(ff))
                mime = mime or "image/png"
                b64_img = base64.b64encode(ff.read_bytes()).decode("ascii")
                input_parts.append({"type": "image", "data": b64_img, "mime_type": mime})
                used_first_frame = ff.name

        final_prompt = compose_i2v_prompt(
            director_prompt=prompt,
            global_anchors=global_anchors,
            first_frame_attached=bool(used_first_frame),
            extra_note=extra_note,
        )
        input_parts.append({"type": "text", "text": final_prompt})

        if client_override is not None:
            client = client_override
        else:
            try:
                from google import genai
            except ImportError as exc:
                raise GeminiVideoError(
                    "未安装官方 google-genai SDK，请运行：pip install -U google-genai"
                ) from exc

            t_ms = max(120, int(timeout_sec or 600)) * 1000
            if self.resolution == "4k":
                t_ms = max(t_ms, 900_000)
            client = genai.Client(api_key=self.api_key, http_options={"timeout": t_ms})

        response_format: Dict[str, Any] = {
            "type": "video",
            "delivery": "uri",
            "aspect_ratio": self.aspect_ratio,
            "duration": f"{self.duration_sec}s",
            "resolution": self.resolution,
        }

        try:
            interaction = client.interactions.create(
                model=self.model,
                input=input_parts,
                response_format=response_format,
            )
            video_bytes = _extract_video_bytes(interaction, client)
        except GeminiVideoError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise GeminiVideoError(
                f"调用多模态视频生成接口失败: {_sanitize_error_text(exc, self.api_key)}"
            ) from exc

        if not video_bytes:
            raise GeminiVideoError("视频接口返回了空内容。")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = _sanitize_slug(film_id, fallback="film", max_len=16)
        rand = uuid.uuid4().hex[:6]
        file_name = f"vid_{slug}_shot{max(1, int(shot_index)):02d}_{ts}_{rand}.mp4"
        target_path = self.output_dir / file_name
        tmp_path = self.output_dir / f".tmp_{file_name}"

        try:
            with open(tmp_path, "wb") as f:
                f.write(video_bytes)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, target_path)
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            raise GeminiVideoError(f"保存生成视频失败: {exc}") from exc

        return {
            "ok": True,
            "file_name": file_name,
            "file_path": str(target_path),
            "size_bytes": len(video_bytes),
            "model": self.model,
            "aspect_ratio": self.aspect_ratio,
            "resolution": self.resolution,
            "duration_sec": self.duration_sec,
            "first_frame_used": used_first_frame,
            "interaction_id": str(getattr(interaction, "id", "") or ""),
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
