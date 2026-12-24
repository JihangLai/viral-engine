# -*- coding: utf-8 -*-
r"""
抖音扫码爬虫 + LangChain ReAct 逐帧拉片拆解工作台服务 (FastAPI + 暖色极简前端)

启动方式：
  .\.venv_312\Scripts\python.exe server.py
访问地址：
  http://127.0.0.1:8000
"""
import json
import os
import re
import subprocess
import sys
import threading
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import secrets  # noqa: E402
from src.agent import AgentModelConfig, DouyinBreakdownAgent, ModelConfigError, validate_model_config  # noqa: E402
from src.agent.breakdown_agent import AnalyzeCancelledError  # noqa: E402
from src.domain.models import VideoItem, now_iso  # noqa: E402
from src.sources import (  # noqa: E402
    DouyinCrawlerSource,
    GeminiImageError,
    GeminiImageGenerator,
    GeminiVideoError,
    GeminiVideoGenerator,
    MuseRelayClient,
    MuseRelayError,
    build_relay_prompt,
    extract_douyin_stream_shots,
    extract_global_anchors_from_markdown,
    extract_video_id,
)

DATA_DIR = ROOT_DIR / "data"
EXTRACTED_FRAMES_DIR = DATA_DIR / "extracted_frames"
GENERATED_IMAGES_DIR = DATA_DIR / "generated_images"
GENERATED_VIDEOS_DIR = DATA_DIR / "generated_videos"
REPORTS_DIR = DATA_DIR / "breakdown_reports"
WEB_DIR = ROOT_DIR / "web"

for d in (EXTRACTED_FRAMES_DIR, GENERATED_IMAGES_DIR, GENERATED_VIDEOS_DIR, REPORTS_DIR, WEB_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="抖音扫码采集与逐帧拉片工作台 API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/frames", StaticFiles(directory=str(EXTRACTED_FRAMES_DIR)), name="frames")
app.mount("/generated-images", StaticFiles(directory=str(GENERATED_IMAGES_DIR)), name="generated_images")
app.mount("/generated-videos", StaticFiles(directory=str(GENERATED_VIDEOS_DIR)), name="generated_videos")

_crawler_lock = threading.Lock()
_crawler_state: Dict[str, Any] = {
    "running": False,
    "pid": None,
    "mode": "",
    "started_at": "",
    "returncode": None,
    "logs": deque(maxlen=200),
}
_crawler_proc: Optional[subprocess.Popen] = None

_tasks_lock = threading.Lock()
_tasks: Dict[str, Dict[str, Any]] = {}
_task_cancel_events: Dict[str, threading.Event] = {}

_image_tasks_lock = threading.Lock()
_image_tasks: Dict[str, Dict[str, Any]] = {}

_video_tasks_lock = threading.Lock()
_video_tasks: Dict[str, Dict[str, Any]] = {}


def _to_frame_url(img_path: str) -> str:
    try:
        rel = Path(img_path).resolve().relative_to(EXTRACTED_FRAMES_DIR.resolve())
        return "/frames/" + rel.as_posix()
    except Exception:
        return ""


def _frame_url_exists(image_url: str) -> bool:
    if not image_url or not image_url.startswith("/frames/"):
        return False
    rel = image_url[len("/frames/"):].lstrip("/")
    try:
        target = (EXTRACTED_FRAMES_DIR / rel).resolve()
        target.relative_to(EXTRACTED_FRAMES_DIR.resolve())
        return target.is_file() and target.stat().st_size > 0
    except Exception:
        return False


def _sanitize_film_slug(raw: str, fallback: str = "film", max_len: int = 16) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "", str(raw or "")).strip("_-")
    return cleaned[:max_len] if cleaned else fallback


def _build_report_index_by_aweme() -> Dict[str, str]:
    """扫描历史拆解报告目录，建立 aweme_id -> 最新报告文件名 索引（便于列表标记「已拆解」并秒开复用）。"""
    index: Dict[str, str] = {}
    for f in sorted(REPORTS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            aweme_id = str((data.get("video") or {}).get("aweme_id") or "").strip()
            if aweme_id and aweme_id not in index:
                index[aweme_id] = f.name
        except Exception:
            continue
    return index


def _find_generated_images_for_film(film_id: str) -> Dict[str, List[Dict[str, Any]]]:
    """按 film_id 关联扫描本地已通过 Gemini API 生成的各镜头参考图（按时间倒序，key 为 1-based 镜号字符串）。"""
    slug = _sanitize_film_slug(film_id, fallback="", max_len=16)
    if not slug:
        return {}
    pattern = re.compile(rf"^gen_{re.escape(slug)}_shot(\d+)_(\d{{8}}_\d{{6}})_[0-9a-f]+\.(png|jpg|jpeg|webp)$", re.I)
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for f in sorted(GENERATED_IMAGES_DIR.glob(f"gen_{slug}_shot*.*"), key=lambda x: x.stat().st_mtime, reverse=True):
        if f.name.startswith(".") or not f.is_file() or f.stat().st_size <= 0:
            continue
        m = pattern.match(f.name)
        if not m:
            continue
        shot_no = str(int(m.group(1)))
        ts_raw = m.group(2)
        created_at = f"{ts_raw[0:4]}-{ts_raw[4:6]}-{ts_raw[6:8]} {ts_raw[9:11]}:{ts_raw[11:13]}:{ts_raw[13:15]}"
        grouped.setdefault(shot_no, []).append(
            {
                "file_name": f.name,
                "image_url": f"/generated-images/{f.name}",
                "size_bytes": f.stat().st_size,
                "created_at": created_at,
            }
        )
    return grouped


def _find_generated_videos_for_film(film_id: str) -> Dict[str, List[Dict[str, Any]]]:
    """按 film_id 关联扫描本地已通过多模态视频 API 生成的各镜头 MP4（按时间倒序）。"""
    slug = _sanitize_film_slug(film_id, fallback="", max_len=16)
    if not slug:
        return {}
    pattern = re.compile(rf"^vid_{re.escape(slug)}_shot(\d+)_(\d{{8}}_\d{{6}})_[0-9a-f]+\.mp4$", re.I)
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for f in sorted(GENERATED_VIDEOS_DIR.glob(f"vid_{slug}_shot*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
        if f.name.startswith(".") or not f.is_file() or f.stat().st_size <= 0:
            continue
        m = pattern.match(f.name)
        if not m:
            continue
        shot_no = str(int(m.group(1)))
        ts_raw = m.group(2)
        created_at = f"{ts_raw[0:4]}-{ts_raw[4:6]}-{ts_raw[6:8]} {ts_raw[9:11]}:{ts_raw[11:13]}:{ts_raw[13:15]}"
        grouped.setdefault(shot_no, []).append(
            {
                "file_name": f.name,
                "video_url": f"/generated-videos/{f.name}",
                "size_bytes": f.stat().st_size,
                "created_at": created_at,
            }
        )
    return grouped


def _resolve_generated_image_file(file_name: str) -> Optional[Path]:
    """安全解析 data/generated_images/ 下的本地参考图文件，严格拦截路径穿越。"""
    raw = (file_name or "").strip()
    if not raw:
        return None
    safe = os.path.basename(raw)
    if safe != raw or safe.startswith("."):
        return None
    base = GENERATED_IMAGES_DIR.resolve()
    cand = (base / safe).resolve()
    try:
        cand.relative_to(base)
    except ValueError:
        return None
    return cand if (cand.is_file() and cand.stat().st_size > 0) else None


def _restore_shots_preview_for_report(report_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """还原历史报告的关键帧胶片条：优先读报告内持久化的 shots_preview，兼容旧报告从 steps 轨迹重建。"""
    saved = report_data.get("shots_preview")
    if isinstance(saved, dict) and saved.get("shots"):
        valid_shots: List[Dict[str, Any]] = []
        for s in saved.get("shots", []):
            valid_frames = []
            for fr in s.get("frames", []):
                url = str(fr.get("image_url") or "")
                if not url and fr.get("image_path"):
                    url = _to_frame_url(str(fr.get("image_path")))
                if _frame_url_exists(url):
                    valid_frames.append(
                        {
                            "stage": fr.get("stage", ""),
                            "timestamp_sec": fr.get("timestamp_sec", 0),
                            "image_url": url,
                        }
                    )
            if valid_frames:
                valid_shots.append(
                    {
                        "shot_id": s.get("shot_id"),
                        "time_range": s.get("time_range", ""),
                        "duration_sec": s.get("duration_sec", 0),
                        "frames": valid_frames,
                    }
                )
        if valid_shots:
            return {
                "ok": True,
                "shot_count": len(valid_shots),
                "video": saved.get("video", {}),
                "shots": valid_shots,
            }

    # 兼容旧报告：从 inspect_shot_frames 推理轨迹中提取历史抽帧路径重建胶片条
    rebuilt_shots: List[Dict[str, Any]] = []
    seen_shot_ids = set()
    for step in report_data.get("steps") or []:
        if step.get("tool") != "inspect_shot_frames":
            continue
        try:
            inp = json.loads(step.get("tool_input") or "{}")
        except Exception:
            continue
        shot_id = inp.get("shot_id")
        if shot_id in seen_shot_ids:
            continue
        valid_frames = []
        for idx_f, fr in enumerate(inp.get("frame_paths") or []):
            if isinstance(fr, dict):
                raw_path = str(fr.get("image_path") or "")
                stage = fr.get("stage", "")
                ts_sec = fr.get("timestamp_sec", 0)
            elif isinstance(fr, str):
                raw_path = fr
                stage = f"帧 {idx_f + 1}"
                ts_sec = idx_f
            else:
                continue
            url = _to_frame_url(raw_path)
            if _frame_url_exists(url):
                valid_frames.append(
                    {
                        "stage": stage,
                        "timestamp_sec": ts_sec,
                        "image_url": url,
                    }
                )
        if valid_frames:
            seen_shot_ids.add(shot_id)
            rebuilt_shots.append(
                {
                    "shot_id": shot_id or (len(rebuilt_shots) + 1),
                    "time_range": inp.get("time_range", ""),
                    "duration_sec": "",
                    "frames": valid_frames,
                }
            )
    if rebuilt_shots:
        return {"ok": True, "shot_count": len(rebuilt_shots), "video": {}, "shots": rebuilt_shots}
    return None


def _parse_shot_prompts_from_markdown(markdown_text: str) -> List[Dict[str, str]]:
    """从拉片报告 Markdown 中提取各镜头的「逐秒拆解时间轴」与「首帧生图提示词（T2I）」。"""
    if not markdown_text:
        return []
    sections = re.split(r"(?=^###\s*镜头\s*\d+)", markdown_text, flags=re.MULTILINE)
    cards: List[Dict[str, str]] = []
    for sec in sections:
        header_m = re.match(r"^###\s*(镜头\s*\d+[^\r\n]*)", sec.strip())
        if not header_m:
            continue
        title = header_m.group(1).strip()

        def _extract_block(label_pattern: str) -> str:
            m = re.search(
                rf"-\s*\*\*{label_pattern}\*\*[：:]\s*\r?\n([\s\S]*?)(?=\r?\n-\s*\*\*|\r?\n###|\r?\n---|\Z)",
                sec,
            )
            if not m:
                return ""
            return re.sub(r"^```[a-zA-Z]*\r?\n|\r?\n```$", "", m.group(1).strip()).strip()

        def _extract_per_second() -> str:
            m = re.search(
                r"-\s*\*\*(?:逐秒拆解时间轴|视频生成导演脚本)(?:（[^）]*）)?\*\*[：:]\s*\r?\n"
                r"([\s\S]*?)(?=\r?\n-\s*\*\*(?:剪辑与视听备注|首帧生图提示词|图生视频动态词)|\r?\n###|\r?\n---|\Z)",
                sec,
            )
            if not m:
                return ""
            return m.group(1).strip()

        per_second = _extract_per_second()
        t2i_en = _extract_block(r"首帧生图提示词（T2I\s*-\s*英文）")
        t2i_zh = _extract_block(r"首帧生图提示词（T2I\s*-\s*中文）")
        if any([per_second, t2i_en, t2i_zh]):
            cards.append(
                {
                    "title": title,
                    "per_second": per_second,
                    "t2i_en": t2i_en,
                    "t2i_en_no_ar": re.sub(r"\s*--ar\s+\S+\s*$", "", t2i_en).strip(),
                    "t2i_zh": t2i_zh,
                }
            )
    return cards


class CrawlerStartRequest(BaseModel):
    mode: str = Field(default="search", description="search | manual | detail")
    keyword: str = ""
    video_id: str = ""
    sort: str = "most_like"
    max_count: int = 20


class AnalyzeRequest(BaseModel):
    mode: str = Field(default="api", description="api | muse")
    api_key: str = ""
    base_url: str = ""
    model: str = ""
    temperature: float = 0.7
    max_iterations: int = 16
    video_item: Optional[Dict[str, Any]] = None
    video_url_or_id: str = ""
    focus: str = ""
    save: bool = True


class MuseRelayPushRequest(BaseModel):
    scope: str = Field(default="shot", description="shot | full")
    film_id: str = ""
    video_title: str = ""
    aspect_ratio: str = ""
    global_anchors: str = ""
    shot: Optional[Dict[str, Any]] = None
    shot_index: int = 1
    prev_shot_title: str = ""
    shots: List[Dict[str, Any]] = Field(default_factory=list)
    extra_note: str = ""
    answer_language: str = ""
    custom_prompt: str = ""
    first_frame_file: str = ""


class GeminiImageGenerateRequest(BaseModel):
    per_second: str = ""
    prompt: str = ""
    global_anchors: str = ""
    extra_note: str = ""
    film_id: str = ""
    shot_index: int = 1
    aspect_ratio: str = ""
    image_size: str = ""
    api_key: str = ""
    model: str = ""


class GeminiVideoGenerateRequest(BaseModel):
    prompt: str = ""
    global_anchors: str = ""
    extra_note: str = ""
    film_id: str = ""
    shot_index: int = 1
    first_frame_file: str = ""
    aspect_ratio: str = ""
    resolution: str = ""
    duration_sec: int = 5
    api_key: str = ""
    model: str = ""


@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_file = WEB_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="前端页面 web/index.html 不存在。")
    return FileResponse(str(index_file))


@app.get("/api/health")
def health():
    return {"ok": True, "time": now_iso()}


@app.get("/api/config")
def get_config():
    """仅返回脱敏后的配置就绪状态与模型展示名称，绝不向前端暴露 API Key、Cookies、底层接口地址或本机路径。"""
    relay = MuseRelayClient()
    gem = GeminiImageGenerator(output_dir=str(GENERATED_IMAGES_DIR))
    gem_vid = GeminiVideoGenerator(output_dir=str(GENERATED_VIDEOS_DIR))
    return {
        "default_mode": secrets.AGENT_MODE,
        "video_channel_default": "muse" if secrets.VIDEO_CHANNEL_DEFAULT == "muse" else "api",
        "api": {
            "configured": bool(secrets.LLM_API_KEY and secrets.LLM_BASE_URL and secrets.LLM_MODEL),
            "base_url_configured": bool(secrets.LLM_BASE_URL),
            "model": secrets.LLM_MODEL,
            "temperature": secrets.LLM_TEMPERATURE,
        },
        "muse": {
            "configured": bool(secrets.MUSE_API_KEY and secrets.MUSE_BASE_URL and secrets.MUSE_MODEL),
            "base_url_configured": bool(secrets.MUSE_BASE_URL),
            "model": secrets.MUSE_MODEL,
        },
        "muse_relay": {
            "configured": relay.configured,
            "paused": relay.is_paused(),
        },
        "gemini_image": {
            "configured": gem.configured,
            "model": secrets.GEMINI_IMAGE_MODEL,
            "aspect_ratio": secrets.GEMINI_IMAGE_ASPECT_RATIO,
            "image_size": secrets.GEMINI_IMAGE_SIZE,
        },
        "gemini_video": {
            "configured": gem_vid.configured,
            "model": secrets.GEMINI_VIDEO_MODEL,
            "resolution": gem_vid.resolution,
            "duration_sec": gem_vid.duration_sec,
        },
    }


def _drain_crawler_logs(proc: subprocess.Popen):
    global _crawler_proc
    try:
        if proc.stdout is not None:
            for line in proc.stdout:
                with _crawler_lock:
                    _crawler_state["logs"].append(line.rstrip("\r\n"))
        rc = proc.wait()
    except Exception as exc:
        rc = -1
        with _crawler_lock:
            _crawler_state["logs"].append(f"[日志监听异常] {exc}")
    finally:
        with _crawler_lock:
            _crawler_state["running"] = False
            _crawler_state["returncode"] = rc
            _crawler_proc = None


@app.post("/api/crawler/start")
def start_crawler(req: CrawlerStartRequest):
    global _crawler_proc
    with _crawler_lock:
        if _crawler_state["running"] and _crawler_proc is not None and _crawler_proc.poll() is None:
            raise HTTPException(status_code=409, detail="已有扫码爬虫正在运行，请等待完成或先点击停止。")

    is_manual = req.mode == "manual"
    video_id = req.video_id.strip() if req.mode == "detail" else ""
    keyword = req.keyword.strip() if req.mode == "search" else ""

    if req.mode == "search" and not keyword:
        raise HTTPException(status_code=400, detail="请输入搜索关键词。")
    if req.mode == "detail" and not video_id:
        raise HTTPException(status_code=400, detail="请输入抖音作品 ID 或分享链接。")

    proc = DouyinCrawlerSource.start_crawler_process(
        keyword=keyword,
        video_id=video_id,
        is_manual=is_manual,
        max_count=req.max_count,
        sort=req.sort,
        with_comments=False,
    )
    with _crawler_lock:
        _crawler_proc = proc
        _crawler_state["running"] = True
        _crawler_state["pid"] = proc.pid
        _crawler_state["mode"] = req.mode
        _crawler_state["started_at"] = now_iso()
        _crawler_state["returncode"] = None
        _crawler_state["logs"] = deque(
            [f"[{now_iso()}] 已启动扫码爬虫（PID={proc.pid}），首次使用请扫描下方二维码登录抖音..."],
            maxlen=200,
        )

    threading.Thread(target=_drain_crawler_logs, args=(proc,), daemon=True).start()
    return {"ok": True, "pid": proc.pid}


@app.post("/api/crawler/stop")
def stop_crawler():
    global _crawler_proc
    with _crawler_lock:
        proc = _crawler_proc
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        with _crawler_lock:
            _crawler_state["running"] = False
            _crawler_state["logs"].append(f"[{now_iso()}] 已停止扫码爬虫。")
            _crawler_proc = None
        return {"ok": True}
    return {"ok": True}


@app.get("/api/crawler/status")
def crawler_status():
    qr_file = EXTRACTED_FRAMES_DIR / "login_qrcode.png"
    qr_url = f"/frames/login_qrcode.png?t={int(qr_file.stat().st_mtime * 1000)}" if qr_file.is_file() else ""
    with _crawler_lock:
        return {
            "running": _crawler_state["running"],
            "pid": _crawler_state["pid"],
            "mode": _crawler_state["mode"],
            "started_at": _crawler_state["started_at"],
            "returncode": _crawler_state["returncode"],
            "qrcode_url": qr_url if _crawler_state["running"] else "",
            "logs": list(_crawler_state["logs"]),
        }


@app.get("/api/csvs")
def list_csvs():
    src = DouyinCrawlerSource()
    return {
        "ok": True,
        "files": [{"name": os.path.basename(f), "path": f} for f in src.list_csv_files()],
    }


@app.get("/api/csvs/videos")
def get_csv_videos(csv_path: str = Query(default=""), keyword: str = Query(default=""), limit: int = Query(default=50)):
    src = DouyinCrawlerSource()
    target = csv_path.strip() or src.get_latest_csv()
    if not target or not os.path.isfile(target):
        return {"ok": True, "csv_file": "", "videos": []}
    videos = src.fetch_videos(csv_path=target)
    if keyword.strip():
        kw = keyword.strip().lower()
        videos = [v for v in videos if kw in v.title.lower() or kw in v.tags.lower() or kw in v.aweme_id.lower()]
    videos.sort(key=lambda item: item.heat, reverse=True)
    report_index = _build_report_index_by_aweme()
    return {
        "ok": True,
        "csv_file": target,
        "videos": [
            {
                "aweme_id": v.aweme_id,
                "title": v.title,
                "tags": v.tags,
                "heat": v.heat,
                "duration_ms": v.duration_ms,
                "duration_str": v.duration_str,
                "video_url": v.video_url,
                "play_url": v.play_url,
                "source": v.source,
                "has_report": bool(v.aweme_id and v.aweme_id in report_index),
                "report_file": report_index.get(v.aweme_id, ""),
            }
            for v in videos[: max(1, min(100, limit))]
        ],
    }


def _build_model_cfg(req: AnalyzeRequest) -> AgentModelConfig:
    mode = (req.mode or "api").strip().lower()
    if mode == "muse":
        return AgentModelConfig.for_muse(
            api_key=req.api_key,
            base_url=req.base_url,
            model=req.model,
            temperature=req.temperature,
        )
    env_api = AgentModelConfig.from_env(mode="api", temperature=req.temperature)
    return AgentModelConfig.for_api(
        api_key=req.api_key.strip() or env_api.api_key,
        base_url=req.base_url.strip() or env_api.base_url,
        model=req.model.strip() or env_api.model,
        temperature=req.temperature,
    )


def _run_analyze_task(task_id: str, req: AnalyzeRequest, cancel_event: threading.Event):
    def _update(**kwargs):
        with _tasks_lock:
            if task_id in _tasks:
                _tasks[task_id].update(kwargs)
                _tasks[task_id]["updated_at"] = now_iso()

    def _is_cancelled() -> bool:
        return cancel_event.is_set()

    try:
        if _is_cancelled():
            raise AnalyzeCancelledError("拆解任务已手动取消。")
        _update(status="running", message="正在初始化拆解智能体...")
        cfg = _build_model_cfg(req)
        agent = DouyinBreakdownAgent(config=cfg, max_iterations=max(4, min(30, req.max_iterations)), verbose=False)

        if req.video_item:
            item = VideoItem(**req.video_item)
        else:
            raw = req.video_url_or_id.strip()
            vid = extract_video_id(raw)
            if not vid:
                raise ValueError("请选择一条采集视频，或输入有效的抖音作品链接/ID。")
            item = VideoItem(
                aweme_id=vid,
                title=f"抖音作品 {vid}",
                video_url=raw if raw.startswith("http") else f"https://www.douyin.com/video/{vid}",
                source="douyin_crawler",
            )

        if _is_cancelled():
            raise AnalyzeCancelledError("拆解任务已手动取消。")
        _update(message=f"正在通过 ffmpeg 直连拉流抽帧（作品 {item.aweme_id}，不下载 MP4）...")
        shots_preview = extract_douyin_stream_shots(
            aweme_id=item.aweme_id,
            video_url=item.video_url,
            play_url=item.play_url,
            max_shots=12,
        )
        if _is_cancelled():
            raise AnalyzeCancelledError("拆解任务已手动取消。")
        if not shots_preview.get("ok") or not shots_preview.get("shots"):
            raise RuntimeError(
                f"流式抽帧失败（已终止，绝不靠标题盲猜）：{shots_preview.get('error', '未知错误')}"
            )

        for shot in shots_preview.get("shots", []):
            for fr in shot.get("frames", []):
                fr["image_url"] = _to_frame_url(fr.get("image_path", ""))

        _update(
            shots_preview=shots_preview,
            message=f"抽帧完成（共 {shots_preview.get('shot_count', 0)} 个镜头），正在启动并发多模态逐秒看帧...",
        )
        result = agent.analyze_extracted_shots(
            shots_preview,
            focus=req.focus,
            video_item=item,
            progress_callback=lambda msg: (None if _is_cancelled() else _update(message=msg)),
            cancel_event=cancel_event,
        )
        if _is_cancelled():
            raise AnalyzeCancelledError("拆解任务已手动取消。")

        saved_paths = DouyinBreakdownAgent.save_report(result, shots_preview=shots_preview) if req.save else {}
        shot_cards = _parse_shot_prompts_from_markdown(result.final_answer)
        global_anchors = extract_global_anchors_from_markdown(result.final_answer)
        generated_images_by_shot = _find_generated_images_for_film(item.aweme_id)
        generated_videos_by_shot = _find_generated_videos_for_film(item.aweme_id)
        muse_artifacts_by_shot = MuseRelayClient().find_artifacts_for_film(item.aweme_id)

        _update(
            status="completed",
            message="逐帧拆解完成",
            result=result.model_dump(),
            saved_paths=saved_paths,
            shot_cards=shot_cards,
            global_anchors=global_anchors,
            shots_preview=shots_preview,
            generated_images_by_shot=generated_images_by_shot,
            generated_videos_by_shot=generated_videos_by_shot,
            muse_artifacts_by_shot=muse_artifacts_by_shot,
        )
    except AnalyzeCancelledError:
        _update(status="cancelled", error="", message="拆解任务已取消")
    except Exception as exc:
        if _is_cancelled():
            _update(status="cancelled", error="", message="拆解任务已取消")
        else:
            _update(status="failed", error=str(exc), message=f"拆解失败: {exc}")
    finally:
        with _tasks_lock:
            _task_cancel_events.pop(task_id, None)


@app.post("/api/agent/analyze")
def start_analyze_task(req: AnalyzeRequest):
    try:
        cfg = _build_model_cfg(req)
        validate_model_config(cfg)
    except ModelConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    task_id = uuid.uuid4().hex[:12]
    cancel_event = threading.Event()
    with _tasks_lock:
        _task_cancel_events[task_id] = cancel_event
        _tasks[task_id] = {
            "task_id": task_id,
            "status": "pending",
            "message": "任务已提交...",
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "mode": req.mode,
            "result": None,
            "saved_paths": {},
            "shot_cards": [],
            "shots_preview": None,
            "generated_images_by_shot": {},
            "error": "",
        }
    threading.Thread(target=_run_analyze_task, args=(task_id, req, cancel_event), daemon=True).start()
    return {"ok": True, "task_id": task_id}


@app.post("/api/agent/tasks/{task_id}/cancel")
def cancel_analyze_task(task_id: str):
    """手动取消正在进行的拆解任务，及时中断后续并发看帧与汇总。"""
    with _tasks_lock:
        task = _tasks.get(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="任务不存在。")
        ev = _task_cancel_events.get(task_id)
        if ev is not None:
            ev.set()
        if task.get("status") in ("pending", "running"):
            task["status"] = "cancelled"
            task["message"] = "拆解任务已取消"
            task["updated_at"] = now_iso()
        return {"ok": True, "task_id": task_id, "status": task.get("status")}


@app.get("/api/agent/tasks/{task_id}")
def get_analyze_task(task_id: str):
    with _tasks_lock:
        task = _tasks.get(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="任务不存在。")
        return dict(task)


@app.get("/api/reports")
def list_reports():
    items = []
    for f in sorted(REPORTS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:20]:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            items.append(
                {
                    "file_name": f.name,
                    "created_at": data.get("created_at", ""),
                    "mode": data.get("mode", ""),
                    "model": data.get("model", ""),
                    "title": (data.get("video") or {}).get("title") or str(data.get("query", ""))[:40],
                }
            )
        except Exception:
            continue
    return {"ok": True, "reports": items}


@app.get("/api/reports/{file_name}")
def get_report_detail(file_name: str):
    safe = os.path.basename(file_name)
    target = REPORTS_DIR / safe
    if not target.is_file() or target.suffix.lower() != ".json":
        raise HTTPException(status_code=404, detail="报告不存在。")
    data = json.loads(target.read_text(encoding="utf-8"))
    final_answer = data.get("final_answer", "")
    film_id = str((data.get("video") or {}).get("aweme_id") or target.stem)
    return {
        "ok": True,
        "report": data,
        "shot_cards": _parse_shot_prompts_from_markdown(final_answer),
        "global_anchors": extract_global_anchors_from_markdown(final_answer),
        "shots_preview": _restore_shots_preview_for_report(data),
        "generated_images_by_shot": _find_generated_images_for_film(film_id),
        "generated_videos_by_shot": _find_generated_videos_for_film(film_id),
        "muse_artifacts_by_shot": MuseRelayClient().find_artifacts_for_film(film_id),
    }


@app.post("/api/muse-relay/push")
def push_to_muse_relay(req: MuseRelayPushRequest):
    """将单镜头或全片结构化提示词原子写入 Tailscale Muse 文件接力 inbox/req-<id>.json。"""
    scope = (req.scope or "shot").strip().lower()
    if scope not in ("shot", "full"):
        raise HTTPException(status_code=400, detail="scope 仅支持 'shot'（单镜头）或 'full'（全片）。")
    if scope == "shot" and not req.shot and not req.custom_prompt.strip():
        raise HTTPException(status_code=400, detail="单镜头推送缺少 shot 提示词内容。")
    if scope == "full" and not req.shots and not req.custom_prompt.strip():
        raise HTTPException(status_code=400, detail="全片推送缺少 shots 分镜列表。")

    try:
        relay = MuseRelayClient()
        shot_title = str((req.shot or {}).get("title") or "")
        req_id = relay.generate_request_id(
            scope=scope,
            film_id=req.film_id or req.video_title,
            shot_title=shot_title,
            shot_index=req.shot_index,
        )
        prompt_text = req.custom_prompt.strip() or build_relay_prompt(
            scope=scope,
            video_title=req.video_title,
            film_id=req.film_id,
            global_anchors=req.global_anchors,
            shot=req.shot,
            shot_index=req.shot_index,
            shots=req.shots,
            prev_shot_title=req.prev_shot_title,
            extra_note=req.extra_note,
            req_id=req_id,
            aspect_ratio=req.aspect_ratio,
        )
        attachments: List[str] = []
        if req.first_frame_file.strip():
            ff_path = _resolve_generated_image_file(req.first_frame_file)
            if ff_path is not None:
                attachments.append(str(ff_path))
        res = relay.submit_request(
            prompt=prompt_text,
            req_id=req_id,
            answer_language=req.answer_language or None,
            attachment_paths=attachments or None,
        )
        res["scope"] = scope
        res["shot_index"] = req.shot_index
        res["prompt_text"] = prompt_text
        return res
    except MuseRelayError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/muse-relay/cancel/{req_id}")
def cancel_muse_relay_request(req_id: str):
    """安全移出并归档 inbox/ 中滞留的接力请求。"""
    try:
        relay = MuseRelayClient()
        return relay.cancel_queued_request(req_id)
    except MuseRelayError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/muse-relay/status/{req_id}")
def get_muse_relay_status(req_id: str):
    """轮询查询 outbox/res-<id>.json 及回传产物 artifacts/<id>/ 状态。"""
    try:
        relay = MuseRelayClient()
        return relay.get_status(req_id)
    except MuseRelayError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/muse-relay/history")
def list_muse_relay_history(limit: int = Query(default=20, ge=1, le=50)):
    """查询最近通过文件接力投递给 Muse 的任务与回复记录。"""
    relay = MuseRelayClient()
    return {
        "ok": True,
        "configured": relay.configured,
        "paused": relay.is_paused(),
        "items": relay.list_recent(limit=limit),
    }


@app.get("/api/muse-relay/artifacts/{req_id}/{filename}")
def get_muse_relay_artifact(req_id: str, filename: str):
    """安全访问 Muse 通过 scp 回传至 artifacts/<id>/<filename> 的图片或视频成品。"""
    try:
        relay = MuseRelayClient()
        target = relay.resolve_artifact_file(req_id, filename)
    except MuseRelayError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if target is None:
        raise HTTPException(status_code=404, detail="未找到对应的生成成品文件。")
    return FileResponse(str(target))


def _run_gemini_image_task(task_id: str, req: GeminiImageGenerateRequest):
    def _update(**kwargs):
        with _image_tasks_lock:
            _image_tasks[task_id].update(kwargs)
            _image_tasks[task_id]["updated_at"] = now_iso()

    try:
        _update(status="running", message="正在调用 Gemini API 生成首帧参考图...")
        gen = GeminiImageGenerator(
            api_key=req.api_key.strip() or None,
            model=req.model.strip() or None,
            aspect_ratio=req.aspect_ratio.strip() or None,
            image_size=req.image_size.strip() or None,
            output_dir=str(GENERATED_IMAGES_DIR),
        )
        res = gen.generate(
            prompt=req.prompt,
            per_second=req.per_second,
            global_anchors=req.global_anchors,
            extra_note=req.extra_note,
            film_id=req.film_id,
            shot_index=req.shot_index,
        )
        res["image_url"] = f"/generated-images/{res['file_name']}"
        _update(
            status="completed",
            message="Gemini 参考图生成完成",
            result=res,
        )
    except Exception as exc:  # noqa: BLE001
        _update(status="failed", error=str(exc), message=f"生图失败: {exc}")


@app.post("/api/media/generate-image")
def start_gemini_image_task(req: GeminiImageGenerateRequest):
    """优先以「逐秒拆解时间轴」作为最终提示词异步调用 Gemini API 生成首帧参考图（缺省时兼容回退 prompt）。"""
    if not (req.per_second or "").strip() and not (req.prompt or "").strip():
        raise HTTPException(status_code=400, detail="缺少用于生成的逐秒拆解时间轴或提示词内容。")
    gen = GeminiImageGenerator(
        api_key=req.api_key.strip() or None,
        model=req.model.strip() or None,
        aspect_ratio=req.aspect_ratio.strip() or None,
        image_size=req.image_size.strip() or None,
        output_dir=str(GENERATED_IMAGES_DIR),
    )
    try:
        gen.validate()
    except GeminiImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    task_id = uuid.uuid4().hex[:12]
    with _image_tasks_lock:
        _image_tasks[task_id] = {
            "task_id": task_id,
            "status": "pending",
            "message": "已提交生图任务...",
            "model": gen.model,
            "aspect_ratio": gen.aspect_ratio,
            "image_size": gen.image_size,
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "result": None,
            "error": "",
        }
    threading.Thread(target=_run_gemini_image_task, args=(task_id, req), daemon=True).start()
    return {"ok": True, "task_id": task_id, "model": gen.model}


@app.get("/api/media/image-tasks/{task_id}")
def get_gemini_image_task(task_id: str):
    with _image_tasks_lock:
        task = _image_tasks.get(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="生图任务不存在。")
        return dict(task)


@app.get("/api/media/images")
def list_generated_images(limit: int = Query(default=24, ge=1, le=60)):
    """列出本地已通过 Gemini API 生成的参考图记录。"""
    items = []
    for f in sorted(GENERATED_IMAGES_DIR.glob("gen_*.*"), key=lambda x: x.stat().st_mtime, reverse=True)[:limit]:
        if f.name.startswith(".") or f.stat().st_size <= 0:
            continue
        items.append(
            {
                "name": f.name,
                "size_bytes": f.stat().st_size,
                "url": f"/generated-images/{f.name}",
            }
        )
    return {"ok": True, "images": items}


def _run_gemini_video_task(task_id: str, req: GeminiVideoGenerateRequest, first_frame_path: Optional[str]):
    def _update(**kwargs):
        with _video_tasks_lock:
            if task_id in _video_tasks:
                _video_tasks[task_id].update(kwargs)
                _video_tasks[task_id]["updated_at"] = now_iso()

    try:
        mode_label = "首帧图生视频（I2V）" if first_frame_path else "导演脚本文生视频（T2V）"
        _update(status="running", message=f"正在调用多模态视频 API 执行{mode_label}（约 1~3 分钟）...")
        gen = GeminiVideoGenerator(
            api_key=req.api_key.strip() or None,
            model=req.model.strip() or None,
            aspect_ratio=req.aspect_ratio.strip() or None,
            resolution=req.resolution.strip() or None,
            duration_sec=req.duration_sec,
            output_dir=str(GENERATED_VIDEOS_DIR),
        )
        res = gen.generate(
            prompt=req.prompt,
            global_anchors=req.global_anchors,
            extra_note=req.extra_note,
            first_frame_path=first_frame_path,
            film_id=req.film_id,
            shot_index=req.shot_index,
        )
        res["video_url"] = f"/generated-videos/{res['file_name']}"
        _update(
            status="completed",
            message="多模态视频生成完成",
            result=res,
        )
    except Exception as exc:  # noqa: BLE001
        _update(status="failed", error=str(exc), message=f"视频生成失败: {exc}")


@app.post("/api/media/generate-video")
def start_gemini_video_task(req: GeminiVideoGenerateRequest):
    """通过官方多模态视频 API 异步生成镜头视频（自动优先结合本镜定稿首帧参考图 + 编导运镜脚本）。"""
    if not (req.prompt or "").strip():
        raise HTTPException(status_code=400, detail="缺少用于视频生成的导演运镜脚本内容。")

    ff_path_obj = _resolve_generated_image_file(req.first_frame_file) if req.first_frame_file.strip() else None
    gen = GeminiVideoGenerator(
        api_key=req.api_key.strip() or None,
        model=req.model.strip() or None,
        aspect_ratio=req.aspect_ratio.strip() or None,
        resolution=req.resolution.strip() or None,
        duration_sec=req.duration_sec,
        output_dir=str(GENERATED_VIDEOS_DIR),
    )
    try:
        gen.validate()
    except GeminiVideoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    task_id = uuid.uuid4().hex[:12]
    with _video_tasks_lock:
        _video_tasks[task_id] = {
            "task_id": task_id,
            "status": "pending",
            "message": "已提交多模态视频生成任务...",
            "model": gen.model,
            "aspect_ratio": gen.aspect_ratio,
            "resolution": gen.resolution,
            "duration_sec": gen.duration_sec,
            "first_frame_used": ff_path_obj.name if ff_path_obj else "",
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "result": None,
            "error": "",
        }
    threading.Thread(
        target=_run_gemini_video_task,
        args=(task_id, req, str(ff_path_obj) if ff_path_obj else None),
        daemon=True,
    ).start()
    return {
        "ok": True,
        "task_id": task_id,
        "model": gen.model,
        "resolution": gen.resolution,
        "duration_sec": gen.duration_sec,
        "first_frame_used": ff_path_obj.name if ff_path_obj else "",
    }


@app.get("/api/media/video-tasks/{task_id}")
def get_gemini_video_task(task_id: str):
    with _video_tasks_lock:
        task = _video_tasks.get(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="视频生成任务不存在。")
        return dict(task)


@app.get("/api/media/videos")
def list_generated_videos(limit: int = Query(default=24, ge=1, le=60)):
    """列出本地已通过多模态视频 API 生成的 MP4 视频。"""
    items = []
    for f in sorted(GENERATED_VIDEOS_DIR.glob("vid_*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True)[:limit]:
        if f.name.startswith(".") or f.stat().st_size <= 0:
            continue
        items.append(
            {
                "name": f.name,
                "size_bytes": f.stat().st_size,
                "url": f"/generated-videos/{f.name}",
            }
        )
    return {"ok": True, "videos": items}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
