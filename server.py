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
from src.domain.models import VideoItem, now_iso  # noqa: E402
from src.sources import (  # noqa: E402
    DouyinCrawlerSource,
    GeminiImageError,
    GeminiImageGenerator,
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
REPORTS_DIR = DATA_DIR / "breakdown_reports"
WEB_DIR = ROOT_DIR / "web"

for d in (EXTRACTED_FRAMES_DIR, GENERATED_IMAGES_DIR, REPORTS_DIR, WEB_DIR):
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

_image_tasks_lock = threading.Lock()
_image_tasks: Dict[str, Dict[str, Any]] = {}


def _to_frame_url(img_path: str) -> str:
    try:
        rel = Path(img_path).resolve().relative_to(EXTRACTED_FRAMES_DIR.resolve())
        return "/frames/" + rel.as_posix()
    except Exception:
        return ""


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
                r"-\s*\*\*逐秒拆解时间轴(?:（Per-Second Breakdown）)?\*\*[：:]\s*\r?\n"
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
    global_anchors: str = ""
    shot: Optional[Dict[str, Any]] = None
    shot_index: int = 1
    prev_shot_title: str = ""
    shots: List[Dict[str, Any]] = Field(default_factory=list)
    extra_note: str = ""
    answer_language: str = ""
    custom_prompt: str = ""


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
    return {
        "default_mode": secrets.AGENT_MODE,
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


def _run_analyze_task(task_id: str, req: AnalyzeRequest):
    def _update(**kwargs):
        with _tasks_lock:
            _tasks[task_id].update(kwargs)
            _tasks[task_id]["updated_at"] = now_iso()

    try:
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

        _update(message=f"正在通过 ffmpeg 直连拉流抽帧（作品 {item.aweme_id}，不下载 MP4）...")
        shots_preview = extract_douyin_stream_shots(
            aweme_id=item.aweme_id,
            video_url=item.video_url,
            play_url=item.play_url,
            max_shots=12,
        )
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
            progress_callback=lambda msg: _update(message=msg),
        )
        saved_paths = DouyinBreakdownAgent.save_report(result) if req.save else {}
        shot_cards = _parse_shot_prompts_from_markdown(result.final_answer)
        global_anchors = extract_global_anchors_from_markdown(result.final_answer)

        _update(
            status="completed",
            message="逐帧拆解完成",
            result=result.model_dump(),
            saved_paths=saved_paths,
            shot_cards=shot_cards,
            global_anchors=global_anchors,
            shots_preview=shots_preview,
        )
    except Exception as exc:
        _update(status="failed", error=str(exc), message=f"拆解失败: {exc}")


@app.post("/api/agent/analyze")
def start_analyze_task(req: AnalyzeRequest):
    try:
        cfg = _build_model_cfg(req)
        validate_model_config(cfg)
    except ModelConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    task_id = uuid.uuid4().hex[:12]
    with _tasks_lock:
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
            "error": "",
        }
    threading.Thread(target=_run_analyze_task, args=(task_id, req), daemon=True).start()
    return {"ok": True, "task_id": task_id}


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
    return {
        "ok": True,
        "report": data,
        "shot_cards": _parse_shot_prompts_from_markdown(final_answer),
        "global_anchors": extract_global_anchors_from_markdown(final_answer),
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
        )
        res = relay.submit_request(
            prompt=prompt_text,
            req_id=req_id,
            answer_language=req.answer_language or None,
        )
        res["scope"] = scope
        res["shot_index"] = req.shot_index
        return res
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
