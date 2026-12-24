# -*- coding: utf-8 -*-
"""
抖音视频流一步镜头切分（Shot Detection）与关键帧抽取引擎（零 MP4 落盘）。

核心设计：
- 无需下载或上传本地 MP4 文件；
- 由 ffmpeg 直接携带精简请求头（Referer + User-Agent）拉取 540p/720p 适中码率视频流，
  通过内存管道（image2pipe）按采样帧率实时输出 MJPEG 帧；
- Python 在内存中完成镜头硬切检测与每个镜头的 起/承/落 关键帧精选后仅将关键帧图片落盘，
  全程 0 字节 MP4 落盘。
"""
import asyncio
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.sources.utils import extract_video_id

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FRAMES_ROOT = PROJECT_ROOT / "data" / "extracted_frames"
DEFAULT_USER_DATA_DIR = PROJECT_ROOT / "browser_data" / "dy_user_data_dir"
DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def _compute_hsv_hist(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame, (160, 90))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def _detect_standard_aspect_ratio(width: int, height: int) -> str:
    """根据解码后的真实宽高比匹配最接近的常见标准画幅比例，避免横屏/方图误判。"""
    if width <= 0 or height <= 0:
        return "9:16"
    ratio = width / float(height)
    candidates = [
        ("9:16", 9.0 / 16.0),
        ("3:4", 3.0 / 4.0),
        ("4:5", 4.0 / 5.0),
        ("1:1", 1.0),
        ("4:3", 4.0 / 3.0),
        ("16:9", 16.0 / 9.0),
        ("21:9", 21.0 / 9.0),
    ]
    return min(candidates, key=lambda pair: abs(ratio - pair[1]))[0]


def _compute_struct_corr(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """计算两帧缩放灰度图的空间结构相关系数（能捕捉同色调下近景切全景等构图突变）。"""
    a = prev_gray.astype(np.float32).ravel()
    b = curr_gray.astype(np.float32).ravel()
    a = a - float(np.mean(a))
    b = b - float(np.mean(b))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-5:
        return 1.0
    return float(np.dot(a, b) / denom)


def _format_time_range(start_sec: float, end_sec: float) -> str:
    return f"{int(start_sec // 60):02d}:{start_sec % 60:04.1f} - {int(end_sec // 60):02d}:{end_sec % 60:04.1f}"


def _sample_points_for_shot(
    sf: int,
    ef: int,
    total_frames: int,
    dur: float,
    sample_fps: float = 2.0,
    max_frames_per_shot: int = 60,
) -> List[Tuple[str, int]]:
    """按每秒至少 1 帧（1fps 逐秒采样）抽取镜头关键帧，支持精确到每秒的画面与动态拆解。

    规则：
    - 镜头覆盖的每一整秒均抽取 1 帧（如 第00s、第01s、第02s……），确保无跳秒；
    - 短镜头（<2s）保留起/中/落关键帧；
    - 超长单镜头（超过 max_frames_per_shot 秒）自动按均匀步长采样并封顶，防止单镜头帧数无限膨胀。
    """
    if total_frames <= 0:
        return []
    safe_fps = max(0.5, float(sample_fps or 2.0))
    span = max(1, ef - sf)
    f_start = min(total_frames - 1, max(0, sf))
    f_end = min(total_frames - 1, max(f_start, ef - 1))

    if dur < 1.8:
        points: List[Tuple[str, int]] = [
            (f"第{int(f_start / safe_fps):02d}s_起", f_start),
            (f"第{int((sf + span // 2) / safe_fps):02d}s_承", min(total_frames - 1, sf + span // 2)),
            (f"第{int(f_end / safe_fps):02d}s_落", f_end),
        ]
        return points

    start_sec_int = int(sf / safe_fps)
    end_sec_int = int(f_end / safe_fps)
    sec_list = list(range(start_sec_int, end_sec_int + 1))

    # 超长单镜头做安全封顶，优先保证均匀覆盖起止全段
    if len(sec_list) > max_frames_per_shot:
        step = len(sec_list) / float(max_frames_per_shot)
        sec_list = [sec_list[min(len(sec_list) - 1, int(i * step))] for i in range(max_frames_per_shot)]
        if sec_list[-1] != end_sec_int:
            sec_list[-1] = end_sec_int

    points = []
    for sec in sec_list:
        pos = min(f_end, max(f_start, int(round(sec * safe_fps))))
        points.append((f"第{sec:02d}s", pos))

    # 若镜头末帧距离最后一个整秒采样点 >= 0.45s，补充尾帧避免漏看镜头收尾变化
    if points and (f_end - points[-1][1]) >= max(1, int(round(0.45 * safe_fps))):
        points.append((f"第{int(f_end / safe_fps):02d}s_尾", f_end))

    return points


def rank_play_urls_for_ffmpeg(aweme: Any) -> List[str]:
    """从抖音 aweme_detail 中提取并排序最适合 ffmpeg 快速拉流抽帧的视频流地址。"""
    if not isinstance(aweme, dict):
        return []
    video = aweme.get("video") or {}
    if not isinstance(video, dict):
        return []

    scored: List[Tuple[Tuple[int, int, int, int], str]] = []
    seen = set()

    def _add_candidate(u: str, bitrate: int = 0) -> None:
        if not isinstance(u, str) or not u.startswith("http") or u in seen:
            return
        seen.add(u)
        bad_wm = 1 if ("watermark=1" in u or "playwm" in u) else 0
        bad_exp = 1 if "experiment" in u else 0
        br_dist = abs(bitrate - 900_000) if bitrate > 0 else 1_200_000
        not_vod = 0 if ("douyinvod.com" in u or "zjcdn.com" in u) else 1
        scored.append(((bad_wm, bad_exp, not_vod, br_dist), u))

    bit_rates = video.get("bit_rate") or []
    if isinstance(bit_rates, list):
        for br in bit_rates:
            if not isinstance(br, dict):
                continue
            bitrate_val = int(br.get("bit_rate") or 0)
            pa = br.get("play_addr") or {}
            if isinstance(pa, dict):
                for u in pa.get("url_list") or []:
                    _add_candidate(u, bitrate=bitrate_val)

    for key in ("play_addr", "play_addr_h264", "download_addr"):
        addr = video.get(key) or {}
        if isinstance(addr, dict):
            for u in addr.get("url_list") or []:
                _add_candidate(u, bitrate=0)

    scored.sort(key=lambda pair: pair[0])
    return [u for _, u in scored]


def _split_mjpeg_stream(raw_bytes: bytes) -> List[bytes]:
    """从 ffmpeg image2pipe 输出的 MJPEG 字节流中拆分出每一张完整 JPEG 帧。"""
    frames: List[bytes] = []
    pos = 0
    n = len(raw_bytes)
    while pos < n:
        soi = raw_bytes.find(b"\xff\xd8", pos)
        if soi < 0:
            break
        eoi = raw_bytes.find(b"\xff\xd9", soi + 2)
        if eoi < 0:
            break
        frames.append(raw_bytes[soi : eoi + 2])
        pos = eoi + 2
    return frames


def extract_shots_from_stream_url(
    stream_url: str,
    output_dir: str,
    aweme_id: str = "",
    sample_fps: float = 2.0,
    hist_corr_threshold: float = 0.55,
    mad_threshold: float = 28.0,
    min_shot_sec: float = 1.0,
    max_shots: int = 12,
    timeout_sec: int = 35,
    max_stream_sec: int = 180,
) -> Dict[str, Any]:
    """ffmpeg 带精简请求头直连拉流 + 内存管道一步切分镜头与抽帧（全程 0 字节 MP4 落盘）。"""
    headers_str = f"Referer: https://www.douyin.com/\r\nUser-Agent: {DEFAULT_UA}\r\n"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-rw_timeout",
        "12000000",
        "-headers",
        headers_str,
        "-t",
        str(max(10, int(max_stream_sec))),
        "-i",
        stream_url,
        "-vf",
        f"fps={sample_fps},scale='min(720,iw)':-2",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-q:v",
        "4",
        "pipe:1",
    ]

    last_err = ""
    raw_mjpeg = b""
    for strip_proxy in (True, False):
        env = os.environ.copy()
        if strip_proxy:
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
                env.pop(k, None)
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                timeout=max(15, int(timeout_sec)),
            )
            if proc.stdout and b"\xff\xd8" in proc.stdout:
                raw_mjpeg = proc.stdout
                break
            err_text = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
            last_err = err_text[-260:] if err_text else f"ffmpeg 返回码 {proc.returncode} 且未读取到帧"
        except subprocess.TimeoutExpired as exc:
            partial = exc.stdout if isinstance(exc.stdout, (bytes, bytearray)) else b""
            if partial and b"\xff\xd8" in partial:
                raw_mjpeg = bytes(partial)
                break
            last_err = f"ffmpeg 拉流超时（>{timeout_sec}s）"
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)

    if not raw_mjpeg:
        return {"ok": False, "error": last_err or "ffmpeg 拉流未产出有效画面帧"}

    jpeg_list = _split_mjpeg_stream(raw_mjpeg)
    if not jpeg_list:
        return {"ok": False, "error": "MJPEG 管道未解析出完整 JPEG 帧"}

    decoded_meta_w, decoded_meta_h = 0, 0
    cut_indices: List[int] = [0]
    min_shot_frames = max(1, int(round(min_shot_sec * sample_fps)))
    prev_hist: Optional[np.ndarray] = None
    prev_gray: Optional[np.ndarray] = None
    luma_by_idx: Dict[int, float] = {}

    for idx, jpg_bytes in enumerate(jpeg_list):
        arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            continue
        if decoded_meta_w == 0:
            decoded_meta_h, decoded_meta_w = frame.shape[:2]
        curr_hist = _compute_hsv_hist(frame)
        curr_gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
        luma_by_idx[idx] = float(np.mean(curr_gray))
        if prev_hist is not None and prev_gray is not None:
            corr = float(cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_CORREL))
            mad = float(np.mean(cv2.absdiff(prev_gray, curr_gray)))
            struct_corr = _compute_struct_corr(prev_gray, curr_gray)
            # 平衡抗摇拍误切与景别突变真硬切：
            # 1) 色调与像素双突变（跨场景硬切）
            # 2) 同色调下空间结构剧烈失配 + 像素差明显（如近景灌木直接硬切全景湖面）
            is_cut = (
                (corr < hist_corr_threshold and mad > mad_threshold * 0.78)
                or (corr < 0.35 and mad > mad_threshold * 0.5)
                or (struct_corr < 0.22 and mad > mad_threshold * 0.68)
            )
            if is_cut and (idx - cut_indices[-1]) >= min_shot_frames:
                cut_indices.append(idx)
        prev_hist = curr_hist
        prev_gray = curr_gray

    total_sampled = len(jpeg_list)
    duration_sec = round(total_sampled / sample_fps, 2)
    boundaries = cut_indices + [total_sampled]
    shot_ranges = [(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)]
    truncated = len(shot_ranges) > max_shots
    shot_ranges = shot_ranges[:max_shots]

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    for old_jpg in out_root.glob("shot_*.jpg"):
        old_jpg.unlink(missing_ok=True)

    shots: List[Dict[str, Any]] = []
    for shot_idx, (sf, ef) in enumerate(shot_ranges, start=1):
        start_sec = round(sf / sample_fps, 2)
        end_sec = round(min(ef, total_sampled) / sample_fps, 2)
        dur = round(max(0.2, end_sec - start_sec), 2)

        frame_records: List[Dict[str, Any]] = []
        used_pos = set()
        # 若某镜首帧为黑屏渐入（平均亮度 < 18），且镜内后续有有效亮帧，自动跳过黑帧避免污染首帧参考图
        eff_sf = sf
        if eff_sf < ef - 1 and luma_by_idx.get(eff_sf, 255.0) < 18.0:
            for probe in range(eff_sf + 1, min(ef, eff_sf + 3)):
                if luma_by_idx.get(probe, 0.0) >= 22.0:
                    eff_sf = probe
                    break
        for label, f_pos in _sample_points_for_shot(eff_sf, ef, total_sampled, dur, sample_fps=sample_fps):
            if f_pos in used_pos or f_pos >= total_sampled:
                continue
            used_pos.add(f_pos)
            t_sec = round(f_pos / sample_fps, 2)
            img_file = out_root / f"shot_{shot_idx:02d}_{label}_{t_sec:.2f}s.jpg"
            img_file.write_bytes(jpeg_list[f_pos])
            frame_records.append(
                {
                    "stage": label,
                    "timestamp_sec": t_sec,
                    "frame_index": f_pos,
                    "image_path": str(img_file),
                }
            )

        shots.append(
            {
                "shot_id": shot_idx,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "duration_sec": dur,
                "time_range": _format_time_range(start_sec, end_sec),
                "frames": frame_records,
            }
        )

    aspect_ratio = _detect_standard_aspect_ratio(decoded_meta_w, decoded_meta_h)
    return {
        "ok": True,
        "mode": "ffmpeg_stream_direct",
        "video": {
            "aweme_id": aweme_id,
            "file_name": f"douyin_{aweme_id}" if aweme_id else "douyin_stream",
            "width": decoded_meta_w,
            "height": decoded_meta_h,
            "aspect_ratio": aspect_ratio,
            "fps": sample_fps,
            "frame_count": total_sampled,
            "duration_sec": duration_sec,
        },
        "shot_count": len(shots),
        "avg_shot_sec": round(duration_sec / max(1, len(shots)), 2),
        "truncated": truncated,
        "frames_dir": str(out_root),
        "shots": shots,
    }


async def _resolve_fresh_play_urls_async(aweme_id: str, timeout_ms: int = 30000) -> Tuple[List[str], str]:
    """复用已扫码持久化的浏览器登录态，通过同源 fetch 获取新鲜的 1KB 详情 JSON 并提取排序后的视频流列表。"""
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        return [], "未安装 playwright，无法获取抖音视频流地址。"

    stealth_path = PROJECT_ROOT / "libs" / "stealth.min.js"
    async with async_playwright() as p:
        context = None
        browser = None
        try:
            if DEFAULT_USER_DATA_DIR.exists():
                for channel_opt in ("chrome", None):
                    try:
                        kw: Dict[str, Any] = dict(
                            user_data_dir=str(DEFAULT_USER_DATA_DIR),
                            headless=True,
                            viewport={"width": 1280, "height": 800},
                            user_agent=DEFAULT_UA,
                            locale="zh-CN",
                            args=["--disable-blink-features=AutomationControlled"],
                        )
                        if channel_opt:
                            kw["channel"] = channel_opt
                        context = await p.chromium.launch_persistent_context(**kw)
                        break
                    except Exception:
                        context = None
            if context is None:
                browser = await p.chromium.launch(headless=True, args=["--disable-blink-features=AutomationControlled"])
                context = await browser.new_context(
                    viewport={"width": 1280, "height": 800},
                    user_agent=DEFAULT_UA,
                    locale="zh-CN",
                )

            if stealth_path.is_file():
                await context.add_init_script(path=str(stealth_path))

            pages = context.pages
            page = pages[0] if pages else await context.new_page()
            try:
                await page.goto("https://www.douyin.com", wait_until="commit", timeout=timeout_ms)
            except Exception:
                pass
            for _ in range(12):
                try:
                    if len(await page.content()) > 5000:
                        break
                except Exception:
                    pass
                await asyncio.sleep(1)

            raw_cookies = await context.cookies()
            cookie_dict = {c["name"]: c["value"] for c in raw_cookies if c.get("name")}
            cookie_str = "; ".join(f"{k}={v}" for k, v in cookie_dict.items())

            from media_platform.douyin.client import DOUYINClient

            dy_client = DOUYINClient(
                proxies=None,
                headers={
                    "User-Agent": DEFAULT_UA,
                    "Cookie": cookie_str,
                    "Host": "www.douyin.com",
                    "Origin": "https://www.douyin.com/",
                    "Referer": "https://www.douyin.com/",
                    "Content-Type": "application/json;charset=UTF-8",
                },
                playwright_page=page,
                cookie_dict=cookie_dict,
                task_id="stream_resolver",
                user_id="stream_resolver",
                stop_event=asyncio.Event(),
            )
            try:
                detail = await dy_client.get_video_by_id(aweme_id)
                urls = rank_play_urls_for_ffmpeg(detail)
                if urls:
                    return urls, ""
                return [], "抖音详情接口未返回有效视频流地址（可能登录态已过期，请重新扫码登录）。"
            finally:
                await dy_client.close()
        except Exception as exc:  # noqa: BLE001
            return [], f"解析抖音视频流地址失败: {exc}"
        finally:
            try:
                if context is not None:
                    await context.close()
            except Exception:
                pass
            try:
                if browser is not None:
                    await browser.close()
            except Exception:
                pass


def resolve_douyin_stream_urls(aweme_id: str) -> Tuple[List[str], str]:
    """在独立 ProactorEventLoop 线程中安全解析抖音新鲜流地址列表（兼容 Windows + FastAPI）。"""
    holder: Dict[str, Any] = {}

    def _worker():
        loop = asyncio.ProactorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            holder["result"] = loop.run_until_complete(_resolve_fresh_play_urls_async(aweme_id))
        except Exception as exc:  # noqa: BLE001
            holder["result"] = ([], str(exc))
        finally:
            try:
                loop.close()
            except Exception:
                pass

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join()
    return holder.get("result", ([], "解析线程未返回结果"))


def extract_douyin_stream_shots(
    aweme_id: str = "",
    video_url: str = "",
    play_url: str = "",
    output_dir: Optional[str] = None,
    max_shots: int = 12,
    sample_fps: float = 2.0,
) -> Dict[str, Any]:
    """在线抖音视频一步流式抽帧（零 MP4 落盘）。"""
    vid = (aweme_id or "").strip() or extract_video_id(video_url)
    if not vid and not play_url.strip():
        return {"ok": False, "error": "缺少有效的抖音作品 ID、视频链接或 play_url。"}

    out_dir = output_dir or str(DEFAULT_FRAMES_ROOT / f"dy_{vid or abs(hash(play_url)) % 10000000}")
    last_err = ""

    if play_url.strip().startswith("http"):
        res = extract_shots_from_stream_url(
            stream_url=play_url.strip(),
            output_dir=out_dir,
            aweme_id=vid,
            sample_fps=sample_fps,
            max_shots=max_shots,
        )
        if res.get("ok"):
            return res
        last_err = str(res.get("error", ""))

    if vid:
        urls, resolve_err = resolve_douyin_stream_urls(vid)
        if not urls:
            return {"ok": False, "aweme_id": vid, "error": resolve_err or last_err or "未获取到有效视频流地址"}
        for candidate_url in urls[:4]:
            res = extract_shots_from_stream_url(
                stream_url=candidate_url,
                output_dir=out_dir,
                aweme_id=vid,
                sample_fps=sample_fps,
                max_shots=max_shots,
            )
            if res.get("ok"):
                return res
            last_err = str(res.get("error", ""))

    return {"ok": False, "aweme_id": vid, "error": last_err or "ffmpeg 流式拉流抽帧失败"}
