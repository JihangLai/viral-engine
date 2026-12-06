# -*- coding: utf-8 -*-
"""
Playwright 补全视频元数据（可选、实验性，默认关闭）

为什么需要它：
- douyin-open-cli 的 `video list` / `user favorites` 只回视频 ID，
  `video text` 只回高清文案。CLI 里没有任何命令能返回时长、点赞、
  播放、标签。想拿到这些，只能再走一步：用已登录的浏览器打开视频页，
  从页面里提取。
- yt-dlp 不用登录就能试，但 2026-12-06 实测对抖音直接报 403，
  提示需要 fresh cookies，不作为首选。
- 本模块复用项目已有的 Playwright（requirements / Dockerfile 里都有，
  run_douyin_custom.py 也是 Playwright），打开视频页后：
  1. 读 <video> 元素的 duration（最准的时长来源，单位秒）；
  2. 读页面 __NEXT_DATA__ 里的 aweme 详情（标题、时长毫秒、点赞/评论/
     分享数、标签）；
  3. 都拿不到时返回未知，不编造数字。

用法（只在需要时长/热度时手动调用，不要放进默认拉取流程）：
    from src.sources.douyin_page import enrich_videos_with_page
    videos, report = enrich_videos_with_page(videos, max_videos=5)
    print(report)  # {'ok': 3, 'failed': [...], 'note': ...}

注意：抖音页面结构会变，提取失败是正常的——失败时原视频对象不动，
只在 report 里说明。不要因为这里失败就中断整个拉取。
"""
import json
import re
from typing import Any, Dict, List, Tuple


def _walk(obj: Any, depth: int = 0):
    """深度遍历 dict/list，产出所有 dict 节点。"""
    if depth > 8:
        return
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _walk(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v, depth + 1)


def extract_from_next_data(data: Any) -> Dict[str, Any]:
    """从 __NEXT_DATA__ 解析出的 JSON 里找 aweme 详情。"""
    out: Dict[str, Any] = {}
    for node in _walk(data):
        # aweme 详情节点的特征：同时有 desc 和 video.duration / statistics
        if "desc" in node and ("video" in node or "statistics" in node):
            desc = str(node.get("desc") or "").strip()
            if desc:
                out["title"] = desc
            video = node.get("video") or {}
            if isinstance(video, dict):
                dur = video.get("duration")
                if dur:
                    try:
                        out["duration_ms"] = int(dur)
                    except (ValueError, TypeError):
                        pass
            stats = node.get("statistics") or {}
            if isinstance(stats, dict):
                for key in ("digg_count", "comment_count", "share_count", "play_count"):
                    if stats.get(key) is not None:
                        out.setdefault("stats", {})[key] = stats[key]
            extra = node.get("text_extra") or []
            tags = []
            if isinstance(extra, list):
                for ex in extra:
                    if isinstance(ex, dict) and ex.get("hashtag_name"):
                        tags.append(str(ex["hashtag_name"]))
            if tags:
                out["tags"] = ",".join(tags)
            if out:
                return out
    return out


def extract_from_page_html(html: str) -> Dict[str, Any]:
    """从视频页 HTML 里找 __NEXT_DATA__ 并解析；找不到返回 {}。"""
    m = re.search(
        r'<script[^>]*id="__NEXT_DATA__"[^>]*>(.*?)</script>',
        html or "", re.DOTALL,
    )
    if not m:
        return {}
    try:
        data = json.loads(m.group(1))
    except json.JSONDecodeError:
        return {}
    return extract_from_next_data(data)


def extract_from_page_text(text: str) -> Dict[str, Any]:
    """兜底：从页面可见文本里抠点赞/评论数（格式常变，只做尽力提取）。"""
    out: Dict[str, Any] = {}
    m = re.search(r"点赞\s*([0-9.,]+[万千]?)", text or "")
    if m:
        out["digg_text"] = m.group(1)
    return out


def enrich_videos_with_page(videos: List[Any], headless: bool = True,
                            timeout_ms: int = 20000, max_videos: int = 5) -> Tuple[List[Any], Dict[str, Any]]:
    """用 Playwright 打开视频页，补时长/热度/标题。最佳努力，单条失败不中断。

    videos 是 VideoItem 列表（需要 video_url / aweme_id）。
    返回 (videos, report)，report 形如 {'ok': 2, 'failed': [{'id': ..., 'reason': ...}]}。
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return videos, {"ok": 0, "failed": [],
                        "note": "未安装 playwright：pip install playwright 后再用，或先走 video text 补全。"}

    ok = 0
    failed: List[Dict[str, str]] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        try:
            page = browser.new_page()
            for v in videos[:max(0, int(max_videos))]:
                url = getattr(v, "video_url", "") or ""
                vid = getattr(v, "aweme_id", "") or ""
                if not url:
                    continue
                # 已有时长和热度就跳过，不浪费一次页面访问
                if getattr(v, "duration_ms", 0) and getattr(v, "heat", 0):
                    continue
                try:
                    page.goto(url, timeout=timeout_ms, wait_until="domcontentloaded")
                    page.wait_for_timeout(2500)
                    meta = extract_from_page_html(page.content())
                    # <video> 元素的 duration 是最准的时长（秒，浮点）
                    try:
                        dur_s = page.evaluate(
                            "() => { const el = document.querySelector('video');"
                            " return el && isFinite(el.duration) ? el.duration : null; }")
                        if dur_s:
                            meta["duration_ms"] = int(float(dur_s) * 1000)
                    except Exception:
                        pass
                    if meta.get("duration_ms"):
                        v.duration_ms = int(meta["duration_ms"])
                    if meta.get("title") and (not v.title or v.title.startswith("作品 ")):
                        v.title = str(meta["title"])[:80]
                    if meta.get("tags") and not v.tags:
                        v.tags = str(meta["tags"])
                    stats = meta.get("stats") or {}
                    if stats.get("digg_count") is not None and not v.heat:
                        v.heat = int(stats["digg_count"])
                    if meta:
                        ok += 1
                    else:
                        failed.append({"id": vid, "reason": "页面里没找到可用元数据"})
                except Exception as e:  # noqa: BLE001 - 单条失败只记录
                    failed.append({"id": vid, "reason": f"{type(e).__name__}: {e}"[:200]})
        finally:
            browser.close()
    return videos, {"ok": ok, "failed": failed,
                    "note": "时长来自页面 <video> 或 __NEXT_DATA__；失败的条目保持原值。"}
