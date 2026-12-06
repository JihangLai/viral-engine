# -*- coding: utf-8 -*-
"""
Playwright 补全视频元数据（可选、实验性，默认关闭）

多源提取优先级（从最稳定到兜底）：
1. 拦截页面发出的抖音官方 Web XHR 详情接口（/aweme/v1/web/aweme/detail/ 等）；
2. 解析 HTML 中的 RENDER_DATA（URL 编码 JSON，抖音 Web 端常见结构）或 __NEXT_DATA__；
3. 读取页面 <video> 元素的 duration（最准的时长来源，单位秒）；
4. 兜底解析 <meta name="description"> 与页面可见文本的中文点赞数（如“1.2万”）。

反检测配置：
- 自动加载项目内置 libs/stealth.min.js、桌面 Chrome UA 与 zh-CN locale；
- 若环境变量 DY_COOKIES 已配置，自动注入 .douyin.com Cookie 以提高页面通过率；
- 最佳努力策略：单条失败或遇到验证页不影响主流程，仅记录在 report 中。
"""
import asyncio
import html as html_lib
import json
import os
import re
import sys
import threading
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from douyin_cli_client import is_placeholder_title

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def parse_cn_count(text: str) -> int:
    """解析中文简写数量（如 '1.2万' -> 12000，'3.5千' -> 3500，'888' -> 888）。"""
    raw = (text or "").strip().replace(",", "")
    if not raw:
        return 0
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*([万千wWkK亿]?)$", raw)
    if not m:
        return 0
    num = float(m.group(1))
    unit = m.group(2)
    mult = {
        "": 1,
        "千": 1_000,
        "k": 1_000,
        "K": 1_000,
        "万": 10_000,
        "w": 10_000,
        "W": 10_000,
        "亿": 100_000_000,
    }.get(unit, 1)
    return int(round(num * mult))


def _walk(obj: Any, depth: int = 0):
    """深度遍历 dict/list，产出所有 dict 节点。"""
    if depth > 10:
        return
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _walk(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v, depth + 1)


def extract_from_aweme_detail(node: Any) -> Dict[str, Any]:
    """从单个 aweme_detail / aweme 字典中提取标准元数据。"""
    if not isinstance(node, dict):
        return {}
    out: Dict[str, Any] = {}
    desc = str(node.get("desc") or node.get("title") or "").strip()
    if desc:
        out["title"] = desc

    video = node.get("video") or {}
    if isinstance(video, dict):
        dur = video.get("duration")
        if dur:
            try:
                f = float(dur)
                if f > 0:
                    out["duration_ms"] = int(round(f * 1000)) if (isinstance(dur, float) or f < 1000) else int(f)
            except (ValueError, TypeError):
                pass

    stats = node.get("statistics") or node.get("stats") or {}
    if isinstance(stats, dict):
        for key in ("digg_count", "comment_count", "share_count", "play_count"):
            val = stats.get(key)
            if val is not None:
                try:
                    out.setdefault("stats", {})[key] = int(val)
                except (ValueError, TypeError):
                    pass

    extra = node.get("text_extra") or node.get("textExtra") or []
    tags: List[str] = []
    if isinstance(extra, list):
        for ex in extra:
            if isinstance(ex, dict):
                tag = ex.get("hashtag_name") or ex.get("hashtagName")
                if tag:
                    tags.append(str(tag))
    if not tags and desc:
        tags = re.findall(r"#([^\s#]+)", desc)
    if tags:
        out["tags"] = ",".join(dict.fromkeys(tags))

    return out


def extract_from_next_data(data: Any) -> Dict[str, Any]:
    """从任意嵌套 JSON（RENDER_DATA / __NEXT_DATA__ / XHR 响应）中查找 aweme 详情。"""
    if isinstance(data, dict) and isinstance(data.get("aweme_detail"), dict):
        res = extract_from_aweme_detail(data["aweme_detail"])
        if res:
            return res

    for node in _walk(data):
        if "desc" in node and ("video" in node or "statistics" in node or "stats" in node):
            res = extract_from_aweme_detail(node)
            if res:
                return res
    return {}


def extract_from_page_html(html: str) -> Dict[str, Any]:
    """
    从视频页 HTML 提取元数据：
    1. <script id="RENDER_DATA">（抖音 Web 端常见，内容为 URL-encoded JSON）
    2. <script id="__NEXT_DATA__">
    3. <meta name="description"> 兜底标题与标签
    """
    if not html:
        return {}

    # 1. RENDER_DATA (URL-encoded JSON)
    m_render = re.search(
        r'<script[^>]*id="RENDER_DATA"[^>]*>(.*?)</script>',
        html,
        re.DOTALL | re.IGNORECASE,
    )
    if m_render:
        try:
            decoded = urllib.parse.unquote(m_render.group(1).strip())
            data = json.loads(decoded)
            res = extract_from_next_data(data)
            if res:
                return res
        except Exception:
            pass

    # 2. __NEXT_DATA__
    m_next = re.search(
        r'<script[^>]*id="__NEXT_DATA__"[^>]*>(.*?)</script>',
        html,
        re.DOTALL | re.IGNORECASE,
    )
    if m_next:
        try:
            data = json.loads(m_next.group(1))
            res = extract_from_next_data(data)
            if res:
                return res
        except json.JSONDecodeError:
            pass

    # 3. <meta name="description"> 兜底（排除通用站点标语）
    m_meta = re.search(
        r'<meta[^>]*name=["\']description["\'][^>]*content=["\']([^"\']+)["\']',
        html,
        re.IGNORECASE,
    )
    if m_meta:
        desc = html_lib.unescape(m_meta.group(1)).strip()
        if desc and "记录美好生活" not in desc and len(desc) >= 6:
            out: Dict[str, Any] = {"title": desc[:80]}
            tags = re.findall(r"#([^\s#]+)", desc)
            if tags:
                out["tags"] = ",".join(dict.fromkeys(tags))
            return out

    return {}


def extract_from_page_text(text: str) -> Dict[str, Any]:
    """兜底：从页面可见文本里抠点赞数并转为整型。"""
    out: Dict[str, Any] = {}
    m = re.search(r"点赞\s*([0-9.,]+[万千wWkK亿]?)", text or "")
    if m:
        out["digg_text"] = m.group(1)
        count = parse_cn_count(m.group(1))
        if count > 0:
            out.setdefault("stats", {})["digg_count"] = count
    return out


def _parse_cookie_str(cookie_str: str) -> List[Dict[str, str]]:
    cookies: List[Dict[str, str]] = []
    for part in (cookie_str or "").split(";"):
        part = part.strip()
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k, v = k.strip(), v.strip()
        if k:
            cookies.append({"name": k, "value": v, "domain": ".douyin.com", "path": "/"})
    return cookies


def _merge_meta(base: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    if not incoming:
        return base
    merged = dict(base)
    for k in ("title", "duration_ms", "tags"):
        if incoming.get(k) and not merged.get(k):
            merged[k] = incoming[k]
    if incoming.get("stats"):
        stats = dict(merged.get("stats") or {})
        for sk, sv in incoming["stats"].items():
            if sv is not None and not stats.get(sk):
                stats[sk] = sv
        if stats:
            merged["stats"] = stats
    return merged


async def _enrich_videos_with_page_async(
    videos: List[Any],
    headless: bool = True,
    timeout_ms: int = 20000,
    max_videos: int = 5,
    cookie_str: Optional[str] = None,
) -> Tuple[List[Any], Dict[str, Any]]:
    """使用 async_playwright 在独立 ProactorEventLoop 上运行，不受 Streamlit/Tornado 全局事件循环策略影响。"""
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        return videos, {
            "ok": 0,
            "failed": [],
            "note": "未安装 playwright：请安装 playwright 后再使用页面补全。",
        }

    ok = 0
    failed: List[Dict[str, str]] = []
    stealth_path = Path("libs") / "stealth.min.js"
    env_cookie = cookie_str if cookie_str is not None else os.getenv("DY_COOKIES", "")

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=headless)
        try:
            context = await browser.new_context(
                user_agent=DEFAULT_USER_AGENT,
                viewport={"width": 1440, "height": 900},
                locale="zh-CN",
            )
            if stealth_path.is_file():
                await context.add_init_script(path=str(stealth_path))
            if env_cookie:
                parsed_cookies = _parse_cookie_str(env_cookie)
                if parsed_cookies:
                    try:
                        await context.add_cookies(parsed_cookies)
                    except Exception:
                        pass

            page = await context.new_page()
            for v in videos[: max(0, int(max_videos))]:
                url = getattr(v, "video_url", "") or ""
                vid = getattr(v, "aweme_id", "") or ""
                if not url:
                    continue
                if getattr(v, "duration_ms", 0) and getattr(v, "heat", 0):
                    continue

                captured_xhr: Dict[str, Any] = {}

                async def _handle_resp(resp):
                    try:
                        r_url = resp.url
                        if any(
                            ep in r_url
                            for ep in ("/aweme/v1/web/aweme/detail/", "/aweme/v1/web/aweme/post/", "/aweme/v1/web/general/search/")
                        ):
                            if resp.status == 200:
                                payload = await resp.json()
                                extracted = extract_from_next_data(payload)
                                if extracted:
                                    captured_xhr.update(_merge_meta(captured_xhr, extracted))
                    except Exception:
                        pass

                def _on_response(resp):
                    asyncio.ensure_future(_handle_resp(resp))

                page.on("response", _on_response)
                try:
                    await page.goto(url, timeout=timeout_ms, wait_until="commit")
                    try:
                        await page.wait_for_load_state("domcontentloaded", timeout=min(8000, timeout_ms))
                    except Exception:
                        pass
                    await page.wait_for_timeout(3000)

                    meta: Dict[str, Any] = dict(captured_xhr)
                    try:
                        meta = _merge_meta(meta, extract_from_page_html(await page.content()))
                    except Exception:
                        pass

                    try:
                        dur_s = await page.evaluate(
                            "() => { const el = document.querySelector('video');"
                            " return el && isFinite(el.duration) && el.duration > 0 ? el.duration : null; }"
                        )
                        if dur_s:
                            meta["duration_ms"] = int(round(float(dur_s) * 1000))
                    except Exception:
                        pass

                    if not (meta.get("stats") or {}).get("digg_count"):
                        try:
                            body_text = await page.inner_text("body", timeout=3000)
                            meta = _merge_meta(meta, extract_from_page_text(body_text))
                        except Exception:
                            pass

                    if meta.get("duration_ms"):
                        v.duration_ms = int(meta["duration_ms"])
                    if meta.get("title") and is_placeholder_title(getattr(v, "title", ""), vid):
                        v.title = str(meta["title"])[:80]
                    if meta.get("tags") and not getattr(v, "tags", ""):
                        v.tags = str(meta["tags"])
                    stats = meta.get("stats") or {}
                    if stats.get("digg_count") is not None and not getattr(v, "heat", 0):
                        v.heat = int(stats["digg_count"])

                    if meta:
                        ok += 1
                    else:
                        page_title = ""
                        try:
                            page_title = await page.title()
                        except Exception:
                            pass
                        reason = (
                            f"触发验证或风控页面（{page_title}）"
                            if ("验证" in page_title or "验证码" in page_title)
                            else "页面未返回可用元数据（可能需要更新本地 DY_COOKIES）"
                        )
                        failed.append({"id": vid, "reason": reason})
                except Exception as e:  # noqa: BLE001
                    failed.append({"id": vid, "reason": f"{type(e).__name__}: {e}"[:200]})
                finally:
                    try:
                        page.remove_listener("response", _on_response)
                    except Exception:
                        pass
            await context.close()
        finally:
            await browser.close()

    return videos, {
        "ok": ok,
        "failed": failed,
        "note": "优先拦截详情 XHR，其次解析 RENDER_DATA/__NEXT_DATA__/<video> 时长与可见文本；失败条目保持原值。",
    }


def enrich_videos_with_page(
    videos: List[Any],
    headless: bool = True,
    timeout_ms: int = 20000,
    max_videos: int = 5,
    cookie_str: Optional[str] = None,
) -> Tuple[List[Any], Dict[str, Any]]:
    """用 Playwright 打开视频页补全时长、热度与标题（100% 兼容 Windows + Streamlit）。"""
    holder: Dict[str, Any] = {}

    def _worker():
        loop = asyncio.ProactorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            holder["result"] = loop.run_until_complete(
                _enrich_videos_with_page_async(
                    videos,
                    headless=headless,
                    timeout_ms=timeout_ms,
                    max_videos=max_videos,
                    cookie_str=cookie_str,
                )
            )
        except Exception as exc:  # noqa: BLE001
            holder["error"] = exc
        finally:
            try:
                loop.close()
            except Exception:
                pass

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join()
    if "error" in holder:
        return videos, {
            "ok": 0,
            "failed": [{"id": "", "reason": f"Playwright 启动异常: {holder['error']}"}],
            "note": "页面补全异常，已保持原数据不变。",
        }
    return holder.get("result", (videos, {"ok": 0, "failed": [], "note": "未返回结果"}))
