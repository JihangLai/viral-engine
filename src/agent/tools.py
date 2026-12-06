# -*- coding: utf-8 -*-
"""
抖音视频采集数据与元数据读取工具集 (LangChain ReAct Tools)

专为 `create_react_agent` 的单字符串 `Action Input` 机制优化：
- 兼容模型以纯字符串、带引号字符串、JSON 对象字符串或 `key=value` 形式传参；
- 统一衔接既有 `DouyinCrawlerSource`（本地爬虫 CSV）与 `DouyinCLISource`（官方开放 CLI）；
- 所有工具均做防御性异常捕获，返回可读的简体中文结构化 JSON 文本，避免中断 ReAct 循环。
"""
import json
import os
from typing import Any, Dict, List, Optional

from langchain_core.tools import BaseTool, Tool

from douyin_cli_client import extract_video_id
from src.domain.models import VideoItem
from src.sources.douyin_cli import DouyinCLISource
from src.sources.douyin_crawler import DouyinCrawlerSource


def _clean_raw_input(raw_input: str) -> str:
    text = (raw_input or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"', "`"):
        text = text[1:-1].strip()
    return text


def parse_react_tool_input(raw_input: str, default_key: str = "") -> Dict[str, Any]:
    """容错解析 ReAct 智能体传入的 Action Input（支持 JSON / k=v / 裸字符串）。"""
    cleaned = _clean_raw_input(raw_input)
    if not cleaned or cleaned.lower() in ("none", "null", "{}"):
        return {}

    if cleaned.startswith("{") and cleaned.endswith("}"):
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    if "=" in cleaned and "http://" not in cleaned and "https://" not in cleaned:
        pairs: Dict[str, Any] = {}
        for part in cleaned.replace("，", ",").split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                k = _clean_raw_input(k)
                v = _clean_raw_input(v)
                if k:
                    pairs[k] = v
        if pairs:
            return pairs

    if default_key:
        return {default_key: cleaned}
    return {"value": cleaned}


def _serialize_video(video: VideoItem, include_full_text: bool = False) -> Dict[str, Any]:
    text = video.high_quality_text or ""
    data: Dict[str, Any] = {
        "aweme_id": video.aweme_id,
        "title": video.title,
        "tags": video.tags,
        "heat": video.heat,
        "duration_ms": video.duration_ms,
        "duration_str": video.duration_str,
        "video_url": video.video_url,
        "source": video.source,
        "has_high_quality_text": bool(text.strip()),
    }
    if text.strip():
        data["high_quality_text"] = text if include_full_text else text[:400]
    if video.extra:
        if video.extra.get("cover_url"):
            data["cover_url"] = video.extra["cover_url"]
        if video.extra.get("create_time"):
            data["create_time"] = video.extra["create_time"]
    return data


def _to_json_str(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_douyin_tools(
    crawler_source: Optional[DouyinCrawlerSource] = None,
    cli_source: Optional[DouyinCLISource] = None,
) -> List[BaseTool]:
    """构建挂载到 ReAct 视频拆解智能体的抖音数据读取工具列表。"""
    crawler = crawler_source or DouyinCrawlerSource()
    cli = cli_source or DouyinCLISource()

    def list_douyin_csv_files(raw_input: str = "") -> str:
        """列出本地 data/douyin 目录中已爬取的抖音 CSV 文件列表（按修改时间倒序）。"""
        try:
            files = crawler.list_csv_files()
            if not files:
                return _to_json_str(
                    {
                        "ok": True,
                        "count": 0,
                        "files": [],
                        "note": "本地 data/douyin 目录下暂无爬取结果 CSV，可先运行 run_douyin_custom.py 或改用抖音开放 CLI 工具。",
                    }
                )
            rows = []
            for path in files[:20]:
                rows.append(
                    {
                        "file_name": os.path.basename(path),
                        "path": path,
                        "size_bytes": os.path.getsize(path) if os.path.isfile(path) else 0,
                    }
                )
            return _to_json_str({"ok": True, "count": len(files), "latest": files[0], "files": rows})
        except Exception as exc:  # noqa: BLE001
            return _to_json_str({"ok": False, "error": f"列出 CSV 文件失败: {exc}"})

    def load_douyin_csv_videos(raw_input: str = "") -> str:
        """从最新或指定 CSV 中读取抖音视频列表，支持按关键词过滤、热度排序和条数限制。"""
        try:
            params = parse_react_tool_input(raw_input, default_key="keyword")
            csv_path = str(params.get("csv_path") or params.get("file") or "").strip() or None
            if csv_path and not os.path.isabs(csv_path) and not os.path.isfile(csv_path):
                candidate = os.path.join(crawler.data_dir, csv_path)
                if os.path.isfile(candidate):
                    csv_path = candidate

            keyword = str(params.get("keyword") or "").strip()
            try:
                limit = max(1, min(30, int(params.get("limit", 10))))
            except (ValueError, TypeError):
                limit = 10
            sort_by_heat = str(params.get("sort_by_heat", "true")).lower() not in ("false", "0", "no")

            target_csv = csv_path or crawler.get_latest_csv()
            if not target_csv or not os.path.isfile(target_csv):
                return _to_json_str({"ok": False, "error": "未找到可用的抖音爬虫 CSV 文件。"})

            videos = crawler.fetch_videos(csv_path=target_csv)
            if keyword:
                kw_lower = keyword.lower()
                videos = [
                    v
                    for v in videos
                    if kw_lower in (v.title or "").lower()
                    or kw_lower in (v.tags or "").lower()
                    or kw_lower in (v.aweme_id or "").lower()
                ]
            if sort_by_heat:
                videos.sort(key=lambda item: item.heat, reverse=True)

            selected = [_serialize_video(v, include_full_text=False) for v in videos[:limit]]
            return _to_json_str(
                {
                    "ok": True,
                    "csv_file": target_csv,
                    "matched_count": len(videos),
                    "returned_count": len(selected),
                    "videos": selected,
                }
            )
        except Exception as exc:  # noqa: BLE001
            return _to_json_str({"ok": False, "error": f"读取 CSV 视频列表失败: {exc}"})

    def fetch_douyin_cli_videos(raw_input: str = "") -> str:
        """调用抖音官方开放 CLI 读取收藏作品(favorites)或个人发布作品(my_videos)元数据。"""
        try:
            if not cli.is_available():
                return _to_json_str(
                    {
                        "ok": False,
                        "error": "未检测到 douyin-open-cli，请确认已安装并配置环境变量，或改用 load_douyin_csv_videos 读取本地爬虫数据。",
                    }
                )
            params = parse_react_tool_input(raw_input, default_key="mode")
            mode = str(params.get("mode", "favorites") or "favorites").strip().lower()
            if mode not in ("favorites", "my_videos"):
                mode = "favorites"
            try:
                count = max(1, min(30, int(params.get("count", 10))))
            except (ValueError, TypeError):
                count = 10

            enrich_raw = params.get("enrich_text")
            enrich_text: Optional[bool] = None
            if enrich_raw is not None:
                enrich_text = str(enrich_raw).lower() in ("true", "1", "yes")

            videos, meta = cli.fetch_with_meta(mode=mode, count=count, enrich_text=enrich_text)
            return _to_json_str(
                {
                    "ok": bool(meta.get("ok", False)),
                    "mode": mode,
                    "count": len(videos),
                    "meta": meta,
                    "videos": [_serialize_video(v, include_full_text=False) for v in videos],
                }
            )
        except Exception as exc:  # noqa: BLE001
            return _to_json_str({"ok": False, "error": f"调用抖音开放 CLI 失败: {exc}"})

    def get_douyin_video_detail(raw_input: str = "") -> str:
        """根据抖音视频 ID、链接或标题关键词查询单条视频的完整元数据与可用官方文案。"""
        try:
            params = parse_react_tool_input(raw_input, default_key="query")
            query = str(
                params.get("aweme_id")
                or params.get("video_id")
                or params.get("url")
                or params.get("query")
                or params.get("value")
                or ""
            ).strip()
            if not query:
                return _to_json_str({"ok": False, "error": "请提供视频 ID、抖音链接或标题关键词。"})

            vid = extract_video_id(query)
            found: Optional[VideoItem] = None

            # 1. 优先在本地爬虫 CSV 中检索完整元数据（通常含热度、标签、时长）
            for csv_file in crawler.list_csv_files()[:10]:
                for item in crawler.fetch_videos(csv_path=csv_file):
                    if vid and item.aweme_id == vid:
                        found = item
                        break
                    if not vid and query.lower() in (item.title or "").lower():
                        found = item
                        break
                if found:
                    break

            note = ""
            # 2. 若找到且 CLI 可用，尝试补全官方高质量文本；若未找到但有合法 ID，直接经 CLI 构造
            if found is not None:
                if cli.is_available() and found.aweme_id and not found.high_quality_text.strip():
                    found, note = cli.enrich_video_text(found)
            elif vid:
                if cli.is_available():
                    found, note = cli.create_item_from_input(vid)
                else:
                    found = VideoItem(
                        aweme_id=vid,
                        title=f"抖音作品 {vid}",
                        video_url=f"https://www.douyin.com/video/{vid}",
                        source="direct_id",
                    )
                    note = "本地 CSV 未命中该作品且未检测到 douyin-open-cli，仅返回基础作品链接。"

            if found is None:
                return _to_json_str(
                    {
                        "ok": False,
                        "query": query,
                        "error": "未在本地爬虫 CSV 中匹配到该视频，也未能解析出有效抖音作品 ID。",
                    }
                )

            data_completeness = (
                "包含官方高质量视频文本与元数据"
                if found.high_quality_text.strip()
                else "仅含标题/标签/互动等元数据，无完整口播与逐帧画面，拆解时请明确标注“基于元数据推断”"
            )
            return _to_json_str(
                {
                    "ok": True,
                    "video": _serialize_video(found, include_full_text=True),
                    "data_completeness": data_completeness,
                    "note": note,
                }
            )
        except Exception as exc:  # noqa: BLE001
            return _to_json_str({"ok": False, "error": f"查询视频详情失败: {exc}"})

    return [
        Tool(
            name="list_douyin_csv_files",
            func=list_douyin_csv_files,
            description=(
                "列出本地 data/douyin 目录下已爬取的抖音 CSV 文件及最新文件路径。"
                "无需参数，传空字符串即可。"
            ),
        ),
        Tool(
            name="load_douyin_csv_videos",
            func=load_douyin_csv_videos,
            description=(
                "读取本地爬虫 CSV 中的抖音视频元数据列表（标题、标签、热度、时长、链接）。"
                "输入可为空字符串，或 JSON 参数如 {\"csv_path\": \"\", \"keyword\": \"关键词\", \"limit\": 10, \"sort_by_heat\": true}。"
            ),
        ),
        Tool(
            name="fetch_douyin_cli_videos",
            func=fetch_douyin_cli_videos,
            description=(
                "通过抖音官方开放 CLI 获取当前账号收藏作品或发布作品的元数据列表。"
                "输入可为 favorites、my_videos，或 JSON 参数如 {\"mode\": \"favorites\", \"count\": 10}。"
            ),
        ),
        Tool(
            name="get_douyin_video_detail",
            func=get_douyin_video_detail,
            description=(
                "根据抖音视频 aweme_id、抖音分享链接或标题关键词，检索单条视频的完整元数据并尝试补全官方高质量文本。"
                "输入为视频 ID、分享链接或关键词字符串。"
            ),
        ),
    ]
