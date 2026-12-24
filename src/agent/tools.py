# -*- coding: utf-8 -*-
"""
抖音扫码爬虫数据读取与采集工具集 (LangChain ReAct Tools)

专为 `create_react_agent` 的单字符串 `Action Input` 机制优化：
- 兼容模型以纯字符串、带引号字符串、JSON 对象字符串或 `key=value` 形式传参；
- 全部视频获取统一走扫码登录抖音爬虫（run_douyin_custom.py）与本地 data/douyin CSV；
- 所有工具均做防御性异常捕获，返回可读的简体中文结构化 JSON 文本，避免中断 ReAct 循环。
"""
import base64
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool, Tool

from src.domain.models import VideoItem
from src.sources.douyin_crawler import DouyinCrawlerSource
from src.sources.utils import extract_video_id
from src.sources.video_frames import extract_douyin_stream_shots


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
        "play_url": video.play_url,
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
    vision_llm: Optional[BaseChatModel] = None,
) -> List[BaseTool]:
    """构建挂载到 ReAct 视频拆解智能体的抖音爬虫与本地视频逐帧视觉工具列表。"""
    crawler = crawler_source or DouyinCrawlerSource()

    def list_douyin_csv_files(raw_input: str = "") -> str:
        """列出本地 data/douyin 目录中扫码爬虫已采集的抖音 CSV 文件列表（按修改时间倒序）。"""
        try:
            files = crawler.list_csv_files()
            if not files:
                return _to_json_str(
                    {
                        "ok": True,
                        "count": 0,
                        "files": [],
                        "note": "本地 data/douyin 目录下暂无爬虫 CSV，可调用 crawl_douyin_by_qrcode 扫码登录抖音采集，或先运行 run_douyin_custom.py。",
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
        """从最新或指定扫码爬虫 CSV 中读取抖音视频列表，支持按关键词过滤、热度排序和条数限制。"""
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
                return _to_json_str(
                    {
                        "ok": False,
                        "error": "未找到可用的抖音爬虫 CSV 文件，可先调用 crawl_douyin_by_qrcode 扫码登录采集。",
                    }
                )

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

    def get_douyin_video_detail(raw_input: str = "") -> str:
        """根据抖音视频 ID、分享链接或标题关键词，在本地扫码爬虫 CSV 中检索单条视频的完整元数据。"""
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

            for csv_file in crawler.list_csv_files()[:15]:
                for item in crawler.fetch_videos(csv_path=csv_file):
                    if vid and item.aweme_id == vid:
                        found = item
                        break
                    if not vid and query.lower() in (item.title or "").lower():
                        found = item
                        break
                if found:
                    break

            if found is None:
                return _to_json_str(
                    {
                        "ok": False,
                        "query": query,
                        "aweme_id": vid,
                        "error": (
                            "本地扫码爬虫 CSV 中暂未收录该视频。"
                            + (
                                f"可调用 crawl_douyin_by_qrcode 并传入 {{\"video_id\": \"{vid}\"}} 扫码登录后实时爬取该视频详情。"
                                if vid
                                else "可先调用 crawl_douyin_by_qrcode 按关键词扫码采集。"
                            )
                        ),
                    }
                )

            data_completeness = (
                "包含爬虫采集文本与元数据"
                if found.high_quality_text.strip()
                else "仅含爬虫采集的标题/标签/热度/时长等元数据，无逐帧画面，拉片时须对不可见画面标注 [画面不可见/模糊]"
            )
            return _to_json_str(
                {
                    "ok": True,
                    "video": _serialize_video(found, include_full_text=True),
                    "data_completeness": data_completeness,
                }
            )
        except Exception as exc:  # noqa: BLE001
            return _to_json_str({"ok": False, "error": f"查询视频详情失败: {exc}"})

    def crawl_douyin_by_qrcode(raw_input: str = "") -> str:
        """启动扫码登录抖音爬虫（弹出浏览器供用户抖音 App 扫码登录）按关键词或指定作品 ID 实时采集数据并落盘 CSV。"""
        try:
            params = parse_react_tool_input(raw_input, default_key="keyword")
            video_id = str(params.get("video_id") or params.get("aweme_id") or params.get("url") or "").strip()
            keyword = str(params.get("keyword") or "").strip()
            # 如果用户直接把抖音链接或纯数字 ID 当成单参数传入，自动识别为 video_id
            if not video_id and keyword and extract_video_id(keyword):
                video_id = extract_video_id(keyword)
                keyword = ""

            if not keyword and not video_id:
                return _to_json_str(
                    {
                        "ok": False,
                        "error": "请提供搜索关键词（keyword）或作品 ID/链接（video_id），例如 {\"keyword\": \"防脱洗发水\", \"max_count\": 20}。",
                    }
                )

            try:
                max_count = max(10, min(50, int(params.get("max_count", 20))))
            except (ValueError, TypeError):
                max_count = 20
            sort = str(params.get("sort", "most_like") or "most_like").strip().lower()
            if sort not in ("most_like", "general", "latest"):
                sort = "most_like"

            ok, videos, meta = crawler.run_qrcode_crawler(
                keyword=keyword,
                video_id=video_id,
                max_count=max_count,
                sort=sort,
            )
            videos_sorted = sorted(videos, key=lambda item: item.heat, reverse=True)
            return _to_json_str(
                {
                    "ok": ok,
                    "mode": "detail" if video_id else "search",
                    "keyword": keyword,
                    "video_id": video_id,
                    "csv_file": meta.get("csv_file", ""),
                    "count": len(videos_sorted),
                    "videos": [_serialize_video(v, include_full_text=False) for v in videos_sorted[:10]],
                    "error": meta.get("error", ""),
                }
            )
        except Exception as exc:  # noqa: BLE001
            return _to_json_str({"ok": False, "error": f"执行扫码登录抖音爬虫失败: {exc}"})

    def extract_video_shots(raw_input: str = "") -> str:
        """一步完成抖音视频流镜头切换检测与起/承/落抽帧（ffmpeg 带请求头直连拉流，零 MP4 落盘）。"""
        try:
            params = parse_react_tool_input(raw_input, default_key="target")
            aweme_id = str(params.get("aweme_id") or params.get("video_id") or "").strip()
            video_url = str(params.get("video_url") or params.get("url") or "").strip()
            play_url = str(params.get("play_url") or "").strip()
            target = str(params.get("target") or params.get("value") or "").strip()

            try:
                max_shots = max(1, min(20, int(params.get("max_shots", 12))))
            except (ValueError, TypeError):
                max_shots = 12

            if not any([aweme_id, video_url, play_url]) and target:
                if target.startswith("http") and ("douyinvod" in target or "zjcdn" in target or "mime_type=video" in target):
                    play_url = target
                elif extract_video_id(target):
                    aweme_id = extract_video_id(target)
                    if target.startswith("http"):
                        video_url = target

            if aweme_id or video_url or play_url:
                result = extract_douyin_stream_shots(
                    aweme_id=aweme_id,
                    video_url=video_url,
                    play_url=play_url,
                    max_shots=max_shots,
                )
                return _to_json_str(result)

            return _to_json_str({"ok": False, "error": "请提供抖音 aweme_id、video_url 或 play_url。"})
        except Exception as exc:  # noqa: BLE001
            return _to_json_str({"ok": False, "error": f"抖音视频流切分与抽帧失败: {exc}"})

    def inspect_shot_frames(raw_input: str = "") -> str:
        """调用多模态视觉模型真实查看某镜头抽取的逐秒关键帧（长镜头自动分批），输出精确到每秒的视觉与动态观察记录。"""
        try:
            if vision_llm is None:
                return _to_json_str({"ok": False, "error": "当前未配置多模态视觉模型，无法看图分析。"})
            params = parse_react_tool_input(raw_input, default_key="frame_paths")
            shot_id = params.get("shot_id", "")
            time_range = str(params.get("time_range", "") or "")
            raw_paths = params.get("frame_paths") or params.get("image_paths") or params.get("frames") or params.get("value")

            # 保留每帧的路径与可选时间戳标签
            frame_items: List[Dict[str, str]] = []
            if isinstance(raw_paths, list):
                for item in raw_paths:
                    if isinstance(item, dict) and item.get("image_path"):
                        p = str(item["image_path"]).strip()
                        ts = item.get("timestamp_sec")
                        stage = str(item.get("stage") or "").strip()
                        label = f"{stage} ({ts}s)" if ts is not None and stage else (f"{ts}s" if ts is not None else os.path.basename(p))
                        frame_items.append({"path": p, "label": label})
                    elif isinstance(item, str) and item.strip():
                        p = item.strip()
                        frame_items.append({"path": p, "label": os.path.basename(p)})
            elif isinstance(raw_paths, str) and raw_paths.strip():
                for part in raw_paths.replace("；", ";").split(";"):
                    p = part.strip().strip('"').strip("'")
                    if p:
                        frame_items.append({"path": p, "label": os.path.basename(p)})

            valid_items = [it for it in frame_items if os.path.isfile(it["path"])][:60]
            if not valid_items:
                return _to_json_str({"ok": False, "error": f"未找到有效的本地帧图片路径: {raw_paths}"})

            # 每批最多送入 6 张图片；跨批次时携带上一批最后 1 张作为动作衔接参考，保证长镜头逐秒连贯无遗漏
            batch_size = 6
            batches: List[Tuple[List[Dict[str, str]], bool]] = []
            idx = 0
            while idx < len(valid_items):
                if idx == 0:
                    batches.append((valid_items[idx : idx + batch_size], False))
                    idx += batch_size
                else:
                    step = batch_size - 1
                    chunk = [valid_items[idx - 1]] + valid_items[idx : idx + step]
                    batches.append((chunk, True))
                    idx += step

            batch_observations: List[str] = []
            for b_idx, (chunk, has_overlap) in enumerate(batches, start=1):
                frame_legend = " | ".join(
                    f"图{i + 1}: {it['label']}" + ("（上一批衔接参考帧）" if has_overlap and i == 0 else "")
                    for i, it in enumerate(chunk)
                )
                batch_hint = (
                    f"（本镜头共分 {len(batches)} 批看帧，当前第 {b_idx}/{len(batches)} 批）"
                    if len(batches) > 1
                    else ""
                )
                overlap_note = (
                    "注意：图1为上一批次末帧衔接参考，仅用于对比第1帧到图2之间的位移变化，逐秒记录请从图2对应的秒数开始写起。\n"
                    if has_overlap
                    else ""
                )
                content_blocks: List[Dict[str, Any]] = [
                    {
                        "type": "text",
                        "text": (
                            f"请以资深电影摄影指导（DP）兼短视频拉片编导身份，严格遵守“所见即所得、严禁脑补、物理一致”原则，"
                            f"按时间顺序审看（镜头 {shot_id} | 时间段 {time_range}）的 {len(chunk)} 张连续关键帧{batch_hint}。\n"
                            f"图片时间索引：{frame_legend}\n"
                            f"{overlap_note}"
                            "请用简体中文精确输出两部分视觉取证记录：\n"
                            "【一、摄影载体与空间构图骨架】（仅首批详述，后续批次仅记录发生显著变化的项）\n"
                            "- 真实拍摄载体与镜头感：客观判断是手机手持实拍 / 稳定器微单 / 航拍无人机 / 电影机浅景深；说明等效焦段感（广角/标准/长焦）与景深（全景深清晰 vs 浅景深虚化），严禁把手机实拍硬说成 35mm 电影胶片。\n"
                            "- 画面几何坐标与主体占比：标明地平线/水天线位置（上/中/下三分线）、核心视觉主体在九宫格中的方位与占画幅宽度百分比（如约占 20%）、前/中/远三层空间关系。\n"
                            "- 主次分级（防杂物抢镜）：明确指出真正吸引观众的核心主体，以及仅作边缘陪衬的次要杂物（如起幅角落的路灯杆、配电箱、擦肩路人），注明若第 0 秒起幅有杂物遮挡或明显偏离主体，应取哪一秒作为最清晰代表性首帧。\n"
                            "- 真实光色定标：主光源方向（正面/侧逆/顶光/阴天漫射）、阴影软硬与反差、画面主导的 2~3 种真实色系及空气透视（薄雾/水汽/自然日光）。\n"
                            "【二、逐帧位移与运镜物理校验】（按每张图对应时间戳记录真实视觉变化）\n"
                            "- 严格遵守摄影物理方向铁律：静止景物在画面中向右移 = 相机向左横摇（Pan Left）；静止景物向左移 = 相机向右横摇（Pan Right）；景物向下退 = 相机上仰（Tilt Up）；景物向上升 = 相机下摇（Tilt Down）；主体占比变大 = 前推/拉近；主体占比变小且视野变宽 = 后拉/拉远。严禁把相机方向与景物位移方向写反！\n"
                            "- 若某两帧之间发生明显的景别突变或机位切换（如近景直接切全景），必须明确标注 `[镜头硬切点]`。\n"
                            "- 格式：`第XXs（精确时间戳）`：仅描述本帧的核心画面构图变化、相对前一帧的真实动作/景物位移方向与幅度、经物理校验后的相机运镜及速度感（静止/极缓/匀速/加快）；不要重复抄写“光线无变化、无字幕、无新增元素”等无效废话。\n"
                            "若某关键细节确实模糊不可辨认，写 [画面不可见/模糊]。"
                        ),
                    }
                ]
                for it in chunk:
                    b64 = base64.b64encode(Path(it["path"]).read_bytes()).decode("ascii")
                    content_blocks.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

                resp = vision_llm.invoke([HumanMessage(content=content_blocks)])
                obs_part = str(getattr(resp, "content", "") or "").strip()
                if len(batches) > 1:
                    batch_observations.append(f"=== 第 {b_idx}/{len(batches)} 批逐秒观察（{frame_legend}） ===\n{obs_part}")
                else:
                    batch_observations.append(obs_part)

            obs_text = "\n\n".join(batch_observations)
            return _to_json_str(
                {
                    "ok": True,
                    "shot_id": shot_id,
                    "time_range": time_range,
                    "frame_count": len(valid_items),
                    "batch_count": len(batches),
                    "inspected_frames": [os.path.basename(it["path"]) for it in valid_items],
                    "visual_observation": obs_text,
                }
            )
        except Exception as exc:  # noqa: BLE001
            return _to_json_str({"ok": False, "error": f"多模态看帧分析失败: {exc}"})

    return [
        Tool(
            name="list_douyin_csv_files",
            func=list_douyin_csv_files,
            description=(
                "列出本地 data/douyin 目录下扫码爬虫已采集的抖音 CSV 文件及最新文件路径。"
                "无需参数，传空字符串即可。"
            ),
        ),
        Tool(
            name="load_douyin_csv_videos",
            func=load_douyin_csv_videos,
            description=(
                "读取本地扫码爬虫 CSV 中的抖音视频元数据列表（标题、标签、热度、时长、链接）。"
                "输入可为空字符串，或 JSON 参数如 {\"csv_path\": \"\", \"keyword\": \"关键词\", \"limit\": 10, \"sort_by_heat\": true}。"
            ),
        ),
        Tool(
            name="get_douyin_video_detail",
            func=get_douyin_video_detail,
            description=(
                "根据抖音视频 aweme_id、抖音分享链接或标题关键词，在本地扫码爬虫 CSV 中检索单条视频的完整元数据。"
                "输入为视频 ID、分享链接或关键词字符串。"
            ),
        ),
        Tool(
            name="crawl_douyin_by_qrcode",
            func=crawl_douyin_by_qrcode,
            description=(
                "启动扫码登录抖音爬虫（自动打开浏览器等待用户抖音 App 扫码并持久化登录态），实时爬取新视频并落盘 CSV。"
                "输入为关键词字符串，或 JSON 参数如 {\"keyword\": \"防脱洗发水\", \"max_count\": 20, \"sort\": \"most_like\"} 或 {\"video_id\": \"7638522063426276642\"}。"
            ),
        ),
        Tool(
            name="extract_video_shots",
            func=extract_video_shots,
            description=(
                "一步完成抖音视频流镜头切换检测与逐秒（1fps）关键帧抽取：直接传抖音作品 ID/链接/play_url，"
                "由 ffmpeg 带请求头直连拉流并在内存抽帧（零 MP4 落盘）。"
                "输入如作品 ID、链接，或 JSON 参数 {\"aweme_id\": \"7683420190234875761\", \"max_shots\": 12}。"
            ),
        ),
        Tool(
            name="inspect_shot_frames",
            func=inspect_shot_frames,
            description=(
                "使用多模态视觉模型真实查看单个镜头的全部逐秒关键帧图片（自动分批），返回精确到每秒的画面、配色、构图、帧间动态与运镜观察结果。"
                "输入为 JSON 参数如 {\"shot_id\": 1, \"time_range\": \"00:00.0 - 00:05.0\", \"frame_paths\": [\"路径1.jpg\", \"路径2.jpg\", ...]}。"
            ),
        ),
    ]
