# -*- coding: utf-8 -*-
"""
抖音开放 CLI (douyin-open-cli) Python 封装客户端 —— 修订版 v2

针对 2026-12-06 实测问题修订：
- `video list` / `user favorites` 返回的只是视频 ID 列表（doubao 专用接口
  publish_list / collect_list 的设计就是只回 ItemIds），没有标题、时长、
  热度。旧代码只按完整 Aweme 对象解析，所以 ID 对了、其余全是默认值。
- 本版改动：
  1. 解析兼容所有已知完整元数据形态：AwemeList / Items / List、
     嵌套 aweme 对象、驼峰字段名（itemId/awemeId/diggCount…）、
     duration 的毫秒 / 秒 / 浮点秒三种写法、cover / create_time。
  2. 新增文本补全：对只有 ID 的条目逐条调 `video text` 拿
     high_quality_text，用文案首行补标题、用 #标签补 tags。
     文案接口是 CLI 里唯一能按 ID 查到更多内容的命令。
  3. 时长/热度 CLI 里根本没有接口可查 —— 不要再从 CLI 里找，
     见同目录 `douyin_page.py`（Playwright 访问视频页提取，
     可选、默认关闭），或改走本地上传（ffprobe 直接测时长）。
  4. 保留全部旧公开接口与返回值结构，只新增可选参数，
     旧调用方式不受影响。

用法：
    from douyin_cli_client import DouyinOpenCLIClient
    cli = DouyinOpenCLIClient()
    res = cli.get_my_videos(count=10, enrich_text=True)  # 文本补全，稍慢
"""
import csv
import json
import os
import re
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional


def resolve_cli_bin() -> Optional[str]:
    """按优先级自动查找 douyin-open-cli 可执行文件路径（不硬编码个人目录）。"""
    candidates = [
        os.getenv("DOUYIN_OPEN_CLI_BIN", "").strip(),
        shutil.which("douyin-open-cli") or "",
        os.path.join(os.getenv("LOCALAPPDATA", ""), "douyin-open-cli", "bin", "douyin-open-cli.exe"),
        os.path.expanduser("~/.local/bin/douyin-open-cli"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def extract_video_id(text: str) -> str:
    """从抖音视频链接或纯数字文本中提取 aweme_id / item_id。"""
    raw = (text or "").strip()
    if not raw:
        return ""
    if raw.isdigit():
        return raw
    for pattern in (
        r"/video/(\d+)",
        r"/note/(\d+)",
        r"modal_id=(\d+)",
        r"item_id=(\d+)",
        r"\b(\d{15,22})\b",
    ):
        m = re.search(pattern, raw)
        if m:
            return m.group(1)
    return ""


def _pick(d: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    """从字典按多个候选键（兼容大小写/驼峰/下划线）取值。"""
    if not isinstance(d, dict):
        return default
    for k in keys:
        if k in d and d[k] is not None and d[k] != "":
            return d[k]
    return default


def _as_int(value: Any, default: int = 0) -> int:
    try:
        if isinstance(value, bool):
            return default
        return int(value)
    except (ValueError, TypeError):
        try:
            return int(float(value))
        except (ValueError, TypeError):
            return default


def _duration_to_ms(value: Any) -> int:
    """把各种写法的时长统一成毫秒。

    抖音官方接口的 duration 是毫秒整数；但个别返回会用秒（常带小数，
    如 45.2）。规则：显式秒字段由调用方先换算；这里的通用规则是
    浮点非整数按秒算，整数按毫秒算。
    """
    if value is None or value == "":
        return 0
    try:
        f = float(value)
    except (ValueError, TypeError):
        return 0
    if f <= 0:
        return 0
    if isinstance(value, float) or ("." in str(value)):
        return int(round(f * 1000))
    return int(f)


def _unwrap_aweme(item: Dict[str, Any]) -> Dict[str, Any]:
    """解包嵌套对象：兼容 aweme/Aweme/aweme_detail 及抖音开放平台 ItemInfo.{BaseInfo,ShareInfo,VideoInfo,StatisticsInfo}。"""
    merged = dict(item)
    for key in ("aweme", "Aweme", "aweme_detail", "AwemeDetail", "ItemInfo", "item_info"):
        nested = merged.get(key)
        if isinstance(nested, dict):
            for k, v in nested.items():
                merged.setdefault(k, v)
    # 抖音开放 CLI collect_list/publish_list 的标准分组字段：BaseInfo / ShareInfo / VideoInfo / StatisticsInfo
    for sub in ("BaseInfo", "base_info", "ShareInfo", "share_info"):
        sub_dict = merged.get(sub)
        if isinstance(sub_dict, dict):
            for k, v in sub_dict.items():
                merged.setdefault(k, v)
    return merged


def _title_from_text(text: str, aweme_id: str = "") -> str:
    """文案首行当标题：取第一行非空文本，去掉开头的 #标签，截断 40 字。"""
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^(#\S+\s*)+", "", line).strip()
        line = re.sub(r"(\s+#\S+)+$", "", line).strip()
        if line:
            return line[:40]
    return f"作品 {aweme_id}" if aweme_id else ""


def _tags_from_text(text: str) -> List[str]:
    return re.findall(r"#([^\s#]+)", text or "")


def is_placeholder_title(title: str, aweme_id: str = "") -> bool:
    """判断标题是否为系统生成的占位符。"""
    t = (title or "").strip()
    if not t or t == "未命名视频":
        return True
    if aweme_id and t in (f"作品 {aweme_id}", f"抖音作品 {aweme_id}"):
        return True
    return bool(re.match(r"^(?:抖音)?作品\s+\d+$", t))


def normalize_cli_video_item(item: Any) -> Dict[str, Any]:
    """
    将 CLI 返回的单条作品对象标准化为项目统一结构，兼容多种字段命名。
    注意：publish_list / collect_list 只回 ID 时，这里只能产出 ID + 占位标题，
    完整元数据必须靠 enrich_videos()（video text）或 douyin_page.py 补。
    """
    if not isinstance(item, dict):
        vid = str(item or "").strip()
        return {
            "aweme_id": vid,
            "title": f"作品 {vid}" if vid else "",
            "video_url": f"https://www.douyin.com/video/{vid}" if vid.isdigit() else "",
            "tags": "",
            "heat": 0,
            "duration": 0,
            "high_quality_text": "",
            "cover_url": "",
            "create_time": 0,
            "raw_source": "douyin-open-cli",
        }

    item = _unwrap_aweme(item)

    aweme_id = str(_pick(item, "aweme_id", "AwemeId", "awemeId", "item_id", "ItemId",
                         "itemId", "video_id", "VideoId", "videoId", "id", "Id",
                         "ID", "item_id_str", default="") or "").strip()
    # 有的 ID 藏在 url 里
    if not aweme_id:
        aweme_id = extract_video_id(str(_pick(item, "share_url", "ShareUrl", "shareUrl",
                                             "url", "Url", default="") or ""))

    title = str(_pick(item, "title", "Title", "item_title", "ItemTitle", "itemTitle", "desc", "Desc",
                      "caption", "Caption", "caption_text", "text", "Text",
                      "share_title", "ShareTitle", default="") or "").strip()
    if not title and aweme_id:
        title = f"作品 {aweme_id}"

    share_url = str(_pick(item, "share_url", "ShareUrl", "shareUrl", "video_url", "VideoUrl",
                          "videoUrl", "url", "Url", default="") or "")
    if not share_url and aweme_id.isdigit():
        share_url = f"https://www.douyin.com/video/{aweme_id}"

    # 提取标签
    tags_list: List[str] = []
    text_extra = _pick(item, "text_extra", "TextExtra", "textExtra", default=[])
    if isinstance(text_extra, list):
        for ex in text_extra:
            if isinstance(ex, dict):
                tag = _pick(ex, "hashtag_name", "HashtagName", "hashtagName", "name", "Name")
                if tag:
                    tags_list.append(str(tag))
    if not tags_list and title:
        tags_list = _tags_from_text(title)
    tags_str = ",".join(tags_list)

    # 提取点赞/热度：优先点赞数（含开放平台 DiggCountI64），其次播放量/收藏数
    stats = _pick(item, "statistics", "Statistics", "StatisticsInfo", "statistics_info", "stats", "Stats", default={}) or {}
    if not isinstance(stats, dict):
        stats = {}
    heat_raw = _pick(
        stats,
        "digg_count", "DiggCount", "diggCount", "DiggCountI64", "digg_count_i64",
        "like_count", "LikeCount", "likeCount",
        "play_count", "PlayCount", "playCount", "PlayCountI64",
        "collect_count", "CollectCount",
        default=_pick(item, "digg_count", "DiggCount", "diggCount", "DiggCountI64", "like_count",
                      "LikeCount", "likeCount", "play_count", "PlayCount", "playCount",
                      "heat", "Heat", default=0),
    )
    heat = _as_int(heat_raw, 0)

    # 提取时长：毫秒优先；显式秒字段换算；duration 浮点按秒、整数按毫秒
    video_obj = _pick(item, "video", "Video", "VideoInfo", "video_info", default={}) or {}
    if not isinstance(video_obj, dict):
        video_obj = {}
    duration = 0
    dur_ms = _pick(item, "duration_ms", "DurationMs", "durationMs", default=None)
    if dur_ms is not None:
        duration = _as_int(dur_ms, 0)
    if not duration:
        dur_s = _pick(item, "duration_s", "duration_sec", "durationSec", "duration_seconds",
                      "length_s", default=None)
        if dur_s not in (None, ""):
            try:
                duration = _as_int(float(dur_s) * 1000, 0)
            except (ValueError, TypeError):
                duration = 0
    if not duration:
        dur_raw = _pick(video_obj, "duration", "Duration", "duration_ms", "DurationMs",
                        default=_pick(item, "duration", "Duration", "length", "Length", default=0))
        duration = _duration_to_ms(dur_raw)

    cover = ""
    cover_obj = _pick(video_obj, "cover", "Cover", "origin_cover", "OriginCover",
                      default=_pick(item, "cover", "Cover", "origin_cover", "OriginCover", default=None))
    if isinstance(cover_obj, dict):
        direct_url = _pick(cover_obj, "url", "Url", default="")
        if isinstance(direct_url, str) and direct_url.strip():
            cover = direct_url.strip()
        if not cover:
            urls = cover_obj.get("url_list") or cover_obj.get("UrlList") or []
            if isinstance(urls, list) and urls:
                cover = str(urls[0]).strip()
    elif isinstance(cover_obj, list) and cover_obj:
        cover = str(cover_obj[0]).strip()
    elif cover_obj:
        cover = str(cover_obj).strip()
    if not cover:
        cover = str(_pick(item, "cover_url", "CoverUrl", "coverUrl", "thumbnail", default="") or "").strip()

    create_time = _as_int(_pick(item, "create_time", "CreateTime", "createTime",
                                "create_time_ms", default=0), 0)

    hq_text = str(_pick(item, "high_quality_text", "HighQualityText", "highQualityText",
                        default="") or "").strip()
    # 文案里也可能带标签
    if hq_text and not tags_list:
        tags_str = ",".join(_tags_from_text(hq_text))

    return {
        "aweme_id": aweme_id,
        "title": title,
        "video_url": share_url,
        "tags": tags_str,
        "heat": heat,
        "duration": duration,
        "high_quality_text": hq_text,
        "cover_url": cover,
        "create_time": create_time,
        "raw_source": "douyin-open-cli",
    }


def _extract_items_and_ids(inner: Any) -> tuple:
    """从一层 data 里取出（条目列表，ID 列表）。兼容 AwemeList/Items/List/裸列表。"""
    if isinstance(inner, list):
        return inner, []
    if not isinstance(inner, dict):
        return [], []
    # 再解一层 data
    for _ in range(2):
        nested = inner.get("data") if isinstance(inner.get("data"), dict) else None
        if nested is None:
            break
        inner = nested
    items = None
    for key in ("AwemeList", "aweme_list", "awemeList", "Items", "items",
                "List", "list", "Videos", "videos", "data_list"):
        v = inner.get(key)
        if isinstance(v, list) and v:
            items = v
            break
    ids = None
    for key in ("ItemIds", "item_ids", "itemIds", "Ids", "ids"):
        v = inner.get(key)
        if isinstance(v, list) and v:
            ids = v
            break
    return items or [], ids or []


class DouyinOpenCLIClient:
    """封装 douyin-open-cli 子进程调用与 JSON 响应解析。"""

    def __init__(self, bin_path: Optional[str] = None, config_dir: Optional[str] = None):
        self.bin_path = bin_path or resolve_cli_bin()
        self.config_dir = config_dir or os.getenv("DOUYIN_OPEN_CLI_CONFIG_DIR") or None

    def is_available(self) -> bool:
        return bool(self.bin_path and os.path.isfile(self.bin_path))

    def _build_env(self) -> Dict[str, str]:
        env = os.environ.copy()
        if self.config_dir:
            env["DOUYIN_OPEN_CLI_CONFIG_DIR"] = self.config_dir
        return env

    def _run(self, args: List[str], timeout: int = 30) -> Dict[str, Any]:
        if not self.is_available():
            return {
                "ok": False,
                "error_msg": "未找到 douyin-open-cli 可执行文件，请先完成安装。",
                "data": None,
                "raw": None,
            }
        try:
            proc = subprocess.run(
                [self.bin_path] + args,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=self._build_env(),
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error_msg": f"CLI 请求超时（>{timeout}s）", "data": None, "raw": None}
        except Exception as e:
            return {"ok": False, "error_msg": f"执行 CLI 失败: {e}", "data": None, "raw": None}

        stdout = (proc.stdout or "").strip()
        if not stdout:
            return {
                "ok": False,
                "error_msg": f"CLI 无输出（退出码 {proc.returncode}）: {(proc.stderr or '').strip()[:200]}",
                "data": None,
                "raw": None,
            }

        # 兼容 stdout 中可能混有前缀行的情况，提取最后一个 JSON 对象
        payload = None
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError:
            for line in reversed(stdout.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        payload = json.loads(line)
                        break
                    except json.JSONDecodeError:
                        continue

        if not isinstance(payload, dict):
            return {
                "ok": False,
                "error_msg": f"无法解析 CLI 输出为 JSON: {stdout[:200]}",
                "data": None,
                "raw": stdout,
            }

        ok = bool(payload.get("ok"))
        err_obj = payload.get("error") or {}
        err_msg = ""
        if not ok:
            err_msg = err_obj.get("message") or str(err_obj) or "接口调用失败"
        return {
            "ok": ok,
            "error_msg": err_msg,
            "error": err_obj,
            "data": payload.get("data"),
            "raw": payload,
        }

    def get_version(self) -> str:
        if not self.is_available():
            return "未安装"
        try:
            proc = subprocess.run(
                [self.bin_path, "--version"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                env=self._build_env(),
            )
            return (proc.stdout or "").strip() or "未知版本"
        except Exception as e:
            return f"获取失败: {e}"

    def auth_status(self) -> Dict[str, Any]:
        """查询当前授权状态。"""
        res = self._run(["auth", "status"], timeout=15)
        data = res.get("data") or {}
        return {
            "ok": res["ok"],
            "logged_in": bool(data.get("logged_in")),
            "credential_status": data.get("credential_status", "unknown"),
            "expires_at": data.get("expires_at", ""),
            "reauthorization_required": bool(data.get("reauthorization_required")),
            "missing_scopes": data.get("missing_scopes") or [],
            "error_msg": res.get("error_msg", ""),
        }

    def _list_videos(self, args: List[str], timeout: int = 30) -> Dict[str, Any]:
        """video list / user favorites 的通用解析：先取完整条目，没有就退回 ID 列表。"""
        res = self._run(args, timeout=timeout)
        if not res["ok"]:
            return {"ok": False, "videos": [], "has_more": False, "cursor": 0,
                    "error_msg": res["error_msg"]}

        outer = res.get("data") or {}
        inner = outer.get("data") if isinstance(outer.get("data"), dict) else outer
        raw_items, raw_ids = _extract_items_and_ids(inner)

        videos = [normalize_cli_video_item(it) for it in raw_items]
        if not videos and raw_ids:
            videos = [normalize_cli_video_item(vid) for vid in raw_ids]

        has_more = bool(_pick(inner if isinstance(inner, dict) else {}, "HasMore", "has_more",
                              "hasMore", default=False))
        cursor = _pick(inner if isinstance(inner, dict) else {}, "Cursor", "cursor", default=0)
        filter_reason = _pick(inner if isinstance(inner, dict) else {}, "FilterReason",
                              "filter_reason", default={}) or {}
        return {
            "ok": True,
            "videos": videos,
            "has_more": has_more,
            "cursor": cursor,
            "filter_reason": filter_reason,
            "error_msg": "",
            "id_only": bool(raw_ids and not raw_items),
        }

    def get_favorites(self, count: int = 20, max_time: int = 0,
                      enrich_text: bool = False) -> Dict[str, Any]:
        """查询当前授权账号收藏的作品列表。

        enrich_text=True 时，对只有 ID 的条目逐条调 video text 补文案/标题/标签。
        注意：收藏接口本身不回时长/热度，补完后这两项仍可能未知（见 README）。
        """
        count = max(1, min(30, int(count)))
        args = ["user", "favorites", "--count", str(count)]
        if max_time and int(max_time) > 0:
            args += ["--max-time", str(int(max_time))]
        res = self._list_videos(args, timeout=30)
        if res["ok"] and enrich_text:
            res["videos"], res["enriched"] = self.enrich_videos(res["videos"])
        return res

    def get_my_videos(self, count: int = 20, max_time: int = 0,
                      enrich_text: bool = False) -> Dict[str, Any]:
        """查询当前授权账号自己发布的作品列表。参数同 get_favorites。"""
        count = max(1, min(30, int(count)))
        args = ["video", "list", "--count", str(count)]
        if max_time and int(max_time) > 0:
            args += ["--max-time", str(int(max_time))]
        res = self._list_videos(args, timeout=30)
        if res["ok"] and enrich_text:
            res["videos"], res["enriched"] = self.enrich_videos(res["videos"])
        return res

    def enrich_videos(self, videos: List[Dict[str, Any]], limit: int = 10,
                      delay: float = 0.2) -> tuple:
        """对一批已标准化视频做 video text 补全（最佳努力：单条失败不影响其余）。

        返回 (videos, enriched_count)。补上的内容：
        - high_quality_text（本账号作品才有，别人的会返回受限）
        - 标题：原标题是“作品 <id>”占位时，用文案首行替换
        - tags：从文案 #标签 提取
        """
        enriched = 0
        for v in videos[:max(0, int(limit))]:
            vid = (v.get("aweme_id") or "").strip()
            if not vid or not vid.isdigit():
                continue
            if v.get("high_quality_text"):
                continue
            res = self.get_video_text(vid)
            if res.get("available") and res.get("text"):
                v["high_quality_text"] = res["text"]
                if not v.get("tags"):
                    v["tags"] = ",".join(_tags_from_text(res["text"]))
                if is_placeholder_title(v.get("title") or "", vid):
                    v["title"] = _title_from_text(res["text"], vid)
                enriched += 1
            if delay:
                time.sleep(delay)
        return videos, enriched

    def get_video_text(self, video_id: str) -> Dict[str, Any]:
        """
        调用 video text 提取作品官方高质量文本 (high_quality_text)。
        注意：抖音开放平台服务端当前限制该接口仅支持查询当前授权账号自己的作品。
        """
        vid = extract_video_id(str(video_id))
        if not vid or not vid.isdigit():
            return {"ok": False, "available": False, "text": "", "reason": "无效的视频 ID"}

        res = self._run(["video", "text", "--video-id", vid], timeout=30)
        outer = res.get("data") if isinstance(res.get("data"), dict) else {}

        if not res["ok"]:
            err_msg = outer.get("err_msg") or res.get("error_msg") or "作品文本不可用"
            err_no = outer.get("err_no")
            if err_no == 28001007 or "只能查自己的视频" in str(err_msg):
                reason = "官方接口限制：当前仅支持提取本账号自己发布视频的文本（非本人作品自动降级为元数据拆解）"
            elif "item_id not available" in str(err_msg):
                reason = "当前作品文本暂不可用"
            else:
                reason = str(err_msg)
            return {"ok": False, "available": False, "text": "", "reason": reason, "log_id": outer.get("log_id", "")}

        inner = outer.get("data") if isinstance(outer.get("data"), dict) else outer
        hq_text = _pick(inner, "high_quality_text", "HighQualityText", "highQualityText",
                        "text", "Text", default="")
        if not hq_text and isinstance(outer, dict):
            hq_text = _pick(outer, "high_quality_text", "HighQualityText", default="")

        hq_text = str(hq_text or "").strip()
        return {
            "ok": True,
            "available": bool(hq_text),
            "text": hq_text,
            "reason": "" if hq_text else "接口返回成功，但该视频暂无可用高质量文本",
            "log_id": outer.get("log_id", ""),
        }


def save_videos_to_csv(videos: List[Dict[str, Any]], prefix: str = "cli") -> str:
    """将标准化视频列表保存为 data/douyin 下的 CSV 文件，兼容现有历史文件视图。"""
    data_dir = os.path.join("data", "douyin")
    os.makedirs(data_dir, exist_ok=True)
    date_str = time.strftime("%Y-%m-%d")
    ts = int(time.time())
    filename = f"{prefix}_{ts}_search_contents_{date_str}.csv"
    filepath = os.path.join(data_dir, filename)

    fieldnames = ["aweme_id", "title", "video_url", "tags", "heat", "duration", "high_quality_text"]
    with open(filepath, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for v in videos:
            writer.writerow({k: v.get(k, "") for k in fieldnames})
    return filepath
