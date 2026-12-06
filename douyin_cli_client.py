# -*- coding: utf-8 -*-
"""
抖音开放 CLI (douyin-open-cli) Python 封装客户端
支持：
- 查询授权状态 (auth status)
- 拉取当前账号收藏作品 (user favorites)
- 拉取当前账号发布作品 (video list)
- 提取作品官方高质量文本 (video text)
- 导出标准化 CSV，无缝对接 web_ui.py 爆款拆解管线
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


def normalize_cli_video_item(item: Any) -> Dict[str, Any]:
    """
    将 CLI 返回的单条作品对象标准化为项目统一结构，兼容多种字段命名。
    """
    if not isinstance(item, dict):
        vid = str(item)
        return {
            "aweme_id": vid,
            "title": f"作品 {vid}",
            "video_url": f"https://www.douyin.com/video/{vid}" if vid.isdigit() else "",
            "tags": "",
            "heat": 0,
            "duration": 0,
            "high_quality_text": "",
            "raw_source": "douyin-open-cli",
        }

    aweme_id = str(_pick(item, "aweme_id", "AwemeId", "item_id", "ItemId", "video_id", "VideoId", "id", "Id", default=""))
    title = str(_pick(item, "title", "Title", "desc", "Desc", "caption", "Caption", default="") or "").strip()
    if not title and aweme_id:
        title = f"作品 {aweme_id}"

    share_url = str(_pick(item, "share_url", "ShareUrl", "video_url", "VideoUrl", "url", "Url", default="") or "")
    if not share_url and aweme_id.isdigit():
        share_url = f"https://www.douyin.com/video/{aweme_id}"

    # 提取标签
    tags_list: List[str] = []
    text_extra = _pick(item, "text_extra", "TextExtra", default=[])
    if isinstance(text_extra, list):
        for ex in text_extra:
            if isinstance(ex, dict):
                tag = _pick(ex, "hashtag_name", "HashtagName", "name", "Name")
                if tag:
                    tags_list.append(str(tag))
    if not tags_list and title:
        tags_list = re.findall(r"#([^\s#]+)", title)
    tags_str = ",".join(tags_list)

    # 提取点赞/热度
    stats = _pick(item, "statistics", "Statistics", "stats", "Stats", default={}) or {}
    heat_raw = _pick(
        stats if isinstance(stats, dict) else {},
        "digg_count", "DiggCount", "like_count", "LikeCount", "play_count", "PlayCount",
        default=_pick(item, "digg_count", "DiggCount", "like_count", "LikeCount", "heat", default=0),
    )
    try:
        heat = int(heat_raw or 0)
    except (ValueError, TypeError):
        heat = 0

    # 提取时长（毫秒）
    video_obj = _pick(item, "video", "Video", default={}) or {}
    dur_raw = _pick(
        video_obj if isinstance(video_obj, dict) else {},
        "duration", "Duration",
        default=_pick(item, "duration", "Duration", default=0),
    )
    try:
        duration = int(dur_raw or 0)
    except (ValueError, TypeError):
        duration = 0

    hq_text = str(_pick(item, "high_quality_text", "HighQualityText", "text", "Text", default="") or "").strip()

    return {
        "aweme_id": aweme_id,
        "title": title,
        "video_url": share_url,
        "tags": tags_str,
        "heat": heat,
        "duration": duration,
        "high_quality_text": hq_text,
        "raw_source": "douyin-open-cli",
    }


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

    def get_favorites(self, count: int = 20, max_time: int = 0) -> Dict[str, Any]:
        """查询当前授权账号收藏的作品列表。"""
        count = max(1, min(30, int(count)))
        args = ["user", "favorites", "--count", str(count)]
        if max_time and int(max_time) > 0:
            args += ["--max-time", str(int(max_time))]

        res = self._run(args, timeout=30)
        if not res["ok"]:
            return {"ok": False, "videos": [], "has_more": False, "cursor": 0, "error_msg": res["error_msg"]}

        outer = res.get("data") or {}
        inner = outer.get("data") if isinstance(outer.get("data"), dict) else outer
        raw_items = inner.get("Items") or inner.get("items") or []
        raw_ids = inner.get("ItemIds") or inner.get("item_ids") or []

        videos = [normalize_cli_video_item(it) for it in raw_items]
        if not videos and raw_ids:
            videos = [normalize_cli_video_item(vid) for vid in raw_ids]

        return {
            "ok": True,
            "videos": videos,
            "has_more": bool(inner.get("HasMore") or inner.get("has_more")),
            "cursor": inner.get("Cursor") or inner.get("cursor") or 0,
            "filter_reason": inner.get("FilterReason") or inner.get("filter_reason") or {},
            "error_msg": "",
        }

    def get_my_videos(self, count: int = 20, max_time: int = 0) -> Dict[str, Any]:
        """查询当前授权账号自己发布的作品列表。"""
        count = max(1, min(30, int(count)))
        args = ["video", "list", "--count", str(count)]
        if max_time and int(max_time) > 0:
            args += ["--max-time", str(int(max_time))]

        res = self._run(args, timeout=30)
        if not res["ok"]:
            return {"ok": False, "videos": [], "has_more": False, "cursor": 0, "filter_reason": {}, "error_msg": res["error_msg"]}

        outer = res.get("data") or {}
        inner = outer.get("data") if isinstance(outer.get("data"), dict) else outer
        raw_items = inner.get("AwemeList") or inner.get("aweme_list") or inner.get("Items") or []
        raw_ids = inner.get("ItemIds") or inner.get("item_ids") or []

        videos = [normalize_cli_video_item(it) for it in raw_items]
        if not videos and raw_ids:
            videos = [normalize_cli_video_item(vid) for vid in raw_ids]

        return {
            "ok": True,
            "videos": videos,
            "has_more": bool(inner.get("HasMore") or inner.get("has_more")),
            "cursor": inner.get("Cursor") or inner.get("cursor") or 0,
            "filter_reason": inner.get("FilterReason") or inner.get("filter_reason") or {},
            "error_msg": "",
        }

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
        hq_text = _pick(inner, "high_quality_text", "HighQualityText", "text", "Text", default="")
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
