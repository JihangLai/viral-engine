# -*- coding: utf-8 -*-
"""
抖音扫码登录爬虫与本地 CSV 数据源 (DouyinCrawlerSource)
负责读取爬虫落盘的 CSV 转换为标准 VideoItem 列表，以及按需拉起扫码登录爬虫进程。
"""
import glob
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.domain.models import VideoItem
from src.sources.base import VideoSource

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOUYIN_DATA_DIR = str(PROJECT_ROOT / "data" / "douyin")


class DouyinCrawlerSource(VideoSource):
    """基于扫码登录抖音爬虫（run_douyin_custom.py）与本地 data/douyin CSV 的统一数据源。"""

    source_name = "douyin_crawler"

    def __init__(self, data_dir: str = DEFAULT_DOUYIN_DATA_DIR):
        self.data_dir = data_dir

    def list_csv_files(self) -> List[str]:
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir, exist_ok=True)
            return []
        patterns = ("*_search_contents_*.csv", "*_detail_contents_*.csv")
        files: List[str] = []
        for pattern in patterns:
            files.extend(glob.glob(os.path.join(self.data_dir, pattern)))
        files = list(dict.fromkeys(files))
        files.sort(key=os.path.getmtime, reverse=True)
        return files

    def get_latest_csv(self) -> Optional[str]:
        files = self.list_csv_files()
        return files[0] if files else None

    def fetch_videos(self, csv_path: Optional[str] = None) -> List[VideoItem]:
        target = csv_path or self.get_latest_csv()
        if not target or not os.path.isfile(target):
            return []
        df = pd.read_csv(target)
        items: List[VideoItem] = []
        for row in df.to_dict("records"):
            dur_val = row.get("duration", 0)
            try:
                dur_num = float(dur_val) if pd.notnull(dur_val) else 0.0
                dur_ms = int(round(dur_num * 1000)) if (0 < dur_num < 600) else max(0, int(round(dur_num)))
            except (ValueError, TypeError):
                dur_ms = 0
            heat_val = row.get("heat", 0)
            try:
                heat = int(float(heat_val)) if pd.notnull(heat_val) else 0
            except (ValueError, TypeError):
                heat = 0
            aweme_id = str(row.get("aweme_id", "") or "").replace(".0", "").strip()
            raw_video_url = "" if pd.isna(row.get("video_url")) else str(row.get("video_url", "") or "").strip()
            video_url = raw_video_url or (f"https://www.douyin.com/video/{aweme_id}" if aweme_id else "")
            play_url = "" if pd.isna(row.get("play_url")) else str(row.get("play_url", ""))
            low_play = play_url.lower()
            is_image_note = bool(
                dur_ms <= 0
                and any(
                    tok in low_play
                    for tok in (
                        ".mp3",
                        ".m4a",
                        "/ies-music",
                        "music-east",
                        "douyinstatic.com/obj/tos-cn-ve-",
                        "douyinstatic.com/tos-cn-v-",
                        "douyinstatic.com/tos-cn-ve-",
                    )
                )
            )
            items.append(
                VideoItem(
                    aweme_id=aweme_id,
                    title=str(row.get("title", "无标题") or "无标题"),
                    video_url=video_url,
                    tags="" if pd.isna(row.get("tags")) else str(row.get("tags", "")),
                    heat=heat,
                    duration_ms=dur_ms,
                    high_quality_text=""
                    if pd.isna(row.get("high_quality_text"))
                    else str(row.get("high_quality_text", "")),
                    play_url=play_url,
                    source="douyin_crawler",
                    extra={"is_image_note": is_image_note},
                )
            )
        return items

    @staticmethod
    def _resolve_python_exe() -> str:
        venv_py = PROJECT_ROOT / ".venv_312" / "Scripts" / "python.exe"
        return str(venv_py) if venv_py.is_file() else sys.executable

    @classmethod
    def build_crawler_command(
        cls,
        keyword: str = "",
        video_id: str = "",
        is_manual: bool = False,
        max_count: int = 20,
        sort: str = "most_like",
        with_comments: bool = False,
    ) -> List[str]:
        """构造 run_douyin_custom.py 扫码爬虫启动命令。"""
        cmd = [cls._resolve_python_exe(), "-u", str(PROJECT_ROOT / "run_douyin_custom.py")]
        if video_id.strip():
            cmd.extend(["--video-id", video_id.strip()])
        elif is_manual:
            cmd.append("--manual")
        elif keyword.strip():
            cmd.extend([keyword.strip(), "--sort", sort, "--max-count", str(max(1, min(100, int(max_count))))])
        if with_comments:
            cmd.append("--with-comments")
        return cmd

    @classmethod
    def start_crawler_process(
        cls,
        keyword: str = "",
        video_id: str = "",
        is_manual: bool = False,
        max_count: int = 20,
        sort: str = "most_like",
        with_comments: bool = False,
    ) -> subprocess.Popen:
        """异步启动扫码登录抖音爬虫子进程。"""
        cmd = cls.build_crawler_command(
            keyword=keyword,
            video_id=video_id,
            is_manual=is_manual,
            max_count=max_count,
            sort=sort,
            with_comments=with_comments,
        )
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        return subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

    def run_qrcode_crawler(
        self,
        keyword: str = "",
        video_id: str = "",
        max_count: int = 20,
        sort: str = "most_like",
        timeout_sec: int = 300,
    ) -> Tuple[bool, List[VideoItem], Dict[str, str]]:
        """同步拉起扫码登录抖音爬虫（弹出浏览器供用户扫码）并加载采集落盘的视频列表。"""
        if not keyword.strip() and not video_id.strip():
            return False, [], {"error": "请提供搜索关键词（keyword）或作品 ID/链接（video_id）。"}

        before_files = set(self.list_csv_files())
        cmd = self.build_crawler_command(
            keyword=keyword,
            video_id=video_id,
            max_count=max_count,
            sort=sort,
        )
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=max(60, int(timeout_sec)),
            )
        except subprocess.TimeoutExpired:
            return False, [], {"error": f"扫码爬虫执行超时（超过 {timeout_sec} 秒），请确认已完成浏览器扫码。"}
        except Exception as exc:  # noqa: BLE001
            return False, [], {"error": f"启动扫码爬虫失败: {exc}"}

        after_files = self.list_csv_files()
        new_files = [f for f in after_files if f not in before_files]
        target_csv = new_files[0] if new_files else (after_files[0] if after_files else "")
        videos = self.fetch_videos(csv_path=target_csv) if target_csv else []
        ok = proc.returncode == 0 and bool(videos)
        meta: Dict[str, str] = {
            "csv_file": target_csv,
            "returncode": str(proc.returncode),
            "log_tail": (proc.stdout or proc.stderr or "")[-600:],
        }
        if not ok and proc.returncode != 0:
            meta["error"] = f"扫码爬虫退出码异常 ({proc.returncode})，请检查浏览器扫码状态与网络。"
        return ok, videos, meta
