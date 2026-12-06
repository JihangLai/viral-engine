# -*- coding: utf-8 -*-
"""
抖音 Playwright 爬虫与本地 CSV 数据源 (DouyinCrawlerSource)
负责读取历史爬取 CSV 转换为标准 VideoItem 列表，以及按需启动爬虫子进程。
"""
import glob
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

from src.domain.models import VideoItem
from src.sources.base import VideoSource

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOUYIN_DATA_DIR = str(PROJECT_ROOT / "data" / "douyin")


class DouyinCrawlerSource(VideoSource):
    """兼容既有 data/douyin CSV 文件与 run_douyin_custom.py 爬虫的数据源。"""

    source_name = "douyin_crawler"

    def __init__(self, data_dir: str = DEFAULT_DOUYIN_DATA_DIR):
        self.data_dir = data_dir

    def list_csv_files(self) -> List[str]:
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir, exist_ok=True)
            return []
        files = glob.glob(os.path.join(self.data_dir, "*_search_contents_*.csv"))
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
                dur_ms = int(float(dur_val)) if pd.notnull(dur_val) else 0
            except (ValueError, TypeError):
                dur_ms = 0
            heat_val = row.get("heat", 0)
            try:
                heat = int(float(heat_val)) if pd.notnull(heat_val) else 0
            except (ValueError, TypeError):
                heat = 0
            items.append(
                VideoItem(
                    aweme_id=str(row.get("aweme_id", "") or "").replace(".0", ""),
                    title=str(row.get("title", "无标题") or "无标题"),
                    video_url=str(row.get("video_url", "") or ""),
                    tags="" if pd.isna(row.get("tags")) else str(row.get("tags", "")),
                    heat=heat,
                    duration_ms=dur_ms,
                    high_quality_text=""
                    if pd.isna(row.get("high_quality_text"))
                    else str(row.get("high_quality_text", "")),
                    source="csv",
                )
            )
        return items

    @staticmethod
    def start_crawler_process(keyword: str, is_manual: bool = False) -> subprocess.Popen:
        """启动独立的 run_douyin_custom.py 子进程，优先使用项目专属 .venv_312。"""
        python_exe = os.path.join(".venv_312", "Scripts", "python.exe")
        if not os.path.exists(python_exe):
            python_exe = sys.executable

        cmd = [python_exe, "run_douyin_custom.py"]
        if is_manual:
            cmd.append("--manual")
        elif keyword:
            cmd.append(keyword)

        return subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
