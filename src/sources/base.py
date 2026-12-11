# -*- coding: utf-8 -*-
"""视频采集源抽象基类 (Sources Layer)。"""
from abc import ABC, abstractmethod
from typing import List

from src.domain.models import VideoItem


class VideoSource(ABC):
    """所有视频数据采集源（官方 CLI / 爬虫 CSV / 本地上传）的统一契约。"""

    source_name: str = "base"

    @abstractmethod
    def fetch_videos(self, **kwargs) -> List[VideoItem]:
        """拉取或加载标准化视频列表。"""
        raise NotImplementedError
