# -*- coding: utf-8 -*-
from .base import VideoSource
from .douyin_cli import DouyinCLISource
from .douyin_crawler import DouyinCrawlerSource
from .local_video import LocalVideoSource

__all__ = [
    "VideoSource",
    "DouyinCLISource",
    "DouyinCrawlerSource",
    "LocalVideoSource",
]
