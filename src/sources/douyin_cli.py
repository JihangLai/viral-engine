# -*- coding: utf-8 -*-
"""
抖音开放 CLI 数据源 (DouyinCLISource)
基于已封装的 douyin_cli_client.py，输出强类型 VideoItem 契约。
"""
from typing import Any, Dict, List, Optional, Tuple

from douyin_cli_client import DouyinOpenCLIClient, extract_video_id, save_videos_to_csv
from src.domain.models import VideoItem
from src.sources.base import VideoSource


def _dict_to_video_item(d: Dict[str, Any], source: str = "douyin_cli") -> VideoItem:
    return VideoItem(
        aweme_id=str(d.get("aweme_id", "") or ""),
        title=str(d.get("title", "未命名视频") or "未命名视频"),
        video_url=str(d.get("video_url", "") or ""),
        tags=str(d.get("tags", "") or ""),
        heat=int(d.get("heat", 0) or 0),
        duration_ms=int(d.get("duration", 0) or 0),
        high_quality_text=str(d.get("high_quality_text", "") or ""),
        source=source,
    )


class DouyinCLISource(VideoSource):
    """通过抖音官方开放 CLI 获取收藏作品、个人作品与高质量文本。"""

    source_name = "douyin_cli"

    def __init__(self, client: Optional[DouyinOpenCLIClient] = None):
        self.client = client or DouyinOpenCLIClient()

    def is_available(self) -> bool:
        return self.client.is_available()

    def get_version(self) -> str:
        return self.client.get_version()

    def auth_status(self) -> Dict[str, Any]:
        return self.client.auth_status()

    def fetch_videos(self, mode: str = "favorites", count: int = 20, max_time: int = 0) -> List[VideoItem]:
        items, _meta = self.fetch_with_meta(mode=mode, count=count, max_time=max_time)
        return items

    def fetch_with_meta(
        self, mode: str = "favorites", count: int = 20, max_time: int = 0
    ) -> Tuple[List[VideoItem], Dict[str, Any]]:
        if mode == "my_videos":
            res = self.client.get_my_videos(count=count, max_time=max_time)
        else:
            res = self.client.get_favorites(count=count, max_time=max_time)

        videos = [_dict_to_video_item(v, source=f"douyin_cli:{mode}") for v in res.get("videos", [])]
        meta = {
            "ok": res.get("ok", False),
            "error_msg": res.get("error_msg", ""),
            "has_more": res.get("has_more", False),
            "cursor": res.get("cursor", 0),
            "filter_reason": res.get("filter_reason", {}),
        }
        return videos, meta

    def enrich_video_text(self, video: VideoItem) -> Tuple[VideoItem, str]:
        """
        尝试为 VideoItem 补充官方高质量视频文本。
        若已存在文本则直接返回；若服务端受限或无文本，优雅降级并返回原因说明。
        """
        if video.high_quality_text.strip():
            return video, ""
        if not video.aweme_id or not self.is_available():
            return video, ""

        res = self.client.get_video_text(video.aweme_id)
        if res.get("available"):
            updated = video.model_copy(update={"high_quality_text": res["text"]})
            return updated, ""
        return video, str(res.get("reason", ""))

    def create_item_from_input(self, raw_url_or_id: str) -> Tuple[Optional[VideoItem], str]:
        """根据输入的视频链接/ID 创建 VideoItem 并尝试提取官方文本。"""
        vid = extract_video_id(raw_url_or_id)
        if not vid:
            return None, "未能从输入中解析出有效的视频 ID"
        item = VideoItem(
            aweme_id=vid,
            title=f"抖音作品 {vid}",
            video_url=f"https://www.douyin.com/video/{vid}",
            source="douyin_cli:direct",
        )
        return self.enrich_video_text(item)

    @staticmethod
    def export_to_csv(videos: List[VideoItem], prefix: str = "cli") -> str:
        raw_list = [
            {
                "aweme_id": v.aweme_id,
                "title": v.title,
                "video_url": v.video_url,
                "tags": v.tags,
                "heat": v.heat,
                "duration": v.duration_ms,
                "high_quality_text": v.high_quality_text,
            }
            for v in videos
        ]
        return save_videos_to_csv(raw_list, prefix=prefix)
