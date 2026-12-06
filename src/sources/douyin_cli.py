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
    title = str(d.get("title", "未命名视频") or "未命名视频")
    # 文本补全后标题仍是占位符时，留给 enrich_video_text 用文案首行替换
    return VideoItem(
        aweme_id=str(d.get("aweme_id", "") or ""),
        title=title,
        video_url=str(d.get("video_url", "") or ""),
        tags=str(d.get("tags", "") or ""),
        heat=int(d.get("heat", 0) or 0),
        duration_ms=int(d.get("duration", 0) or 0),
        high_quality_text=str(d.get("high_quality_text", "") or ""),
        source=source,
        extra={
            "cover_url": str(d.get("cover_url", "") or ""),
            "create_time": int(d.get("create_time", 0) or 0),
            "raw_source": str(d.get("raw_source", "") or ""),
        },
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
        self, mode: str = "favorites", count: int = 20, max_time: int = 0,
        enrich_text: bool = True,
    ) -> Tuple[List[VideoItem], Dict[str, Any]]:
        """拉取并（默认）做 video text 文本补全。

        enrich_text=True 时，对只有 ID 的条目逐条调 video text 补文案、
        标题、标签。注意这一步补不了时长/热度（CLI 没有这个接口），
        时长/热度见 douyin_page.py 的 Playwright 补全（可选）。
        """
        if mode == "my_videos":
            res = self.client.get_my_videos(count=count, max_time=max_time,
                                            enrich_text=enrich_text)
        else:
            res = self.client.get_favorites(count=count, max_time=max_time,
                                            enrich_text=enrich_text)

        videos = [_dict_to_video_item(v, source=f"douyin_cli:{mode}") for v in res.get("videos", [])]
        meta = {
            "ok": res.get("ok", False),
            "error_msg": res.get("error_msg", ""),
            "has_more": res.get("has_more", False),
            "cursor": res.get("cursor", 0),
            "filter_reason": res.get("filter_reason", {}),
            # 标记这批是不是只有 ID（没有完整元数据），界面可用它提示用户
            "id_only": bool(res.get("id_only", False)),
            "enriched": int(res.get("enriched", 0) or 0),
        }
        return videos, meta

    def enrich_video_text(self, video: VideoItem) -> Tuple[VideoItem, str]:
        """
        尝试为 VideoItem 补充官方高质量视频文本。
        若已存在文本则直接返回；若服务端受限或无文本，优雅降级并返回原因说明。
        补到文本后，标题是“作品 <id>”占位符时用文案首行替换，标签从文案提取。
        """
        if video.high_quality_text.strip():
            return video, ""
        if not video.aweme_id or not self.is_available():
            return video, ""

        res = self.client.get_video_text(video.aweme_id)
        if res.get("available"):
            text = res["text"]
            update: Dict[str, Any] = {"high_quality_text": text}
            title = (video.title or "").strip()
            if not title or title == f"作品 {video.aweme_id}" or title == "未命名视频":
                first = ""
                for line in text.splitlines():
                    line = line.strip()
                    if line:
                        import re as _re
                        line = _re.sub(r"^(#\S+\s*)+", "", line).strip()
                        line = _re.sub(r"(\s+#\S+)+$", "", line).strip()
                        first = line[:40]
                        break
                if first:
                    update["title"] = first
            if not video.tags:
                import re as _re
                tags = _re.findall(r"#([^\s#]+)", text)
                if tags:
                    update["tags"] = ",".join(tags)
            return video.model_copy(update=update), ""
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
