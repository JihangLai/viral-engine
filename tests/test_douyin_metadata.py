# -*- coding: utf-8 -*-
"""
抖音拉取逻辑修订的回归测试（标准库 unittest，兼容 pytest）。

背景：`video list` / `user favorites` 调用的 doubao 接口只回视频 ID 列表，
不回标题、时长、热度。本测试用模拟的 CLI 返回验证：
1. ID-only 返回能解析出正确 ID 与占位标题，不崩；
2. 完整 AwemeList / 嵌套 aweme / 驼峰字段 / 秒级时长能解析全；
3. video text 能把文案首行补成标题、把 #标签补进 tags；
4. Playwright 页面提取器能从 __NEXT_DATA__ 抠出标题/时长/点赞；
5. 时长未知时 duration_str 显示“未知”而非误导人的 00:00。

跑法：python -m pytest tests/test_douyin_metadata.py -v
（不需要登录、不需要联网。）
"""
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from douyin_cli_client import (  # noqa: E402
    DouyinOpenCLIClient,
    _extract_items_and_ids,
    normalize_cli_video_item,
)
from src.domain.models import VideoItem  # noqa: E402
from src.sources.douyin_page import extract_from_page_html  # noqa: E402


class TestNormalize(unittest.TestCase):
    def test_item_ids_only(self):
        items, ids = _extract_items_and_ids(
            {"ItemIds": ["7612897462147217061"], "Cursor": 0, "HasMore": False})
        self.assertEqual(ids, ["7612897462147217061"])
        self.assertEqual(items, [])
        v = normalize_cli_video_item("7612897462147217061")
        self.assertEqual(v["aweme_id"], "7612897462147217061")
        self.assertEqual(v["title"], "作品 7612897462147217061")
        self.assertEqual(v["video_url"], "https://www.douyin.com/video/7612897462147217061")
        self.assertEqual(v["duration"], 0)
        self.assertEqual(v["heat"], 0)

    def test_empty_dict_does_not_crash(self):
        v = normalize_cli_video_item({})
        self.assertEqual(v["aweme_id"], "")
        self.assertEqual(v["title"], "")
        self.assertEqual(v["duration"], 0)

    def test_full_aweme_list(self):
        items, _ = _extract_items_and_ids({
            "AwemeList": [{
                "aweme_id": "1234567890123456789",
                "desc": "测试标题 #标签A #标签B",
                "share_url": "https://www.douyin.com/video/1234567890123456789",
                "statistics": {"digg_count": 1200, "play_count": 50000},
                "video": {"duration": 45000},
                "text_extra": [{"hashtag_name": "标签A"}, {"hashtag_name": "标签B"}],
            }]
        })
        v = normalize_cli_video_item(items[0])
        self.assertEqual(v["title"], "测试标题 #标签A #标签B")
        self.assertEqual(v["heat"], 1200)
        self.assertEqual(v["duration"], 45000)
        self.assertEqual(v["tags"], "标签A,标签B")

    def test_nested_aweme_camel_case_float_seconds(self):
        v = normalize_cli_video_item({
            "aweme": {"itemId": "999", "desc": "嵌套标题",
                      "video": {"duration": 45.2},
                      "statistics": {"diggCount": 88}}})
        self.assertEqual(v["aweme_id"], "999")
        self.assertEqual(v["title"], "嵌套标题")
        self.assertEqual(v["duration"], 45200)
        self.assertEqual(v["heat"], 88)


class TestEnrichWithText(unittest.TestCase):
    def test_text_fills_title_and_tags(self):
        client = DouyinOpenCLIClient(bin_path="/nonexistent/douyin-open-cli")
        client.get_video_text = lambda vid: {
            "ok": True, "available": True,
            "text": "先说一个钩子 #干货\n第二行是正文",
        }
        videos = [normalize_cli_video_item("7612897462147217061")]
        videos, n = client.enrich_videos(videos)
        self.assertEqual(n, 1)
        self.assertEqual(videos[0]["title"], "先说一个钩子")
        self.assertEqual(videos[0]["tags"], "干货")
        self.assertTrue(videos[0]["high_quality_text"].startswith("先说一个钩子"))

    def test_text_unavailable_keeps_original(self):
        client = DouyinOpenCLIClient(bin_path="/nonexistent/douyin-open-cli")
        client.get_video_text = lambda vid: {"ok": False, "available": False, "text": ""}
        videos = [normalize_cli_video_item("7612897462147217061")]
        videos, n = client.enrich_videos(videos)
        self.assertEqual(n, 0)
        self.assertEqual(videos[0]["title"], "作品 7612897462147217061")


class TestPageExtractor(unittest.TestCase):
    def test_next_data(self):
        html = ('<html><script id="__NEXT_DATA__" type="application/json">'
                '{"props":{"pageProps":{"aweme": {"desc": "页面标题", '
                '"video": {"duration": 32000}, '
                '"statistics": {"digg_count": 777}, '
                '"text_extra": [{"hashtag_name": "测"}]}}}}'
                '</script></html>')
        meta = extract_from_page_html(html)
        self.assertEqual(meta.get("title"), "页面标题")
        self.assertEqual(meta.get("duration_ms"), 32000)
        self.assertEqual(meta.get("stats", {}).get("digg_count"), 777)
        self.assertEqual(meta.get("tags"), "测")

    def test_no_next_data_returns_empty(self):
        self.assertEqual(extract_from_page_html("<html></html>"), {})


class TestDurationUnknown(unittest.TestCase):
    def test_unknown_duration_shows_unknown(self):
        self.assertEqual(VideoItem().duration_str, "未知")
        self.assertEqual(VideoItem(duration_ms=65000).duration_str, "01:05")


if __name__ == "__main__":
    unittest.main()
