# -*- coding: utf-8 -*-
"""
抖音视频链接解析工具。
"""
import re


def extract_video_id(raw: str) -> str:
    """从纯数字作品 ID 或抖音分享链接中提取 15~22 位 aweme_id。"""
    text = (raw or "").strip()
    if not text:
        return ""
    if text.isdigit() and len(text) >= 15:
        return text
    for pattern in (
        r"/video/(\d{15,22})",
        r"/note/(\d{15,22})",
        r"modal_id=(\d{15,22})",
        r"item_ids?=(\d{15,22})",
        r"(?<!\d)(\d{18,22})(?!\d)",
    ):
        m = re.search(pattern, text)
        if m:
            return m.group(1)
    return ""
