# -*- coding: utf-8 -*-
# @Author  : relakkes@gmail.com
# @Time    : 2024/1/14 18:46
# @Desc    :
import re
from typing import List

import config

from .douyin_store_impl import *

class DouyinStoreFactory:
    STORES = {
        "csv": DouyinCsvStoreImplement,
        "json": DouyinJsonStoreImplement
    }

    @staticmethod
    def create_store() -> AbstractStore:
        store_class = DouyinStoreFactory.STORES.get(config.SAVE_DATA_OPTION)
        if not store_class:
            raise ValueError(
                "[DouyinStoreFactory.create_store] Invalid save option only supported csv or json ...")
        return store_class()


_AUDIO_URL_HINTS = (
    ".mp3",
    ".m4a",
    ".aac",
    "/ies-music",
    "music-east",
    "ies-music-hj",
    "douyinstatic.com/obj/tos-cn-ve-",
    "douyinstatic.com/tos-cn-v-",
    "douyinstatic.com/tos-cn-ve-",
)


def _is_audio_only_url(url: str) -> bool:
    low = str(url or "").strip().lower()
    if not low:
        return True
    return any(tok in low for tok in _AUDIO_URL_HINTS)


def extract_best_video_play_url(aweme_item: Dict) -> str:
    """提取最高优先级无水印视频播放地址，严格排除图文笔记附带的纯音频（.mp3）链接。"""
    video_info = aweme_item.get("video") or {}
    if not isinstance(video_info, dict):
        return ""

    bit_rates = video_info.get("bit_rate") or []
    if isinstance(bit_rates, list):
        for br in bit_rates:
            if not isinstance(br, dict):
                continue
            urls = ((br.get("play_addr") or {}).get("url_list") or [])
            for u in urls:
                if u and not _is_audio_only_url(u):
                    return str(u)

    for addr_key in ("play_addr", "play_addr_h264", "download_addr"):
        addr = video_info.get(addr_key) or {}
        urls = addr.get("url_list") or [] if isinstance(addr, dict) else []
        for u in urls:
            if u and not _is_audio_only_url(u):
                return str(u)
    return ""


def _normalize_duration_to_ms(raw_val) -> int:
    """将不同字段返回的视频时长统一换算为毫秒（兼容秒级与毫秒级）。"""
    if raw_val is None or raw_val == "":
        return 0
    try:
        num = float(raw_val)
    except (ValueError, TypeError):
        return 0
    if num <= 0:
        return 0
    # 抖音正常短视频毫秒值一般 >= 1000；若落入 (0, 600) 则大概率是秒级返回
    if num < 600:
        return int(round(num * 1000))
    return int(round(num))


def extract_aweme_duration_ms(aweme_item: Dict) -> int:
    """多路径提取抖音视频真实时长（毫秒），解决单一 video.duration 为 0 导致显示未知的问题。"""
    if not isinstance(aweme_item, dict):
        return 0
    video_info = aweme_item.get("video") or {}
    candidates = []
    if isinstance(video_info, dict):
        candidates.append(video_info.get("duration"))
        for addr_key in ("play_addr", "play_addr_h264", "download_addr"):
            addr = video_info.get(addr_key)
            if isinstance(addr, dict):
                candidates.append(addr.get("duration"))
        bit_rates = video_info.get("bit_rate") or []
        if isinstance(bit_rates, list):
            for br in bit_rates:
                if isinstance(br, dict):
                    candidates.append(br.get("duration"))
                    pa = br.get("play_addr")
                    if isinstance(pa, dict):
                        candidates.append(pa.get("duration"))
    candidates.append(aweme_item.get("duration"))

    for raw in candidates:
        ms = _normalize_duration_to_ms(raw)
        if ms > 0:
            return ms
    return 0


def is_real_video_aweme(aweme_item: Dict) -> bool:
    """判断抖音条目是否为真实视频（自动排除图文笔记、无视频流卡片及纯音频条目）。"""
    if not isinstance(aweme_item, dict) or not aweme_item.get("aweme_id"):
        return False
    # 抖音图文笔记常见 aweme_type 为 68 / 2 / 150，或带有非空 images 列表
    try:
        aweme_type = int(aweme_item.get("aweme_type") or 0)
    except (ValueError, TypeError):
        aweme_type = 0
    if aweme_type in (2, 68, 150):
        return False
    images = aweme_item.get("images")
    if isinstance(images, list) and len(images) > 0:
        return False
    play_url = extract_best_video_play_url(aweme_item)
    return bool(play_url)


async def update_douyin_aweme(aweme_item: Dict):
    aweme_id = aweme_item.get("aweme_id")
    
    # 1. Video URL
    video_url = f"https://www.douyin.com/video/{aweme_id}"
    
    # 2. Tags extraction
    text_extra = aweme_item.get("text_extra", [])
    tags_list = []
    if text_extra:
        for extra in text_extra:
            if "hashtag_name" in extra:
                tags_list.append(extra["hashtag_name"])
    
    if not tags_list:
        desc = aweme_item.get("desc", "")
        if desc:
            tags_list = re.findall(r"#(\S+)", desc)
        
    tags_str = ",".join(tags_list)

    # Extract additional fields for visualization
    desc = aweme_item.get("desc", "")
    statistics = aweme_item.get("statistics", {}) or {}
    digg_count = statistics.get("digg_count", 0)
    duration = extract_aweme_duration_ms(aweme_item)
    play_url = extract_best_video_play_url(aweme_item)

    save_content_item = {
        "aweme_id": aweme_id,
        "title": desc,
        "video_url": video_url,
        "tags": tags_str,
        "heat": digg_count,
        "duration": duration,
        "play_url": play_url,
    }
    
    utils.logger.info(
        f"[store.douyin.update_douyin_aweme] douyin aweme id:{aweme_id}, duration_ms:{duration}, url:{video_url}, tags:{tags_str}")
    await DouyinStoreFactory.create_store().store_content(content_item=save_content_item)


async def batch_update_dy_aweme_comments(aweme_id: str, comments: List[Dict], task_id: str, user_id: str):
    if not comments:
        return
    for comment_item in comments:
        await update_dy_aweme_comment(aweme_id, comment_item, task_id, user_id)


async def update_dy_aweme_comment(aweme_id: str, comment_item: Dict, task_id: str, user_id: str):
    comment_aweme_id = comment_item.get("aweme_id")
    if aweme_id != comment_aweme_id:
        utils.logger.error(
            f"[store.douyin.update_dy_aweme_comment] comment_aweme_id: {comment_aweme_id} != aweme_id: {aweme_id}")
        return
    user_info = comment_item.get("user", {})
    comment_id = comment_item.get("cid")
    avatar_info = user_info.get("avatar_medium", {}) or user_info.get("avatar_300x300", {}) or user_info.get(
        "avatar_168x168", {}) or user_info.get("avatar_thumb", {}) or {}
    save_comment_item = {
        "comment_id": comment_id,
        "create_time": comment_item.get("create_time"),
        "ip_location": comment_item.get("ip_label", ""),
        "aweme_id": aweme_id,
        "content": comment_item.get("text"),
        "user_id": user_info.get("uid"),
        "sec_uid": user_info.get("sec_uid"),
        "short_user_id": user_info.get("short_id"),
        "user_unique_id": user_info.get("unique_id"),
        "user_signature": user_info.get("signature"),
        "nickname": user_info.get("nickname"),
        "avatar": avatar_info.get("url_list", [""])[0],
        "sub_comment_count": str(comment_item.get("reply_comment_total", 0)),
        "last_modify_ts": utils.get_current_timestamp(),
        "task_id": task_id
    }
    utils.logger.info(
        f"[store.douyin.update_dy_aweme_comment] douyin aweme comment: {comment_id}, content: {save_comment_item.get('content')}, awame_id: {save_comment_item.get('aweme_id')}, user_id: {user_id}")

    await DouyinStoreFactory.create_store().n_store_comment(comment_item=save_comment_item, task_id=task_id, user_id=user_id)

    # await DouyinStoreFactory.create_store().store_comment(comment_item=save_comment_item)