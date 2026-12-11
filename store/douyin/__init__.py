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


async def update_douyin_aweme(aweme_item: Dict):
    aweme_id = aweme_item.get("aweme_id")
    
    # 1. Video URL
    video_url = f"https://www.douyin.com/video/{aweme_id}"
    
    # 2. Tags extraction
    # Try text_extra first (structured tags)
    text_extra = aweme_item.get("text_extra", [])
    tags_list = []
    if text_extra:
        for extra in text_extra:
            if "hashtag_name" in extra:
                tags_list.append(extra["hashtag_name"])
    
    # Fallback/Supplement: extract from desc if needed (or combine)
    # Usually text_extra is sufficient for Douyin. 
    # If text_extra is empty, try regex on desc.
    if not tags_list:
        desc = aweme_item.get("desc", "")
        if desc:
            tags_list = re.findall(r"#(\S+)", desc)
        
    tags_str = ",".join(tags_list)

    # Extract additional fields for visualization
    desc = aweme_item.get("desc", "")
    statistics = aweme_item.get("statistics", {})
    digg_count = statistics.get("digg_count", 0)
    video_info = aweme_item.get("video", {}) or {}
    duration = video_info.get("duration", 0)

    # 提取最高优先级无水印 MP4 视频播放地址，供后续逐帧拆解直接下载
    play_url = ""
    bit_rates = video_info.get("bit_rate") or []
    if isinstance(bit_rates, list):
        for br in bit_rates:
            if isinstance(br, dict):
                urls = ((br.get("play_addr") or {}).get("url_list") or [])
                if urls:
                    play_url = str(urls[0])
                    break
    if not play_url:
        for addr_key in ("play_addr", "play_addr_h264", "download_addr"):
            addr = video_info.get(addr_key) or {}
            urls = addr.get("url_list") or [] if isinstance(addr, dict) else []
            if urls:
                play_url = str(urls[0])
                break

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
        f"[store.douyin.update_douyin_aweme] douyin aweme id:{aweme_id}, url:{video_url}, tags:{tags_str}")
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