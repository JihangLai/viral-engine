# -*- coding: utf-8 -*-
"""
统一配置管理
集中管理所有非密钥配置，密钥从 config.secrets 加载。
"""
import os
from config.secrets import (
    DEEPSEEK_API_KEY,
    DY_COOKIES,
    LLM_API_KEY,
    OPENAI_API_KEY,
)


class Settings:
    """全局配置单例。通过 `from config.settings import settings` 使用。"""

    # ==================== 平台配置 ====================
    PLATFORM = os.getenv("PLATFORM", "dy")
    KEYWORDS = os.getenv("KEYWORDS", "")
    LOGIN_TYPE = os.getenv("LOGIN_TYPE", "qrcode")
    CRAWLER_TYPE = os.getenv("CRAWLER_TYPE", "search")
    SORT_TYPE = os.getenv("SORT_TYPE", "popularity_descending")
    START_PAGE = int(os.getenv("START_PAGE", "1"))

    # ==================== Cookies ====================
    COOKIES = DY_COOKIES

    # ==================== 爬虫控制 ====================
    ENABLE_IP_PROXY = os.getenv("ENABLE_IP_PROXY", "false").lower() == "true"
    IP_PROXY_POOL_COUNT = int(os.getenv("IP_PROXY_POOL_COUNT", "2"))
    IP_PROXY_PROVIDER_NAME = os.getenv("IP_PROXY_PROVIDER_NAME", "kuaidaili")
    HEADLESS = os.getenv("HEADLESS", "false").lower() == "true"
    SAVE_LOGIN_STATE = os.getenv("SAVE_LOGIN_STATE", "true").lower() == "true"
    SAVE_DATA_OPTION = os.getenv("SAVE_DATA_OPTION", "csv")
    USER_DATA_DIR = os.getenv("USER_DATA_DIR", "%s_user_data_dir")
    CRAWLER_MAX_NOTES_COUNT = int(os.getenv("CRAWLER_MAX_NOTES_COUNT", "20"))
    MAX_CONCURRENCY_NUM = int(os.getenv("MAX_CONCURRENCY_NUM", "4"))

    # ==================== 功能开关 ====================
    ENABLE_GET_IMAGES = os.getenv("ENABLE_GET_IMAGES", "false").lower() == "true"
    ENABLE_GET_COMMENTS = os.getenv("ENABLE_GET_COMMENTS", "false").lower() == "true"
    ENABLE_GET_SUB_COMMENTS = os.getenv("ENABLE_GET_SUB_COMMENTS", "true").lower() == "true"

    # ==================== AI 配置（统一由 config.secrets 从 .env 加载） ====================
    LLM_API_KEY = LLM_API_KEY
    OPENAI_API_KEY = OPENAI_API_KEY
    DEEPSEEK_API_KEY = DEEPSEEK_API_KEY
    ANALYSIS_THREAD_NUM = int(os.getenv("ANALYSIS_THREAD_NUM", "10"))

    # ==================== Redis (可选：短信登录/代理池缓存) ====================
    REDIS_DB_HOST = os.getenv("REDIS_DB_HOST", "127.0.0.1")
    REDIS_DB_PWD = os.getenv("REDIS_DB_PWD", "")

    # ==================== 业务限额 ====================
    CRAWLER_LIMIT = int(os.getenv("CRAWLER_LIMIT", "10000"))


# 全局单例
settings = Settings()
