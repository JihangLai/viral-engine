# -*- coding: utf-8 -*-
"""
基础配置 - 向后兼容层
所有配置统一从 config.settings.settings 加载。
新代码应直接使用 from config.settings import settings
"""
from config.settings import settings

# 向后兼容：导出为模块级变量，使 config.SAVE_DATA_OPTION 等旧引用继续工作
PLATFORM = settings.PLATFORM
KEYWORDS = settings.KEYWORDS
LOGIN_TYPE = settings.LOGIN_TYPE
COOKIES = settings.COOKIES
SORT_TYPE = settings.SORT_TYPE
CRAWLER_TYPE = settings.CRAWLER_TYPE
HEADLESS = settings.HEADLESS
SAVE_LOGIN_STATE = settings.SAVE_LOGIN_STATE
SAVE_DATA_OPTION = settings.SAVE_DATA_OPTION
USER_DATA_DIR = settings.USER_DATA_DIR
START_PAGE = settings.START_PAGE
CRAWLER_MAX_NOTES_COUNT = settings.CRAWLER_MAX_NOTES_COUNT
MAX_CONCURRENCY_NUM = settings.MAX_CONCURRENCY_NUM
ENABLE_GET_IMAGES = settings.ENABLE_GET_IMAGES
ENABLE_GET_COMMENTS = settings.ENABLE_GET_COMMENTS
ENABLE_GET_SUB_COMMENTS = settings.ENABLE_GET_SUB_COMMENTS

# Redis (可选)
REDIS_DB_HOST = settings.REDIS_DB_HOST
REDIS_DB_PWD = settings.REDIS_DB_PWD

# AI
LLM_API_KEY = settings.LLM_API_KEY
ANALYSIS_THREAD_NUM = settings.ANALYSIS_THREAD_NUM

# 业务限额
CRAWLER_LIMIT = settings.CRAWLER_LIMIT
