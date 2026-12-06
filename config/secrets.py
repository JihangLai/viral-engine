# -*- coding: utf-8 -*-
"""
统一密钥与模型配置加载模块
所有敏感配置从 .env 文件或环境变量读取，禁止硬编码。
"""
import os
from dotenv import load_dotenv

load_dotenv()


# ==================== 默认智能体调用方式 (api | muse) ====================
AGENT_MODE = os.getenv("AGENT_MODE", "api").strip().lower() or "api"

# ==================== 方式一：直接 API 配置 (OpenAI 兼容接口) ====================
DOUBAO_API_KEY = os.getenv("DOUBAO_API_KEY", "").strip()
DOUBAO_BASE_URL = os.getenv("DOUBAO_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3").strip()
DOUBAO_MODEL = os.getenv("DOUBAO_MODEL", "doubao-seed-1-8-251228").strip()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").strip()
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip()

# 通用直连 API 优先项（若未显式设置，依次回退到豆包 -> DeepSeek -> OpenAI）
LLM_API_KEY = (
    os.getenv("LLM_API_KEY", "").strip()
    or DOUBAO_API_KEY
    or DEEPSEEK_API_KEY
    or OPENAI_API_KEY
)
LLM_BASE_URL = (
    os.getenv("LLM_BASE_URL", "").strip()
    or (DOUBAO_BASE_URL if DOUBAO_API_KEY else "")
    or (DEEPSEEK_BASE_URL if DEEPSEEK_API_KEY else "")
    or OPENAI_BASE_URL
)
LLM_MODEL = (
    os.getenv("LLM_MODEL", "").strip()
    or (DOUBAO_MODEL if DOUBAO_API_KEY else "")
    or (DEEPSEEK_MODEL if DEEPSEEK_API_KEY else "")
    or OPENAI_MODEL
)

# ==================== 方式二：Muse OpenAI 兼容接口配置 ====================
MUSE_API_KEY = os.getenv("MUSE_API_KEY", "").strip()
MUSE_BASE_URL = os.getenv("MUSE_BASE_URL", "").strip()
MUSE_MODEL = (os.getenv("MUSE_MODEL", "").strip() or os.getenv("MUSE_LLM_MODEL", "").strip())

# ==================== 抖音爬虫 Cookies ====================
DY_COOKIES = os.getenv("DY_COOKIES", "").strip()
