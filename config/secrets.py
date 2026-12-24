# -*- coding: utf-8 -*-
"""
统一密钥与模型配置加载模块

安全隔离规范：
- 所有模型名称、接口地址（Base URL）、API 密钥、Cookies 均仅从项目根目录 `.env` 或系统环境变量读取；
- 源码中禁止硬编码任何真实密钥、私有网关地址、具体模型 ID 或个人账号凭据；
- 本地 `.env` 文件已加入 `.gitignore`，严禁提交至版本库。
"""
import os
from pathlib import Path
from dotenv import load_dotenv

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=True)


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name, default) or "").strip()


# ==================== 默认智能体调用方式 (api | muse) ====================
AGENT_MODE = _env("AGENT_MODE", "api").lower() or "api"

# ==================== 方式一：直接 API 配置 (OpenAI 兼容协议) ====================
# 兼容可选的厂商前缀变量（默认均为空，仅读取用户本地环境变量）
DOUBAO_API_KEY = _env("DOUBAO_API_KEY")
DOUBAO_BASE_URL = _env("DOUBAO_BASE_URL")
DOUBAO_MODEL = _env("DOUBAO_MODEL")

OPENAI_API_KEY = _env("OPENAI_API_KEY")
OPENAI_BASE_URL = _env("OPENAI_BASE_URL")
OPENAI_MODEL = _env("OPENAI_MODEL")

DEEPSEEK_API_KEY = _env("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = _env("DEEPSEEK_BASE_URL")
DEEPSEEK_MODEL = _env("DEEPSEEK_MODEL")

_PRIMARY_API_KEY = _env("LLM_API_KEY")

# 通用直连 API 优先项：优先读取 LLM_*，未配置时按需回退兼容环境变量
LLM_API_KEY = _PRIMARY_API_KEY or DOUBAO_API_KEY or DEEPSEEK_API_KEY or OPENAI_API_KEY
LLM_BASE_URL = (
    _env("LLM_BASE_URL")
    or (DOUBAO_BASE_URL if (not _PRIMARY_API_KEY and DOUBAO_API_KEY) else "")
    or (DEEPSEEK_BASE_URL if (not _PRIMARY_API_KEY and DEEPSEEK_API_KEY) else "")
    or (OPENAI_BASE_URL if (not _PRIMARY_API_KEY and OPENAI_API_KEY) else "")
)
LLM_MODEL = (
    _env("LLM_MODEL")
    or (DOUBAO_MODEL if (not _PRIMARY_API_KEY and DOUBAO_API_KEY) else "")
    or (DEEPSEEK_MODEL if (not _PRIMARY_API_KEY and DEEPSEEK_API_KEY) else "")
    or (OPENAI_MODEL if (not _PRIMARY_API_KEY and OPENAI_API_KEY) else "")
)
try:
    LLM_TEMPERATURE = float(_env("LLM_TEMPERATURE", "0.7") or "0.7")
except ValueError:
    LLM_TEMPERATURE = 0.7
LLM_BYPASS_PROXY = _env("LLM_BYPASS_PROXY", "false").lower() in ("1", "true", "yes", "on")

# ==================== 方式二：Muse OpenAI 兼容接口配置 ====================
MUSE_API_KEY = _env("MUSE_API_KEY")
MUSE_BASE_URL = _env("MUSE_BASE_URL")
MUSE_MODEL = _env("MUSE_MODEL") or _env("MUSE_LLM_MODEL")

# ==================== 抖音爬虫 Cookies（可选备用） ====================
DY_COOKIES = _env("DY_COOKIES")

# ==================== Tailscale Muse 文件接力配置（全部由 .env 提供，禁止硬编码本机路径） ====================
MUSE_RELAY_DIR = _env("MUSE_RELAY_DIR")
MUSE_RELAY_WORKSPACE_ROOT = _env("MUSE_RELAY_WORKSPACE_ROOT")
MUSE_RELAY_SOURCE = _env("MUSE_RELAY_SOURCE", "pane") or "pane"
MUSE_RELAY_ANSWER_LANGUAGE = _env("MUSE_RELAY_ANSWER_LANGUAGE", "zh") or "zh"

# ==================== Gemini API 提示词生图与多模态视频生成配置（全部由 .env 提供，禁止硬编码模型与密钥） ====================
GEMINI_API_KEY = _env("GEMINI_API_KEY") or _env("GOOGLE_API_KEY")
GEMINI_IMAGE_MODEL = _env("GEMINI_IMAGE_MODEL")
GEMINI_IMAGE_ASPECT_RATIO = _env("GEMINI_IMAGE_ASPECT_RATIO", "9:16") or "9:16"
GEMINI_IMAGE_SIZE = _env("GEMINI_IMAGE_SIZE", "1K") or "1K"

GEMINI_VIDEO_MODEL = _env("GEMINI_VIDEO_MODEL")
GEMINI_VIDEO_RESOLUTION = (_env("GEMINI_VIDEO_RESOLUTION", "360p") or "360p").lower()
GEMINI_VIDEO_DURATION = _env("GEMINI_VIDEO_DURATION", "5") or "5"
VIDEO_CHANNEL_DEFAULT = (_env("VIDEO_CHANNEL_DEFAULT", "api") or "api").lower()
