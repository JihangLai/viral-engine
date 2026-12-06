"""
统一密钥管理模块
所有敏感配置从 .env 文件或环境变量读取，禁止硬编码。
"""
import os
from dotenv import load_dotenv

load_dotenv()


def _require(key: str) -> str:
    """读取环境变量，缺失时返回空字符串并打印警告。"""
    val = os.getenv(key, "")
    if not val:
        print(f"[WARNING] 环境变量 {key} 未设置，相关功能可能不可用")
    return val


# ==================== 火山引擎 / 豆包 ====================
DOUBAO_API_KEY = _require("DOUBAO_API_KEY")
DOUBAO_BASE_URL = os.getenv("DOUBAO_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
DOUBAO_MODEL = os.getenv("DOUBAO_MODEL", "doubao-seed-1-8-251228")

IMAGE_GEN_API_KEY = _require("IMAGE_GEN_API_KEY")
IMAGE_GEN_BASE_URL = os.getenv("IMAGE_GEN_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
IMAGE_GEN_MODEL = os.getenv("IMAGE_GEN_MODEL", "doubao-seedream-3-0-t2i-250415")

VIDEO_GEN_API_KEY = _require("VIDEO_GEN_API_KEY")
VIDEO_GEN_BASE_URL = os.getenv("VIDEO_GEN_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
VIDEO_GEN_MODEL = os.getenv("VIDEO_GEN_MODEL", "doubao-seedance-2-0-260128")

# ==================== OpenAI / DeepSeek ====================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")

# ==================== Cookies ====================
DY_COOKIES = os.getenv("DY_COOKIES", "")
