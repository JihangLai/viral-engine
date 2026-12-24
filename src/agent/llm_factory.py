# -*- coding: utf-8 -*-
"""
智能体大模型工厂模块 (LLM Factory)

支持两种标准调用方式：
1. 写入 API 模式 (`mode="api"`)：
   - 支持在代码中直接传入 `api_key` / `base_url` / `model`
   - 也支持从 `.env` 读取 `LLM_*`（兼容 `DOUBAO_*` / `DEEPSEEK_*` / `OPENAI_*`）
2. Muse 调用模式 (`mode="muse"`)：
   - 走独立的 Muse OpenAI 兼容接口（`MUSE_API_KEY` / `MUSE_BASE_URL` / `MUSE_MODEL`）
   - 支持附加 `extra_headers` / `extra_body` 适配各类 Muse 网关路由与鉴权头
"""
from typing import Any, Dict, Optional

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai.chat_models import ChatOpenAI
from pydantic import BaseModel, Field

from config import secrets
from src.domain.models import AgentCallMode


class ModelConfigError(ValueError):
    """模型配置不完整或非法时抛出。"""


class AgentModelConfig(BaseModel):
    """智能体双通道模型配置契约。"""

    mode: AgentCallMode = AgentCallMode.API
    api_key: str = ""
    base_url: str = ""
    model: str = ""
    temperature: float = 0.7
    max_tokens: int = 4096
    timeout: float = 120.0
    bypass_proxy: bool = False
    extra_headers: Dict[str, str] = Field(default_factory=dict)
    extra_body: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def for_api(
        cls,
        api_key: str,
        base_url: str = "",
        model: str = "",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        timeout: float = 120.0,
        bypass_proxy: Optional[bool] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> "AgentModelConfig":
        """方式一：在代码中显式传入或从 .env 读取 API 参数构建配置（源码不硬编码模型与接口地址）。"""
        return cls(
            mode=AgentCallMode.API,
            api_key=(api_key or "").strip(),
            base_url=(base_url or secrets.LLM_BASE_URL).strip(),
            model=(model or secrets.LLM_MODEL).strip(),
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            bypass_proxy=secrets.LLM_BYPASS_PROXY if bypass_proxy is None else bool(bypass_proxy),
            extra_headers=dict(extra_headers or {}),
            extra_body=dict(extra_body or {}),
        )

    @classmethod
    def for_muse(
        cls,
        api_key: str = "",
        base_url: str = "",
        model: str = "",
        temperature: float = 0.2,
        max_tokens: int = 4096,
        timeout: float = 120.0,
        extra_headers: Optional[Dict[str, str]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> "AgentModelConfig":
        """方式二：通过 Muse OpenAI 兼容网关构建配置（留空字段自动回退 .env 中的 MUSE_*）。"""
        return cls(
            mode=AgentCallMode.MUSE,
            api_key=(api_key or secrets.MUSE_API_KEY).strip(),
            base_url=(base_url or secrets.MUSE_BASE_URL).strip(),
            model=(model or secrets.MUSE_MODEL).strip(),
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            extra_headers=dict(extra_headers or {}),
            extra_body=dict(extra_body or {}),
        )

    @classmethod
    def from_env(
        cls,
        mode: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: int = 4096,
        timeout: float = 120.0,
    ) -> "AgentModelConfig":
        """根据环境变量自动构造 `api` 或 `muse` 通道配置。"""
        raw_mode = (mode or secrets.AGENT_MODE or "api").strip().lower()
        temp = secrets.LLM_TEMPERATURE if temperature is None else float(temperature)
        if raw_mode == AgentCallMode.MUSE.value:
            return cls.for_muse(
                api_key=secrets.MUSE_API_KEY,
                base_url=secrets.MUSE_BASE_URL,
                model=secrets.MUSE_MODEL,
                temperature=temp,
                max_tokens=max_tokens,
                timeout=timeout,
            )
        if raw_mode == AgentCallMode.API.value:
            return cls.for_api(
                api_key=secrets.LLM_API_KEY,
                base_url=secrets.LLM_BASE_URL,
                model=secrets.LLM_MODEL,
                temperature=temp,
                max_tokens=max_tokens,
                timeout=timeout,
            )
        raise ModelConfigError(f"不支持的智能体调用方式: {raw_mode!r}，仅支持 'api' 或 'muse'。")


def validate_model_config(config: AgentModelConfig) -> None:
    """校验当前模式所需的核心连接参数是否齐全。"""
    if config.mode == AgentCallMode.MUSE:
        missing = []
        if not config.api_key:
            missing.append("MUSE_API_KEY")
        if not config.base_url:
            missing.append("MUSE_BASE_URL")
        if not config.model:
            missing.append("MUSE_MODEL")
        if missing:
            raise ModelConfigError(
                f"Muse 调用模式缺少必要配置：{', '.join(missing)}。"
                "请通过 AgentModelConfig.for_muse(...) 传入或在 .env 中填写。"
            )
        return

    missing = []
    if not config.api_key:
        missing.append("api_key (或 .env 中的 LLM_API_KEY / DOUBAO_API_KEY / OPENAI_API_KEY)")
    if not config.base_url:
        missing.append("base_url (或 .env 中的 LLM_BASE_URL)")
    if not config.model:
        missing.append("model (或 .env 中的 LLM_MODEL)")
    if missing:
        raise ModelConfigError(
            f"写入 API 模式缺少必要配置：{', '.join(missing)}。"
            "请通过 DouyinBreakdownAgent.from_api(...) 显式写入或在 .env 中配置。"
        )


def build_chat_model(config: AgentModelConfig) -> BaseChatModel:
    """依据 `AgentModelConfig` 构造 LangChain 标准对话模型实例。"""
    validate_model_config(config)

    kwargs: Dict[str, Any] = {
        "model_name": config.model,
        "api_key": config.api_key,
        "base_url": config.base_url,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "timeout": config.timeout,
    }
    if config.extra_headers:
        kwargs["default_headers"] = dict(config.extra_headers)
    if config.extra_body:
        kwargs["extra_body"] = dict(config.extra_body)
    if config.bypass_proxy:
        kwargs["http_client"] = httpx.Client(trust_env=False, timeout=config.timeout)
        kwargs["http_async_client"] = httpx.AsyncClient(trust_env=False, timeout=config.timeout)

    return ChatOpenAI(**kwargs)
