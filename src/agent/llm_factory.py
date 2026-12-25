# -*- coding: utf-8 -*-
"""
智能体大模型工厂模块 (LLM Factory)

统一基于标准 OpenAI 兼容多模态协议构建视觉拆解模型：
- 优先从本地 `.env` 读取 `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL`
- 也支持代码显式传入 `AgentModelConfig.for_api(...)`
- 支持通过 `LLM_BYPASS_PROXY=true` 绕过系统代理直连国内多模态接口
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
    """智能体 OpenAI 兼容多模态模型配置契约。"""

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
        """通过显式参数或本地 .env 构建 OpenAI 兼容多模态模型配置（源码不硬编码模型与接口地址）。"""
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
    def from_env(
        cls,
        mode: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: int = 4096,
        timeout: float = 120.0,
    ) -> "AgentModelConfig":
        """从本地 .env 构造 OpenAI 兼容多模态模型配置。"""
        _ = mode  # 保留参数签名兼容旧调用
        temp = secrets.LLM_TEMPERATURE if temperature is None else float(temperature)
        return cls.for_api(
            api_key=secrets.LLM_API_KEY,
            base_url=secrets.LLM_BASE_URL,
            model=secrets.LLM_MODEL,
            temperature=temp,
            max_tokens=max_tokens,
            timeout=timeout,
        )


def validate_model_config(config: AgentModelConfig) -> None:
    """校验 OpenAI 兼容多模态模型连接参数是否齐全。"""
    missing = []
    if not config.api_key:
        missing.append("api_key (或 .env 中的 LLM_API_KEY)")
    if not config.base_url:
        missing.append("base_url (或 .env 中的 LLM_BASE_URL)")
    if not config.model:
        missing.append("model (或 .env 中的 LLM_MODEL)")
    if missing:
        raise ModelConfigError(
            f"拆解模型缺少必要配置：{', '.join(missing)}。"
            "请复制 .env.example 为 .env 并填写你的 OpenAI 兼容多模态模型配置。"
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
