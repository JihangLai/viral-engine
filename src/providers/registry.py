# -*- coding: utf-8 -*-
"""
Provider 工厂注册表 (ProviderRegistry)
允许通过名称（volcengine / muse）或环境变量（LLM_PROVIDER / IMAGE_PROVIDER / VIDEO_PROVIDER）无痛切换底层引擎。
"""
import os
from typing import Dict, List, Type

from src.providers.base import (
    AsyncVideoProvider,
    ImageProvider,
    LLMProvider,
    ProviderError,
    VisionProvider,
)
from src.providers.muse import (
    MuseImageProvider,
    MuseLLMProvider,
    MuseVideoProvider,
    MuseVisionProvider,
)
from src.providers.volcengine import (
    VolcengineImageProvider,
    VolcengineLLMProvider,
    VolcengineVideoProvider,
    VolcengineVisionProvider,
)


class ProviderRegistry:
    LLM_PROVIDERS: Dict[str, Type[LLMProvider]] = {
        "volcengine": VolcengineLLMProvider,
        "muse": MuseLLMProvider,
    }
    VISION_PROVIDERS: Dict[str, Type[VisionProvider]] = {
        "volcengine": VolcengineVisionProvider,
        "muse": MuseVisionProvider,
    }
    IMAGE_PROVIDERS: Dict[str, Type[ImageProvider]] = {
        "volcengine": VolcengineImageProvider,
        "muse": MuseImageProvider,
    }
    VIDEO_PROVIDERS: Dict[str, Type[AsyncVideoProvider]] = {
        "volcengine": VolcengineVideoProvider,
        "muse": MuseVideoProvider,
    }

    @classmethod
    def available_names(cls) -> List[str]:
        return list(cls.LLM_PROVIDERS.keys())

    @classmethod
    def get_llm(cls, name: str = "", **kwargs) -> LLMProvider:
        key = (name or os.getenv("LLM_PROVIDER", "volcengine")).strip().lower()
        prov_cls = cls.LLM_PROVIDERS.get(key)
        if not prov_cls:
            raise ProviderError(f"未知 LLM Provider: {key}，可选: {list(cls.LLM_PROVIDERS)}")
        return prov_cls(**kwargs)

    @classmethod
    def get_vision(cls, name: str = "", **kwargs) -> VisionProvider:
        key = (name or os.getenv("VISION_PROVIDER", "volcengine")).strip().lower()
        prov_cls = cls.VISION_PROVIDERS.get(key)
        if not prov_cls:
            raise ProviderError(f"未知 Vision Provider: {key}，可选: {list(cls.VISION_PROVIDERS)}")
        return prov_cls(**kwargs)

    @classmethod
    def get_image(cls, name: str = "", **kwargs) -> ImageProvider:
        key = (name or os.getenv("IMAGE_PROVIDER", "volcengine")).strip().lower()
        prov_cls = cls.IMAGE_PROVIDERS.get(key)
        if not prov_cls:
            raise ProviderError(f"未知 Image Provider: {key}，可选: {list(cls.IMAGE_PROVIDERS)}")
        return prov_cls(**kwargs)

    @classmethod
    def get_video(cls, name: str = "", **kwargs) -> AsyncVideoProvider:
        key = (name or os.getenv("VIDEO_PROVIDER", "volcengine")).strip().lower()
        prov_cls = cls.VIDEO_PROVIDERS.get(key)
        if not prov_cls:
            raise ProviderError(f"未知 Video Provider: {key}，可选: {list(cls.VIDEO_PROVIDERS)}")
        return prov_cls(**kwargs)
