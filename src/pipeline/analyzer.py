# -*- coding: utf-8 -*-
"""
爆款拆解阶段 (VideoAnalyzerStage)
将视频拆解拆为细粒度可缓存步骤：剧情整理 -> 剧本拆解 -> 爆款八维 JSON -> 编导分镜。
"""
import json
import logging
from pathlib import Path
from typing import List, Optional, Tuple

from src.domain.models import VideoItem, ViralAnalysisReport
from src.pipeline.prompts import Prompts
from src.providers.base import LLMProvider, VisionProvider, parse_json_lenient

logger = logging.getLogger(__name__)


class VideoAnalyzerStage:
    def __init__(self, llm: LLMProvider, vision: Optional[VisionProvider] = None):
        self.llm = llm
        self.vision = vision

    @staticmethod
    def build_text_input(video: VideoItem) -> Tuple[str, int]:
        """构建纯文本拆解输入，优先融合抖音官方高质量文本。"""
        secs = video.duration_sec if video.duration_sec > 0 else 60
        base_meta = (
            f"【视频元数据】\n"
            f"标题：{video.title}\n"
            f"标签：{video.tags or '无标签'}\n"
            f"时长：{video.duration_str}\n"
            f"热度：{video.heat}\n"
            f"总时长（秒）：{secs}\n"
        )
        if video.high_quality_text.strip():
            return (
                f"{base_meta}\n【抖音官方提取的高质量视频文本】\n{video.high_quality_text.strip()}\n",
                secs,
            )
        return (
            f"{base_meta}\n（注：暂无逐帧视觉描述与官方口播文本，请基于上述元数据与标题关键信息进行合理推断与拆解。）\n",
            secs,
        )

    def describe_frames(self, frame_paths: List[str]) -> Tuple[List[str], str]:
        """调用视觉 Provider 逐帧分析抽取出的图片，并拼装为剧情整理输入。"""
        if not self.vision:
            raise RuntimeError("视觉拆解需要配置 VisionProvider")
        descriptions: List[str] = []
        lines: List[str] = []
        for idx, fp in enumerate(frame_paths):
            try:
                img_bytes = Path(fp).read_bytes()
                desc = self.vision.analyze_image(
                    image_bytes=img_bytes,
                    user_prompt=Prompts.FRAME_ANALYSIS["user"],
                    system_prompt=Prompts.FRAME_ANALYSIS["system"],
                    mime_type="image/jpeg",
                )
            except Exception as e:
                logger.warning("Frame visual analysis failed (%s): %s", fp, e)
                desc = f"视觉分析失败({e})"
            descriptions.append(desc)
            lines.append(
                f"时间范围：t={idx}s~t={idx + 1}s\n"
                f"画面视觉记录：\n{desc}\n"
            )
        return descriptions, "\n".join(lines)

    def run_plot_record(self, frame_analysis_text: str, total_seconds: int = 60) -> str:
        secs = total_seconds if total_seconds and total_seconds > 0 else 60
        user_prompt = Prompts.PLOT_RECORD["user"].format(
            frame_analysis_list=frame_analysis_text, total_seconds=secs
        )
        return self.llm.chat(Prompts.PLOT_RECORD["system"], user_prompt, temperature=0.6)

    def run_script_analysis(self, plot_record: str) -> str:
        user_prompt = Prompts.SCRIPT_ANALYSIS["user"].format(plot_record=plot_record)
        return self.llm.chat(Prompts.SCRIPT_ANALYSIS["system"], user_prompt, temperature=0.6)

    def run_viral_analysis(self, plot_record: str, script_analysis: str) -> Tuple[str, Optional[ViralAnalysisReport]]:
        user_prompt = Prompts.VIRAL_ANALYSIS["user"].format(
            plot_record=plot_record, script_analysis_result=script_analysis
        )
        raw = self.llm.chat(
            Prompts.VIRAL_ANALYSIS["system"], user_prompt, temperature=0.3, json_mode=True
        )
        report = self._parse_or_repair_viral_json(raw)
        if report is not None:
            return json.dumps(report.model_dump(), ensure_ascii=False, indent=2), report
        return raw, None

    def _parse_or_repair_viral_json(self, raw: str) -> Optional[ViralAnalysisReport]:
        try:
            data = parse_json_lenient(raw)
            return ViralAnalysisReport.model_validate(data)
        except Exception:
            # 尝试一次自动 JSON 修复
            try:
                repaired = self.llm.chat(
                    Prompts.JSON_REPAIR["system"],
                    Prompts.JSON_REPAIR["user"].format(broken_json_text=raw),
                    temperature=0.1,
                    json_mode=True,
                )
                data = parse_json_lenient(repaired)
                return ViralAnalysisReport.model_validate(data)
            except Exception as e:
                logger.warning("Viral analysis JSON validation failed after repair: %s", e)
                return None

    def run_director_output(self, plot_record: str, script_analysis: str, viral_analysis_json: str) -> str:
        user_prompt = Prompts.DIRECTOR_OUTPUT["user"].format(
            plot_record=plot_record,
            script_analysis_result=script_analysis,
            viral_analysis_json=viral_analysis_json,
        )
        return self.llm.chat(Prompts.DIRECTOR_OUTPUT["system"], user_prompt, temperature=0.6)
