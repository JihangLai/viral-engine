# -*- coding: utf-8 -*-
"""
风格改写与分镜提示词提取阶段 (StyleRewriterStage)
优先使用 LLM 结构化 JSON 输出 ShotPrompt 列表，仅在异常时回退到正则解析。
"""
import json
import logging
import re
from typing import List, Optional

from src.domain.models import AnalysisResult, ShotPrompt
from src.pipeline.prompts import Prompts
from src.providers.base import LLMProvider, VisionProvider, parse_json_lenient, strip_json_block

logger = logging.getLogger(__name__)


class StyleRewriterStage:
    def __init__(self, llm: LLMProvider, vision: Optional[VisionProvider] = None):
        self.llm = llm
        self.vision = vision

    def extract_visual_dna(self, image_bytes: bytes, mime_type: str = "image/jpeg") -> str:
        if not self.vision:
            raise RuntimeError("提取参考图视觉基因需要配置 VisionProvider")
        return self.vision.analyze_image(
            image_bytes=image_bytes,
            user_prompt=Prompts.VISUAL_DNA["user"],
            system_prompt=Prompts.VISUAL_DNA["system"],
            mime_type=mime_type,
        )

    def generate_rewrite_script(self, analysis: AnalysisResult, visual_dna: str) -> str:
        storyboard = analysis.director_output or analysis.plot_record or "无分镜记录"
        user_prompt = Prompts.STYLE_REWRITE["user"].format(
            script_analysis_result=analysis.script_analysis,
            director_storyboard=storyboard,
            image_description=visual_dna,
        )
        return self.llm.chat(Prompts.STYLE_REWRITE["system"], user_prompt, temperature=0.5)

    def extract_structured_shots(self, rewrite_script: str, visual_dna: str = "") -> List[ShotPrompt]:
        """优先调用 LLM JSON 模式输出强类型 ShotPrompt 列表，失败时降级正则解析。"""
        constraint = self._build_visual_constraint(visual_dna)
        user_prompt = Prompts.SHOT_PROMPTS_JSON["user"].format(
            visual_constraint=constraint,
            rewrite_script=rewrite_script,
        )
        try:
            raw = self.llm.chat(
                Prompts.SHOT_PROMPTS_JSON["system"],
                user_prompt,
                temperature=0.3,
                json_mode=True,
            )
            data = parse_json_lenient(raw)
            items = data.get("shots", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
            shots: List[ShotPrompt] = []
            for idx, item in enumerate(items, start=1):
                if not isinstance(item, dict):
                    continue
                v_prompt = str(item.get("visual_prompt") or item.get("prompt") or item.get("description") or "").strip()
                if not v_prompt:
                    continue
                shots.append(
                    ShotPrompt(
                        shot_id=int(item.get("shot_id") or item.get("id") or idx),
                        title=str(item.get("title") or f"镜头 {idx}"),
                        time_range=str(item.get("time_range") or ""),
                        visual_prompt=v_prompt,
                        video_prompt=str(item.get("video_prompt") or v_prompt),
                        narration=str(item.get("narration") or ""),
                        camera=str(item.get("camera") or ""),
                    )
                )
            if shots:
                return shots
        except Exception as e:
            logger.warning("Structured shot JSON extraction failed, falling back to regex: %s", e)

        return self.parse_shots_fallback(rewrite_script)

    @staticmethod
    def _build_visual_constraint(visual_dna: str) -> str:
        if not visual_dna or not visual_dna.strip():
            return ""
        try:
            dna = json.loads(strip_json_block(visual_dna))
            report = dna.get("visual_dna_report", {})
            dims = report.get("analysis_dimensions", {})
            core = dims.get("core_subject_features", {}).get("attributes", {})
            light = dims.get("lighting_texture", {}).get("attributes", {})
            if core or light:
                return (
                    f"【绝对视觉约束】\n"
                    f"1. 主体外观: {core.get('appearance_shape', 'N/A')}\n"
                    f"2. 材质与颜色: {core.get('clothing_material', 'N/A')}\n"
                    f"3. 固定特征: {core.get('invariant_traits', 'N/A')}\n"
                    f"4. 光影质感: {light.get('material_attributes', 'N/A')}\n"
                )
        except Exception:
            pass
        return f"【强制视觉约束】\n{visual_dna.strip()[:1200]}\n"

    @staticmethod
    def parse_shots_fallback(rewrite_text: str) -> List[ShotPrompt]:
        """正则降级解析器，确保上游文本不规范时依然能抽出分镜提示词。"""
        shots: List[ShotPrompt] = []
        scene_pat = re.compile(r"(镜头|SC|Scene|第)\s*[-_]?\s*(\d+)", re.IGNORECASE)
        prompt_pat = re.compile(r"(?:\*\*)?(提示词|Prompt|画面|Visual|Image)(?:\*\*)?[：:]\s*(.*)", re.IGNORECASE)

        cur_id: Optional[int] = None
        cur_prompt: List[str] = []
        counter = 0

        for line in (rewrite_text or "").splitlines():
            line = line.strip()
            if not line:
                continue
            m_scene = scene_pat.search(line)
            if m_scene:
                if cur_prompt:
                    counter += 1
                    sid = cur_id or counter
                    p_str = " ".join(cur_prompt).strip()
                    shots.append(ShotPrompt(shot_id=sid, title=f"镜头 {sid}", visual_prompt=p_str, video_prompt=p_str))
                    cur_prompt = []
                try:
                    cur_id = int(m_scene.group(2))
                except ValueError:
                    cur_id = None

            m_prompt = prompt_pat.search(line)
            if m_prompt:
                txt = m_prompt.group(2).strip()
                if txt:
                    cur_prompt.append(txt)

        if cur_prompt:
            counter += 1
            sid = cur_id or counter
            p_str = " ".join(cur_prompt).strip()
            shots.append(ShotPrompt(shot_id=sid, title=f"镜头 {sid}", visual_prompt=p_str, video_prompt=p_str))

        return shots
