# -*- coding: utf-8 -*-
"""
LangGraph 状态机共享契约与校验层 (Graph State & Structured Schemas)

集中定义：
1. 模块一（拆解状态机）的强类型分镜脚本模型（GlobalBible / ShotBeat / ShotPlan / BreakdownScript）、
   兼容多模型网关的 JSON 提取器、编导级规则质检器与确定性渲染函数；
2. 模块二（首帧视觉自检反思子图）的强类型四维视觉质检契约（ImageCritique / ImageReflectRound）；
3. 节点级执行轨迹（GraphNodeTrace），用于前后端可观测性与历史报告持久化。
"""
import json
import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


# 扩散模型容易产生反向渲染的禁用否定词与表格噪声特征
_FORBIDDEN_NEGATIVE_PATTERNS = [
    (re.compile(r"(?:^|[\s,，。;；])(?:no\s+text|no\s+watermark|no\s+people|no\s+subtitles|without\s+text)", re.I), "英文否定词（如 no text/no people）"),
    (re.compile(r"无字幕|无暖光|无硬影|无新增元素|光线无变化|无明显变化"), "中文否定词或流水账废话（如无字幕/光线无变化）"),
]
_FORBIDDEN_TABLE_NOISE_RE = re.compile(r"(?:主体与画面|动作与动态|运镜与景别|光影/字幕/节奏)\s*[：:]")
_AR_TAIL_RE = re.compile(r"--ar\s+(\d+\s*:\s*\d+)\s*$", re.I)
_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", re.I)


class GraphNodeTrace(BaseModel):
    """记录 LangGraph 单个节点的执行状态与耗时，提供可观测性。"""

    node: str
    status: str = "ok"  # ok | warn | retry | skipped | error
    elapsed_ms: int = 0
    detail: str = ""


class ShotBeat(BaseModel):
    """单个镜头内的一个连续运镜节拍段（通常 2~5 秒）。"""

    time_range: str = Field(default="", description="节拍时间段，例如 00:00 - 00:03")
    stage: str = Field(default="", description="节拍标签，例如 起幅与主运镜 / 中后段与落幅")
    description: str = Field(default="", description="流畅纯正向导演自然语言描述")


class ShotPlan(BaseModel):
    """单个镜头的强类型编导级拆解产物。"""

    shot_id: int = Field(..., ge=1)
    time_range: str = Field(default="")
    duration_sec: float = Field(default=0.0, ge=0.0)
    tone_summary: str = Field(default="", description="一句话锁定真实拍摄载体、主光源色板与整体运动节奏")
    beats: List[ShotBeat] = Field(default_factory=list)
    t2i_en: str = Field(default="", description="纯英文正向静态首帧生图提示词（末尾含 --ar <真实画幅>）")
    t2i_zh: str = Field(default="", description="与英文对应的纯中文正向静态首帧生图提示词")
    best_frame_index: int = Field(default=0, ge=0, description="该镜头最清晰代表性原片帧的 0-based 序号")

    def render_per_second_text(self) -> str:
        """渲染给前端导演运镜时间轴编辑框与视频生成模型的纯正向导演脚本。"""
        lines: List[str] = []
        if self.tone_summary.strip():
            lines.append(f"【全镜基调】{self.tone_summary.strip()}")
        for beat in self.beats:
            tr = beat.time_range.strip()
            stage = beat.stage.strip()
            desc = beat.description.strip()
            if not desc:
                continue
            head = f"`{tr}`" if tr else ""
            if stage:
                head = f"{head}（{stage}）" if head else f"（{stage}）"
            lines.append(f"- {head}：{desc}" if head else f"- {desc}")
        return "\n".join(lines).strip()

    def to_card_dict(self) -> Dict[str, Any]:
        """转换为前端提示词卡片直接使用的数据结构（兼容历史字段）。"""
        dur_str = f"（{self.duration_sec:.1f}s）" if self.duration_sec > 0 else ""
        title = f"镜头 {self.shot_id:02d} | `{self.time_range}`{dur_str}".strip()
        t2i_en = self.t2i_en.strip()
        return {
            "shot_id": self.shot_id,
            "title": title,
            "time_range": self.time_range,
            "duration_sec": self.duration_sec,
            "best_frame_index": self.best_frame_index,
            "per_second": self.render_per_second_text(),
            "t2i_en": t2i_en,
            "t2i_en_no_ar": re.sub(r"\s*--ar\s+\S+\s*$", "", t2i_en, flags=re.I).strip(),
            "t2i_zh": self.t2i_zh.strip(),
        }


class GlobalBible(BaseModel):
    """全片概览与跨镜头全局一致性锚点。"""

    video_info: str = Field(default="", description="总时长 | 镜头总数 | 平均单镜时长 | 画面比例 | 拍摄载体与核心节奏")
    visual_style: str = Field(default="", description="核心视觉流派、真实拍摄载体、主光源色板与反差特征")
    character_anchor: str = Field(default="", description="固定主角锚点（无固定主角时说明场景核心主体）")
    environment_anchor: str = Field(default="", description="固定场景锚点")
    aspect_ratio: str = Field(default="9:16", description="锁定原片真实画幅，如 9:16 / 16:9")


class BreakdownScript(BaseModel):
    """模块一拆解状态机的最终强类型结构化产出。"""

    global_bible: GlobalBible
    shots: List[ShotPlan] = Field(default_factory=list)

    def to_global_anchors_text(self) -> str:
        gb = self.global_bible
        parts = [
            f"- 视频基础信息：{gb.video_info}" if gb.video_info.strip() else "",
            f"- 核心视觉流派与影调：{gb.visual_style}" if gb.visual_style.strip() else "",
            f"- 固定主角锚点：{gb.character_anchor}" if gb.character_anchor.strip() else "",
            f"- 固定场景锚点：{gb.environment_anchor}" if gb.environment_anchor.strip() else "",
        ]
        return "\n".join(p for p in parts if p).strip()

    def to_shot_cards(self) -> List[Dict[str, Any]]:
        return [shot.to_card_dict() for shot in self.shots]

    def to_markdown(self) -> str:
        """确定性渲染为完全兼容现有规范的拉片报告 Markdown。"""
        gb = self.global_bible
        lines: List[str] = [
            "## 一、全片概览与全局一致性锚点（Global Consistency Bible）",
            f"- **视频基础信息**：{gb.video_info.strip() or f'画面比例 {gb.aspect_ratio}'}",
            f"- **核心视觉流派与影调**：{gb.visual_style.strip() or '写实自然影调'}",
            f"- **固定主角锚点（Character Anchor，后续镜头强制复用）**：`{gb.character_anchor.strip() or '无固定单人主角，以核心场景主体为锚点'}`",
            f"- **固定场景锚点（Environment Anchor，如适用）**：`{gb.environment_anchor.strip() or '以实拍核心环境为准'}`",
            "",
            "## 二、逐镜头拆解（Shot-by-Shot Breakdown）",
            "",
        ]
        for shot in self.shots:
            dur_part = f"（{shot.duration_sec:.1f}s）" if shot.duration_sec > 0 else ""
            lines.append(f"### 镜头 {shot.shot_id:02d} | `{shot.time_range}`{dur_part}")
            lines.append("- **逐秒拆解时间轴（Per-Second Breakdown）**：")
            per_sec = shot.render_per_second_text()
            for row in (per_sec.splitlines() or ["【全镜基调】画面平稳推进。"]):
                lines.append(f"  {row}")
            lines.append("- **首帧生图提示词（T2I - 英文）**：")
            lines.append(f"  {shot.t2i_en.strip()}")
            lines.append("- **首帧生图提示词（T2I - 中文）**：")
            lines.append(f"  {shot.t2i_zh.strip()}")
            lines.append("")
        return "\n".join(lines).strip()


class ImageCritique(BaseModel):
    """模块二多模态视觉质检智能体（Vision Critic）的四维评估契约。"""

    composition_score: float = Field(..., ge=1.0, le=10.0, description="构图几何与核心主体占画幅比例一致度")
    subject_score: float = Field(..., ge=1.0, le=10.0, description="核心主体外观、形态与材质细节还原度")
    lighting_color_score: float = Field(..., ge=1.0, le=10.0, description="主光源方向、阴影反差与整体色板一致度")
    camera_aspect_score: float = Field(..., ge=1.0, le=10.0, description="真实拍摄载体质感、焦段景深与画幅吻合度")
    overall_score: float = Field(default=0.0, ge=0.0, le=10.0, description="四维综合得分（1~10）")
    passed: bool = Field(default=False, description="是否达到通过阈值")
    defects: List[str] = Field(default_factory=list, description="与原片帧相比的具体偏差列表（最多 4 条）")
    suggestion: str = Field(default="", description="一句话总结改进要点")
    revised_t2i_en: str = Field(default="", description="针对上述偏差修订后的纯正向英文 T2I 提示词")
    revised_t2i_zh: str = Field(default="", description="对应修订后的中文 T2I 提示词")

    @field_validator("defects", mode="before")
    @classmethod
    def _normalize_defects(cls, value: Any) -> List[str]:
        if isinstance(value, str):
            text = value.strip()
            return [text] if text else []
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()][:5]
        return []

    def compute_weighted_score(self) -> float:
        avg = (
            self.composition_score * 0.30
            + self.subject_score * 0.30
            + self.lighting_color_score * 0.25
            + self.camera_aspect_score * 0.15
        )
        return round(avg, 2)


class ImageReflectRound(BaseModel):
    """记录单轮首帧生图与 Vision Critic 质检的完整快照。"""

    round: int = Field(..., ge=1)
    prompt_used: str = ""
    file_name: str = ""
    file_path: str = ""
    image_url: str = ""
    size_bytes: int = 0
    created_at: str = ""
    provider: str = ""
    model: str = ""
    aspect_ratio: str = ""
    image_size: str = ""
    critique: Optional[ImageCritique] = None
    critic_error: str = ""


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """从各类 OpenAI 兼容模型（含推理标签与 Markdown 代码块）输出中稳健提取顶层 JSON 对象。"""
    text = _THINK_TAG_RE.sub("", (raw_text or "")).strip()
    if not text:
        raise ValueError("模型返回为空，无法解析 JSON。")

    # 优先尝试提取 ```json ... ``` 代码块
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.I)
    candidates = [fence.group(1).strip()] if fence else []
    candidates.append(text)

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        # 通过括号配对扫描首个完整顶层 JSON 对象，容忍首尾自然语言说明
        start = cand.find("{")
        if start < 0:
            continue
        depth = 0
        in_str = False
        escaped = False
        for i in range(start, len(cand)):
            ch = cand[i]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        snippet = cand[start : i + 1]
                        try:
                            obj = json.loads(snippet)
                            if isinstance(obj, dict):
                                return obj
                        except json.JSONDecodeError:
                            break
    raise ValueError(f"无法从模型输出中提取有效 JSON 对象（前 220 字：{text[:220]}）")


def _normalize_ar_tail(text: str, expected_ar: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return cleaned
    cleaned = re.sub(r"\s*--ar\s+\S+\s*$", "", cleaned, flags=re.I).strip()
    return f"{cleaned} --ar {expected_ar}"


def validate_breakdown_rules(
    script: BreakdownScript,
    expected_ar: str,
    expected_shot_ids: List[int],
) -> List[str]:
    """对结构化拆解脚本执行编导级硬规则校验，返回违规说明列表（空列表代表全部通过）。"""
    errors: List[str] = []
    norm_ar = (expected_ar or "9:16").strip()

    if not script.shots:
        errors.append("shots 列表为空，缺少逐镜头拆解结果。")
        return errors

    actual_ids = [s.shot_id for s in script.shots]
    missing_ids = [sid for sid in expected_shot_ids if sid not in actual_ids]
    if missing_ids:
        errors.append(f"缺少镜头编号：{missing_ids}（预期全部镜头 {expected_shot_ids}）。")

    for shot in script.shots:
        sid = shot.shot_id
        if not shot.beats:
            errors.append(f"镜头 {sid:02d} 缺少导演运镜节拍（beats 不能为空）。")
        if not shot.t2i_en.strip():
            errors.append(f"镜头 {sid:02d} 缺少英文首帧生图提示词（t2i_en）。")
        else:
            ar_match = _AR_TAIL_RE.search(shot.t2i_en.strip())
            if not ar_match:
                errors.append(f"镜头 {sid:02d} 的 t2i_en 末尾缺少真实画幅参数 `--ar {norm_ar}`。")
            elif ar_match.group(1).replace(" ", "") != norm_ar:
                errors.append(
                    f"镜头 {sid:02d} 的 t2i_en 画幅 `{ar_match.group(1)}` 与原片实测画幅 `{norm_ar}` 不一致。"
                )

        if not shot.t2i_zh.strip():
            errors.append(f"镜头 {sid:02d} 缺少中文首帧生图提示词（t2i_zh）。")

        combined_text = "\n".join(
            [shot.tone_summary, shot.t2i_en, shot.t2i_zh] + [b.description for b in shot.beats]
        )
        if _FORBIDDEN_TABLE_NOISE_RE.search(combined_text) or " | " in shot.render_per_second_text():
            errors.append(f"镜头 {sid:02d} 含有表格字段名或竖线分隔符 `|` 噪声，请改为流畅导演自然语言。")
        for pat, desc in _FORBIDDEN_NEGATIVE_PATTERNS:
            if pat.search(combined_text):
                errors.append(f"镜头 {sid:02d} 违规包含{desc}，请改为纯正向视觉陈述。")
                break

    return errors


def sanitize_breakdown_script(
    script: BreakdownScript,
    expected_ar: str,
    shot_meta_by_id: Dict[int, Dict[str, Any]],
) -> BreakdownScript:
    """在校验修复达到上限后做确定性安全兜底归一化，保证画幅参数与原帧索引始终合法。"""
    norm_ar = (expected_ar or "9:16").strip()
    script.global_bible.aspect_ratio = norm_ar
    for shot in script.shots:
        meta = shot_meta_by_id.get(shot.shot_id) or {}
        if not shot.time_range and meta.get("time_range"):
            shot.time_range = str(meta["time_range"])
        if shot.duration_sec <= 0 and meta.get("duration_sec"):
            shot.duration_sec = float(meta["duration_sec"])
        frame_cnt = int(meta.get("frame_count") or 0)
        if frame_cnt > 0:
            shot.best_frame_index = max(0, min(shot.best_frame_index, frame_cnt - 1))
        else:
            shot.best_frame_index = 0
        if shot.t2i_en.strip():
            shot.t2i_en = _normalize_ar_tail(shot.t2i_en, norm_ar)
        if shot.t2i_zh.strip():
            shot.t2i_zh = _normalize_ar_tail(shot.t2i_zh, norm_ar)
    script.shots.sort(key=lambda s: s.shot_id)
    return script
