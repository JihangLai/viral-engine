# -*- coding: utf-8 -*-
"""
模块二：基于 LangGraph StateGraph 的首帧视觉自检与反思闭环子图 (Vision Critic & Reflection Graph)

状态图拓扑：
    START
      ↓
    generate_image      （调用 Gemini / OpenAI 兼容生图器生成本轮首帧图）
      ├─ 未开启自检或无原片参考帧 ──→ finalize_selection
      └─ 开启视觉自检 ─────────────→ critique_image（双图并排送多模态 Critic 评分与诊断）
                                        ├─ 达标 / 达反思上限 / 质检降级 ──→ finalize_selection
                                        └─ 未达标且有修订词 ──────────────→ prepare_retry ──→ generate_image
      ↓
    finalize_selection  （Best-of-N 择优锁定最高分定稿图 + 旁路持久化 .critic.json）
      ↓
     END
"""
import base64
import json
import mimetypes
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from src.agent.graph_state import (
    GraphNodeTrace,
    ImageCritique,
    ImageReflectRound,
    extract_json_object,
)
from src.sources.gemini_image import GeminiImageGenerator


class ImageCriticGraphState(TypedDict, total=False):
    active_prompt: str
    active_per_second: str
    global_anchors: str
    extra_note: str
    film_id: str
    shot_index: int
    aspect_ratio: str
    reference_frame_path: str
    reference_frame_url: str
    enable_critic: bool
    max_reflect_rounds: int
    pass_threshold: float
    current_round: int
    rounds: List[ImageReflectRound]
    last_critique: Optional[ImageCritique]
    best_round: Optional[ImageReflectRound]
    critic_summary: Dict[str, Any]
    final_result: Dict[str, Any]
    node_traces: List[GraphNodeTrace]


_CRITIC_SCHEMA_EXAMPLE = """{
  "composition_score": 7.0,
  "subject_score": 8.0,
  "lighting_color_score": 6.5,
  "camera_aspect_score": 8.5,
  "defects": [
    "生成图中人物占画幅宽度约 55%，比原片（约 25%）明显偏大",
    "原片是阴天偏冷漫射光，生成图误加了暖橘色夕阳逆光"
  ],
  "suggestion": "拉远景别让主体保持在左三分线约占画幅 25%，并将光线改回阴天冷灰自然漫射光。",
  "revised_t2i_en": "Handheld smartphone wide-angle realistic shot ...",
  "revised_t2i_zh": "手机广角写实镜头 ..."
}"""


def _encode_image_data_url(image_path: str) -> str:
    path = Path(image_path)
    mime, _ = mimetypes.guess_type(str(path))
    if not mime or not mime.startswith("image/"):
        mime = "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _build_critic_prompt(
    *,
    prompt_used: str,
    aspect_ratio: str,
    pass_threshold: float,
    round_no: int,
) -> str:
    norm_ar = (aspect_ratio or "9:16").strip()
    return (
        "你是一位严苛的电影摄影指导（DP）兼 AI 视觉一致性评审专家（Vision Critic Agent）。\n"
        f"当前正在评审第 {round_no} 轮首帧生成图：\n"
        "- **图 1** 是原片该镜头的真实抽帧参考图（基准真值）；\n"
        "- **图 2** 是根据下方提示词刚生成的 AI 首帧参考图。\n\n"
        "请严格对比【图 1 原片真值】与【图 2 生成图】，仅输出**单个合法 JSON 对象**（严禁附加任何解释文字），按 1~10 分客观打分：\n"
        "1. `composition_score`（构图与主体占比）：地平线高度、主体九宫格方位、主体占画幅百分比与景别是否吻合图 1；\n"
        "2. `subject_score`（核心主体还原度）：核心人物/物体外形、服装、材质与细节是否贴近图 1；\n"
        "3. `lighting_color_score`（光影与色板一致度）：主光源方向、明暗反差与整体冷暖色调是否忠实还原图 1；\n"
        "4. `camera_aspect_score`（拍摄载体与画幅质感）：手机写实 vs 电影质感、景深范围与画面比例是否与图 1 一致。\n\n"
        f"若任一维度明显跑偏（或四维加权低于 {pass_threshold:.1f} 分），请给出具体简明的中文 `defects` 偏差列表（最多 4 条），"
        "并产出一份**针对性修正后的纯正向首帧提示词** `revised_t2i_en` 与 `revised_t2i_zh`：\n"
        "- 严禁使用任何否定词（如 no text / no warm light / 无暖光 / 无字幕）；\n"
        "- 直接用精确正向摄影描述纠偏（如明确调整景别、占比%、真实光色与主体材质）；\n"
        f"- 保持画幅设定为 `{norm_ar}`（无需额外解释）。\n\n"
        f"【本轮使用的首帧生图提示词】\n{prompt_used}\n\n"
        f"【严格 JSON 输出示例（键名必须完全一致）】\n{_CRITIC_SCHEMA_EXAMPLE}"
    )


def save_critic_sidecar(image_file_path: str, critic_summary: Dict[str, Any]) -> str:
    """将视觉质检摘要写入同名旁路 .critic.json 文件，便于刷新页面与历史报告无损还原。"""
    if not image_file_path or not critic_summary:
        return ""
    sidecar = Path(image_file_path).with_suffix(".critic.json")
    try:
        sidecar.write_text(json.dumps(critic_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(sidecar)
    except Exception:
        return ""


def load_critic_sidecar(image_file_path: Path) -> Optional[Dict[str, Any]]:
    """读取首帧图对应的旁路质检元数据（若无则返回 None，完全兼容历史旧图）。"""
    sidecar = image_file_path.with_suffix(".critic.json")
    if not sidecar.is_file():
        return None
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def run_image_critic_graph(
    *,
    generator: GeminiImageGenerator,
    critic_llm: Optional[BaseChatModel],
    prompt: str = "",
    per_second: str = "",
    global_anchors: str = "",
    extra_note: str = "",
    film_id: str = "",
    shot_index: int = 1,
    reference_frame_path: str = "",
    reference_frame_url: str = "",
    enable_critic: bool = True,
    max_reflect_rounds: int = 1,
    pass_threshold: float = 7.5,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """执行首帧生图 + Vision Critic 反思重绘状态机，返回兼容旧格式的最终结果与完整质检轨迹。"""
    clamped_reflect = max(0, min(2, int(max_reflect_rounds)))
    clamped_threshold = max(5.0, min(9.5, float(pass_threshold)))
    has_valid_ref = bool(reference_frame_path and os.path.isfile(reference_frame_path))
    critic_active = bool(enable_critic and has_valid_ref and critic_llm is not None)

    def _notify(msg: str) -> None:
        if progress_callback is not None:
            try:
                progress_callback(msg)
            except Exception:
                pass

    def node_generate_image(state: ImageCriticGraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        round_no = int(state.get("current_round") or 0) + 1
        if round_no == 1:
            _notify(f"正在生成第 {shot_index} 镜首帧参考图（第 1 轮）...")
        else:
            _notify(f"视觉一致度未达阈值，正在按修订提示词重绘第 {round_no} 轮首帧图...")

        active_prompt = (state.get("active_prompt") or "").strip()
        active_per_second = (state.get("active_per_second") or "").strip() if round_no == 1 else ""
        gen_res = generator.generate(
            prompt=active_prompt,
            per_second=active_per_second,
            global_anchors=state.get("global_anchors") or "",
            extra_note=state.get("extra_note") or "",
            film_id=state.get("film_id") or "",
            shot_index=int(state.get("shot_index") or 1),
        )
        file_name = str(gen_res.get("file_name") or "")
        image_url = f"/generated-images/{file_name}" if file_name else ""
        round_item = ImageReflectRound(
            round=round_no,
            prompt_used=str(gen_res.get("prompt_used") or active_prompt or active_per_second),
            file_name=file_name,
            file_path=str(gen_res.get("file_path") or ""),
            image_url=image_url,
            size_bytes=int(gen_res.get("size_bytes") or 0),
            created_at=str(gen_res.get("created_at") or ""),
            provider=str(gen_res.get("provider") or generator.active_provider),
            model=str(gen_res.get("model") or generator.active_model),
            aspect_ratio=str(gen_res.get("aspect_ratio") or generator.aspect_ratio),
            image_size=str(gen_res.get("image_size") or generator.image_size),
        )

        rounds = list(state.get("rounds") or [])
        rounds.append(round_item)
        traces = list(state.get("node_traces") or [])
        traces.append(
            GraphNodeTrace(
                node="generate_image",
                status="retry" if round_no > 1 else "ok",
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
                detail=f"第 {round_no} 轮首帧图落盘：{file_name}（{round(round_item.size_bytes / 1024, 1)} KB）",
            )
        )
        return {
            "current_round": round_no,
            "rounds": rounds,
            "aspect_ratio": round_item.aspect_ratio,
            "node_traces": traces,
        }

    def route_after_generate(state: ImageCriticGraphState) -> str:
        if state.get("enable_critic") and critic_active:
            return "critique"
        return "finalize"

    def node_critique_image(state: ImageCriticGraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        rounds = list(state.get("rounds") or [])
        latest = rounds[-1]
        round_no = latest.round
        _notify(f"Vision Critic 正在对比原片帧与第 {round_no} 轮生成图做四维质检...")

        critique_obj: Optional[ImageCritique] = None
        critic_error = ""
        try:
            ref_data_url = _encode_image_data_url(state["reference_frame_path"])
            gen_data_url = _encode_image_data_url(latest.file_path)
            critic_text = _build_critic_prompt(
                prompt_used=latest.prompt_used,
                aspect_ratio=state.get("aspect_ratio") or generator.aspect_ratio,
                pass_threshold=clamped_threshold,
                round_no=round_no,
            )
            content_blocks = [
                {"type": "text", "text": critic_text},
                {"type": "image_url", "image_url": {"url": ref_data_url}},
                {"type": "image_url", "image_url": {"url": gen_data_url}},
            ]
            assert critic_llm is not None
            resp = critic_llm.invoke([HumanMessage(content=content_blocks)])
            raw_text = str(getattr(resp, "content", "") or "").strip()
            parsed = extract_json_object(raw_text)
            critique_obj = ImageCritique.model_validate(parsed)
            # 由程序按统一权重计算综合分与达标态，避免大模型算术误差
            weighted = critique_obj.compute_weighted_score()
            critique_obj.overall_score = weighted
            critique_obj.passed = weighted >= clamped_threshold
        except Exception as exc:  # noqa: BLE001
            critic_error = f"视觉质检降级跳过（已保留首帧图）：{exc}"

        latest.critique = critique_obj
        latest.critic_error = critic_error
        rounds[-1] = latest

        traces = list(state.get("node_traces") or [])
        if critique_obj is not None:
            traces.append(
                GraphNodeTrace(
                    node="critique_image",
                    status="ok" if critique_obj.passed else "warn",
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                    detail=(
                        f"第 {round_no} 轮综合评分 {critique_obj.overall_score:.1f}/10"
                        f"（构图 {critique_obj.composition_score:.1f} / 主体 {critique_obj.subject_score:.1f}"
                        f" / 光色 {critique_obj.lighting_color_score:.1f} / 质感 {critique_obj.camera_aspect_score:.1f}）"
                        + (" · 达标通过" if critique_obj.passed else f" · 低于阈值 {clamped_threshold:.1f}")
                    ),
                )
            )
        else:
            traces.append(
                GraphNodeTrace(
                    node="critique_image",
                    status="warn",
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                    detail=critic_error[:160],
                )
            )

        return {
            "rounds": rounds,
            "last_critique": critique_obj,
            "node_traces": traces,
        }

    def route_after_critique(state: ImageCriticGraphState) -> str:
        critique = state.get("last_critique")
        round_no = int(state.get("current_round") or 1)
        max_rounds_total = 1 + int(state.get("max_reflect_rounds") or 0)
        if critique is None or critique.passed:
            return "finalize"
        if round_no >= max_rounds_total:
            return "finalize"
        if not (critique.revised_t2i_en.strip() or critique.revised_t2i_zh.strip()):
            return "finalize"
        return "retry"

    def node_prepare_retry(state: ImageCriticGraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        critique = state.get("last_critique")
        next_prompt = ""
        if critique is not None:
            next_prompt = (critique.revised_t2i_en or critique.revised_t2i_zh).strip()
        traces = list(state.get("node_traces") or [])
        traces.append(
            GraphNodeTrace(
                node="prepare_retry",
                status="retry",
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
                detail=f"反思修订提示词准备重绘：{critique.suggestion[:100] if critique else ''}",
            )
        )
        return {
            "active_prompt": next_prompt or state.get("active_prompt") or "",
            "node_traces": traces,
        }

    def node_finalize_selection(state: ImageCriticGraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        rounds = list(state.get("rounds") or [])
        if not rounds:
            raise RuntimeError("生图状态机未产出任何有效图片。")

        # Best-of-N 择优锁定：保证反思重绘结果单调不退化，分数相同时优先更靠后的优化轮次
        scored_rounds = [r for r in rounds if r.critique is not None]
        if scored_rounds:
            best = max(scored_rounds, key=lambda r: (r.critique.overall_score if r.critique else -1.0, r.round))
        else:
            best = rounds[-1]

        first_score = rounds[0].critique.overall_score if rounds[0].critique is not None else None
        best_score = best.critique.overall_score if best.critique is not None else None
        improved_delta = (
            round(best_score - first_score, 2)
            if (first_score is not None and best_score is not None and len(rounds) > 1)
            else 0.0
        )

        # 挑选最终可供前端一键回填的修订提示词（优先高分轮次所用的提示词或最新缺陷修订词）
        recommended_t2i_en = ""
        recommended_t2i_zh = ""
        if best.round > 1:
            recommended_t2i_en = best.prompt_used
            prev_crit = rounds[best.round - 2].critique
            if prev_crit and prev_crit.revised_t2i_zh.strip():
                recommended_t2i_zh = prev_crit.revised_t2i_zh.strip()
        elif best.critique is not None:
            recommended_t2i_en = best.critique.revised_t2i_en.strip()
            recommended_t2i_zh = best.critique.revised_t2i_zh.strip()

        traces = list(state.get("node_traces") or [])
        skip_reason = ""
        if not enable_critic:
            skip_reason = "用户已关闭视觉自检"
        elif not has_valid_ref:
            skip_reason = "未找到对应原片抽帧图，跳过双图对比"
        elif critic_llm is None:
            skip_reason = "未配置多模态视觉质检模型"

        traces.append(
            GraphNodeTrace(
                node="finalize_selection",
                status="ok",
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
                detail=(
                    f"择优锁定第 {best.round}/{len(rounds)} 轮（综合分 {best_score:.1f}/10）"
                    if best_score is not None
                    else (f"单轮直出完成（{skip_reason}）" if skip_reason else "首帧图定稿完成")
                ),
            )
        )

        critic_summary: Dict[str, Any] = {
            "enabled": critic_active,
            "skip_reason": skip_reason,
            "threshold": clamped_threshold,
            "total_rounds": len(rounds),
            "reflected_rounds": max(0, len(rounds) - 1),
            "best_round": best.round,
            "passed": bool(best.critique.passed) if best.critique is not None else None,
            "final_score": best_score,
            "first_score": first_score,
            "improved_delta": improved_delta,
            "reference_frame_url": state.get("reference_frame_url") or "",
            "recommended_t2i_en": recommended_t2i_en,
            "recommended_t2i_zh": recommended_t2i_zh,
            "rounds": [r.model_dump() for r in rounds],
            "graph_trace": [t.model_dump() for t in traces],
        }
        save_critic_sidecar(best.file_path, critic_summary)

        final_result: Dict[str, Any] = {
            "ok": True,
            "provider": best.provider,
            "model": best.model,
            "aspect_ratio": best.aspect_ratio,
            "image_size": best.image_size,
            "file_name": best.file_name,
            "file_path": best.file_path,
            "image_url": best.image_url,
            "size_bytes": best.size_bytes,
            "prompt_used": best.prompt_used,
            "created_at": best.created_at,
            "critic": critic_summary,
        }
        return {
            "best_round": best,
            "critic_summary": critic_summary,
            "final_result": final_result,
            "node_traces": traces,
        }

    graph = StateGraph(ImageCriticGraphState)
    graph.add_node("generate_image", node_generate_image)
    graph.add_node("critique_image", node_critique_image)
    graph.add_node("prepare_retry", node_prepare_retry)
    graph.add_node("finalize_selection", node_finalize_selection)

    graph.add_edge(START, "generate_image")
    graph.add_conditional_edges(
        "generate_image",
        route_after_generate,
        {"critique": "critique_image", "finalize": "finalize_selection"},
    )
    graph.add_conditional_edges(
        "critique_image",
        route_after_critique,
        {"retry": "prepare_retry", "finalize": "finalize_selection"},
    )
    graph.add_edge("prepare_retry", "generate_image")
    graph.add_edge("finalize_selection", END)

    app = graph.compile()
    final_state = app.invoke(
        {
            "active_prompt": (prompt or "").strip(),
            "active_per_second": (per_second or "").strip(),
            "global_anchors": (global_anchors or "").strip(),
            "extra_note": (extra_note or "").strip(),
            "film_id": (film_id or "").strip(),
            "shot_index": max(1, int(shot_index or 1)),
            "aspect_ratio": generator.aspect_ratio,
            "reference_frame_path": reference_frame_path if has_valid_ref else "",
            "reference_frame_url": reference_frame_url or "",
            "enable_critic": critic_active,
            "max_reflect_rounds": clamped_reflect,
            "pass_threshold": clamped_threshold,
            "current_round": 0,
            "rounds": [],
            "node_traces": [],
        }
    )
    return final_state["final_result"]
