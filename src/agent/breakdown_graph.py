# -*- coding: utf-8 -*-
"""
模块一：基于 LangGraph StateGraph 的编导级并发拆解状态机 (Breakdown Graph)

状态图拓扑：
    START
      ↓
    inspect_shots      （线程池并发多模态摄影取证，支持实时进度与中途取消）
      ↓
    synthesize_script  （输出严格遵循 BreakdownScript 契约的 JSON 分镜脚本）
      ↓
    validate_script    （Pydantic v2 校验 + 编导硬规则质检：镜头对齐/真实画幅/零否定词/零表格噪声）
      ├─ 违规且未达修复上限 ──→ synthesize_script（携精确错误清单定向修复，最多 1 轮）
      └─ 通过或达修复上限 ────→ finalize_report（确定性渲染 Markdown 与强类型前端卡片）
      ↓
     END
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph

from src.agent.graph_state import (
    BreakdownScript,
    GraphNodeTrace,
    extract_json_object,
    sanitize_breakdown_script,
    validate_breakdown_rules,
)
from src.domain.models import AgentStepTrace, VideoItem


class AnalyzeCancelledError(RuntimeError):
    """用户手动取消拆解任务时抛出，用于安全中断状态机并发看帧与汇总流程。"""


class BreakdownGraphState(TypedDict, total=False):
    shots_data: Dict[str, Any]
    video_item: Optional[VideoItem]
    focus: str
    expected_ar: str
    expected_shot_ids: List[int]
    shot_meta_by_id: Dict[int, Dict[str, Any]]
    obs_sections: List[str]
    steps: List[AgentStepTrace]
    raw_llm_output: str
    script: Optional[BreakdownScript]
    validation_errors: List[str]
    validation_warnings: List[str]
    repair_round: int
    max_repair_rounds: int
    used_fallback_markdown: bool
    final_markdown: str
    shot_cards: List[Dict[str, Any]]
    global_anchors: str
    node_traces: List[GraphNodeTrace]


_SCHEMA_EXAMPLE = """{
  "global_bible": {
    "video_info": "总时长 15.0s | 共 2 镜 | 平均 7.5s | 画面比例 9:16（720×1280） | 手机手持纪实",
    "visual_style": "写实手机广角自然影调，高空冷灰阴天漫射光配暖木色前景，全景深清晰",
    "character_anchor": "短发年轻女性，身穿米白针织开衫与深蓝牛仔裤",
    "environment_anchor": "临海公路铁道口，远景为微雾灰蓝海面",
    "aspect_ratio": "9:16"
  },
  "shots": [
    {
      "shot_id": 1,
      "time_range": "00:00.0 - 00:05.0",
      "duration_sec": 5.0,
      "best_frame_index": 0,
      "tone_summary": "9:16 手机稳定器写实广角，阴天漫射柔和日光，镜头匀速平稳右摇。",
      "beats": [
        {
          "time_range": "00:00 - 00:03",
          "stage": "起幅与主运镜",
          "description": "中远景起幅，人物位于画面左三分线占宽约 22%，相机匀速向右横摇，背景海岸线向左平缓掠过，发丝随海风轻拂。"
        },
        {
          "time_range": "00:03 - 00:05",
          "stage": "中后段与落幅",
          "description": "相机横摇渐缓，人物转向镜头右侧微笑定格，画面右侧远景电车驶入构图收尾。"
        }
      ],
      "t2i_en": "Handheld smartphone wide-angle realistic shot at eye level, vertical 9:16 composition, horizon along the lower third, a young East Asian woman in a cream knit cardigan positioned on the left third occupying about 22 percent of frame width, coastal railing in the foreground, misty blue sea and distant railway crossing in the background, soft overcast daylight with balanced natural contrast and deep focus --ar 9:16",
      "t2i_zh": "平视手机广角写实镜头，9:16 竖屏构图，地平线位于下三分线，身穿米白针织开衫的年轻东亚女性位于画面左三分线约占画幅宽度 22%，前景为海岸护栏，中景与远景为薄雾蓝海与铁道口，柔和阴天漫射日光，自然真实反差与全景深清晰 --ar 9:16"
    }
  ]
}"""


def _build_synthesis_prompt(
    state: BreakdownGraphState,
    is_repair: bool = False,
) -> str:
    shots_data = state["shots_data"]
    video_info = shots_data.get("video") or {}
    real_ar = state.get("expected_ar") or "9:16"
    real_w = video_info.get("width") or ""
    real_h = video_info.get("height") or ""
    ar_desc = f"{real_ar}（{real_w}×{real_h}）" if (real_w and real_h) else real_ar

    video_item = state.get("video_item")
    meta_block = ""
    if video_item is not None:
        meta_info = {
            "aweme_id": video_item.aweme_id,
            "title": video_item.title,
            "tags": video_item.tags,
            "heat": video_item.heat,
            "duration_str": video_item.duration_str,
        }
        meta_block = (
            "\n【视频元数据（仅作背景参考，画面/景别/光影/运镜严格以真实看帧记录为准，严禁脑补）】\n"
            f"{json.dumps(meta_info, ensure_ascii=False, indent=2)}\n"
        )
    focus = (state.get("focus") or "").strip()
    focus_line = f"\n【补充拆解侧重点】{focus}\n" if focus else ""

    base_prompt = (
        "你是一位精通电影视听语言、摄影机物理规律与 AI 图/视频生成模型提示词语法的资深短视频编导。\n"
        "下方已提供全片每个镜头的真实逐帧摄影视觉取证记录。请严格依据取证记录，输出**单个合法 JSON 对象**（严禁附加任何解释性文字、严禁使用 Markdown 表格）。\n\n"
        "【核心编导铁律（将进入程序自动校验，违反将触发退回修复）】\n"
        f"1. **真实画幅强锁定**：本片实测画幅为 `{ar_desc}`，`global_bible.aspect_ratio` 必须为 `\"{real_ar}\"`，且每个镜头的 `t2i_en` 与 `t2i_zh` 末尾必须严格附带 `--ar {real_ar}`。\n"
        "2. **尊重真实拍摄载体**：手机实拍就写手机/微单写实广角与全景深，严禁乱套 `35mm film grain`、`shallow depth of field` 等假电影词。\n"
        "3. **纯正向视觉语言（零表格噪声、零否定词反噬）**：严禁出现竖线分隔符 `|`、`主体与画面：` 等字段名，严禁出现 `无字幕、无暖光、无硬影、无新增元素、光线无变化、no text、no people、no watermark` 等否定词或废话。\n"
        "4. **运镜与景物位移物理自洽**：静止景物向右移 = 相机向左横摇（Pan Left）；景物向左移 = 相机向右横摇（Pan Right）；主体占比变大 = 前推/拉近；主体占比缩小视野变宽 = 后拉/拉远。\n"
        "5. **按运镜节拍组织 beats**：短镜（≤5s）写 1~2 个紧凑节拍；长镜（>5s）按运镜拐点或 `[镜头硬切点]` 拆为 2~4 个 2~5 秒连续节拍段，严禁机械逐秒重复抄写。\n"
        "6. **锁定清晰代表帧 `best_frame_index`**：每个镜头从 0 开始标注最清晰、无杂物遮挡、最能代表首帧生图构图的原片帧序号（供下游视觉质检对比使用）。\n"
        "7. **五段式静态首帧 T2I 公式**：①真实拍摄载体与景别 → ②真实画幅与九宫格主体占比% → ③核心主体形态/材质细节 → ④前中远三层空间层次 → ⑤主光源方向、真实色板与景深；`t2i_en` 与 `t2i_zh` 必须严格一一对应。\n\n"
        "【严格输出 JSON 结构示例（键名必须完全一致，不要遗漏任何镜头）】\n"
        f"{_SCHEMA_EXAMPLE}\n\n"
        f"【视频基础参数】\n{json.dumps(video_info, ensure_ascii=False)}\n"
        f"{meta_block}"
        f"{focus_line}"
        "\n【全片各镜头真实摄影视觉取证记录】\n\n"
        + "\n\n".join(state.get("obs_sections") or [])
    )

    if not is_repair:
        return base_prompt

    err_lines = "\n".join(f"- {e}" for e in (state.get("validation_errors") or []))
    prev_raw = (state.get("raw_llm_output") or "")[:4500]
    return (
        f"{base_prompt}\n\n"
        "【重要：上一轮输出未通过程序自动校验，请针对以下问题定向修复并重新输出完整合法 JSON】\n"
        f"校验发现的违规项：\n{err_lines}\n\n"
        f"上一轮输出草稿（供参考修正，务必保留正确内容并彻底解决上述违规项）：\n{prev_raw}\n\n"
        "请直接输出修复后的完整 JSON 对象，不要输出任何额外解释。"
    )


def run_breakdown_graph(
    *,
    llm: BaseChatModel,
    inspect_tool: BaseTool,
    shots_data: Dict[str, Any],
    focus: str = "",
    video_item: Optional[VideoItem] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
    max_workers: int = 3,
    max_repair_rounds: int = 1,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """构建并运行 LangGraph 拆解状态机，返回强类型脚本、渲染报告与节点可观测轨迹。"""

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise AnalyzeCancelledError("拆解任务已手动取消。")

    def _notify(msg: str) -> None:
        if progress_callback is not None:
            try:
                progress_callback(msg)
            except Exception:
                pass

    def node_inspect_shots(state: BreakdownGraphState) -> Dict[str, Any]:
        _check_cancel()
        t0 = time.perf_counter()
        raw_shots = state["shots_data"].get("shots") or []
        compact_shots = [
            {
                "shot_id": int(s.get("shot_id") or idx),
                "time_range": str(s.get("time_range") or ""),
                "duration_sec": float(s.get("duration_sec") or 0.0),
                "frame_count": len(s.get("frames", [])),
                "frame_paths": [
                    {
                        "stage": f.get("stage"),
                        "timestamp_sec": f.get("timestamp_sec"),
                        "image_path": f.get("image_path"),
                    }
                    for f in s.get("frames", [])
                    if f.get("image_path")
                ],
            }
            for idx, s in enumerate(raw_shots, start=1)
        ]
        if not compact_shots:
            raise RuntimeError("抽帧镜头列表为空，无法执行逐帧拆解。")

        total_shots = len(compact_shots)
        _notify(f"抽帧完成（共 {total_shots} 个镜头），LangGraph 正在并发多模态摄影取证（0/{total_shots}）...")

        def _inspect_one(shot_obj: Dict[str, Any]) -> Dict[str, Any]:
            _check_cancel()
            tool_payload = json.dumps(
                {
                    "shot_id": shot_obj["shot_id"],
                    "time_range": shot_obj["time_range"],
                    "frame_paths": shot_obj["frame_paths"],
                },
                ensure_ascii=False,
            )
            raw_obs = str(inspect_tool.invoke(tool_payload) or "")
            _check_cancel()
            try:
                parsed = json.loads(raw_obs)
            except Exception:
                parsed = {"ok": False, "error": raw_obs[:300]}
            return {
                "shot_id": shot_obj["shot_id"],
                "time_range": shot_obj["time_range"],
                "duration_sec": shot_obj["duration_sec"],
                "tool_input": tool_payload,
                "raw_observation": raw_obs,
                "parsed": parsed,
            }

        shot_results_by_id: Dict[int, Dict[str, Any]] = {}
        worker_cnt = max(1, min(int(max_workers or 3), total_shots))
        done_cnt = 0
        pool = ThreadPoolExecutor(max_workers=worker_cnt)
        try:
            future_map = {pool.submit(_inspect_one, s): s for s in compact_shots}
            for fut in as_completed(future_map):
                if cancel_event is not None and cancel_event.is_set():
                    for pending_fut in future_map:
                        pending_fut.cancel()
                    raise AnalyzeCancelledError("拆解任务已手动取消。")
                res_item = fut.result()
                shot_results_by_id[res_item["shot_id"]] = res_item
                done_cnt += 1
                _notify(f"多模态正在逐秒摄影取证（已完成 {done_cnt}/{total_shots} 镜）...")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        _check_cancel()
        ordered_results = [shot_results_by_id[s["shot_id"]] for s in compact_shots if s["shot_id"] in shot_results_by_id]
        steps: List[AgentStepTrace] = []
        obs_sections: List[str] = []
        success_cnt = 0
        for idx, item in enumerate(ordered_results, start=1):
            parsed = item["parsed"]
            steps.append(
                AgentStepTrace(
                    step=idx,
                    tool="inspect_shot_frames",
                    tool_input=item["tool_input"],
                    log=f"LangGraph 并发逐秒看帧：镜头 {item['shot_id']} ({item['time_range']})",
                    observation=item["raw_observation"],
                )
            )
            if parsed.get("ok"):
                success_cnt += 1
                obs_sections.append(
                    f"### 镜头 {int(item['shot_id']):02d} | {item['time_range']}（{item['duration_sec']}s）真实多模态看帧记录\n"
                    f"{parsed.get('visual_observation', '')}"
                )
            else:
                obs_sections.append(
                    f"### 镜头 {int(item['shot_id']):02d} | {item['time_range']}（{item['duration_sec']}s）看帧失败\n"
                    f"[画面不可见/模糊] 错误信息：{parsed.get('error', '未知错误')}"
                )

        if success_cnt == 0:
            first_err = ordered_results[0]["parsed"].get("error", "多模态看帧全部失败") if ordered_results else "无有效镜头"
            raise RuntimeError(f"多模态模型看帧失败（已终止，绝不凭标题脑补）：{first_err}")

        video_info = state["shots_data"].get("video") or {}
        expected_ar = str(video_info.get("aspect_ratio") or "9:16").strip() or "9:16"
        expected_shot_ids = [s["shot_id"] for s in compact_shots]
        shot_meta_by_id = {s["shot_id"]: s for s in compact_shots}

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        traces = list(state.get("node_traces") or [])
        traces.append(
            GraphNodeTrace(
                node="inspect_shots",
                status="ok",
                elapsed_ms=elapsed_ms,
                detail=f"并发完成 {success_cnt}/{total_shots} 镜多模态摄影取证",
            )
        )
        return {
            "expected_ar": expected_ar,
            "expected_shot_ids": expected_shot_ids,
            "shot_meta_by_id": shot_meta_by_id,
            "obs_sections": obs_sections,
            "steps": steps,
            "repair_round": 0,
            "node_traces": traces,
        }

    def node_synthesize_script(state: BreakdownGraphState) -> Dict[str, Any]:
        _check_cancel()
        t0 = time.perf_counter()
        is_repair = bool(state.get("validation_errors"))
        next_round = int(state.get("repair_round") or 0) + (1 if is_repair else 0)
        if is_repair:
            _notify(f"结构化规则校验发现 {len(state.get('validation_errors') or [])} 项偏差，LangGraph 正在自动定向修复（第 {next_round} 轮）...")
        else:
            total = len(state.get("expected_shot_ids") or [])
            _notify(f"全部 {total} 个镜头看帧完成，正在生成强类型结构化导演分镜脚本...")

        prompt = _build_synthesis_prompt(state, is_repair=is_repair)
        resp = llm.invoke([HumanMessage(content=prompt)])
        _check_cancel()
        raw_text = str(getattr(resp, "content", "") or "").strip()
        if not raw_text:
            raise RuntimeError("多模态模型汇总返回空内容，请检查模型配额或重试。")

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        traces = list(state.get("node_traces") or [])
        traces.append(
            GraphNodeTrace(
                node="synthesize_script",
                status="retry" if is_repair else "ok",
                elapsed_ms=elapsed_ms,
                detail=f"第 {next_round} 轮修复汇总输出 {len(raw_text)} 字符" if is_repair else f"初次结构化汇总输出 {len(raw_text)} 字符",
            )
        )
        return {
            "raw_llm_output": raw_text,
            "repair_round": next_round,
            "node_traces": traces,
        }

    def node_validate_script(state: BreakdownGraphState) -> Dict[str, Any]:
        _check_cancel()
        t0 = time.perf_counter()
        raw_text = state.get("raw_llm_output") or ""
        errors: List[str] = []
        script_obj: Optional[BreakdownScript] = None

        try:
            parsed_dict = extract_json_object(raw_text)
            script_obj = BreakdownScript.model_validate(parsed_dict)
            errors = validate_breakdown_rules(
                script=script_obj,
                expected_ar=state.get("expected_ar") or "9:16",
                expected_shot_ids=state.get("expected_shot_ids") or [],
            )
        except Exception as exc:  # noqa: BLE001
            errors = [f"JSON 结构化解析或 Pydantic 校验失败：{exc}"]

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        traces = list(state.get("node_traces") or [])
        traces.append(
            GraphNodeTrace(
                node="validate_script",
                status="ok" if not errors else "warn",
                elapsed_ms=elapsed_ms,
                detail="全部结构化与编导硬规则校验通过" if not errors else f"发现 {len(errors)} 项问题：{errors[0][:120]}",
            )
        )
        return {
            "script": script_obj,
            "validation_errors": errors,
            "node_traces": traces,
        }

    def route_after_validate(state: BreakdownGraphState) -> str:
        errors = state.get("validation_errors") or []
        repair_round = int(state.get("repair_round") or 0)
        limit = int(state.get("max_repair_rounds") or 0)
        if errors and repair_round < limit:
            return "repair"
        return "finalize"

    def node_finalize_report(state: BreakdownGraphState) -> Dict[str, Any]:
        _check_cancel()
        t0 = time.perf_counter()
        script_obj = state.get("script")
        warnings = list(state.get("validation_errors") or [])
        traces = list(state.get("node_traces") or [])

        if script_obj is not None:
            sanitized = sanitize_breakdown_script(
                script=script_obj,
                expected_ar=state.get("expected_ar") or "9:16",
                shot_meta_by_id=state.get("shot_meta_by_id") or {},
            )
            final_md = sanitized.to_markdown()
            shot_cards = sanitized.to_shot_cards()
            global_anchors = sanitized.to_global_anchors_text()
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            traces.append(
                GraphNodeTrace(
                    node="finalize_report",
                    status="ok" if not warnings else "warn",
                    elapsed_ms=elapsed_ms,
                    detail=f"强类型渲染 {len(shot_cards)} 张镜头卡片与兼容 Markdown" + ("（含兜底画幅归一化）" if warnings else ""),
                )
            )
            return {
                "script": sanitized,
                "final_markdown": final_md,
                "shot_cards": shot_cards,
                "global_anchors": global_anchors,
                "validation_warnings": warnings,
                "used_fallback_markdown": False,
                "node_traces": traces,
            }

        # 极端兜底：连续修复后仍无法解析为 JSON，但模型返回了有效 Markdown 文本时平滑降级
        fallback_md = (state.get("raw_llm_output") or "").strip()
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        traces.append(
            GraphNodeTrace(
                node="finalize_report",
                status="warn",
                elapsed_ms=elapsed_ms,
                detail="JSON 修复达上限，已降级保留原始 Markdown 输出",
            )
        )
        return {
            "final_markdown": fallback_md,
            "shot_cards": [],
            "global_anchors": "",
            "validation_warnings": warnings,
            "used_fallback_markdown": True,
            "node_traces": traces,
        }

    graph = StateGraph(BreakdownGraphState)
    graph.add_node("inspect_shots", node_inspect_shots)
    graph.add_node("synthesize_script", node_synthesize_script)
    graph.add_node("validate_script", node_validate_script)
    graph.add_node("finalize_report", node_finalize_report)

    graph.add_edge(START, "inspect_shots")
    graph.add_edge("inspect_shots", "synthesize_script")
    graph.add_edge("synthesize_script", "validate_script")
    graph.add_conditional_edges(
        "validate_script",
        route_after_validate,
        {"repair": "synthesize_script", "finalize": "finalize_report"},
    )
    graph.add_edge("finalize_report", END)

    app = graph.compile()
    final_state = app.invoke(
        {
            "shots_data": shots_data,
            "video_item": video_item,
            "focus": focus,
            "max_repair_rounds": max(0, min(2, int(max_repair_rounds))),
            "repair_round": 0,
            "node_traces": [],
        }
    )
    return final_state
