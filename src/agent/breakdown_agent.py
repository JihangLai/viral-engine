# -*- coding: utf-8 -*-
"""
基于 LangChain `create_react_agent` 的抖音爆款视频拆解智能体。

核心特性：
- 采用 LangChain 标准 `create_react_agent` + `AgentExecutor` 构建 ReAct 推理闭环；
- 内置经典 `create_react_agent` 提示词模板，零外网 Hub 依赖；
- 支持「写入 API」与「使用 Muse 调用」两种大模型接入方式；
- 自动挂载抖音爬虫 CSV 与抖音开放 CLI 数据读取工具；
- 返回强类型 `AgentRunResult`，完整保留推理链（Thought / Action / Observation）与最终报告。
"""
import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from langchain.agents import AgentExecutor, create_react_agent
from langchain.agents.output_parsers.react_single_input import ReActSingleInputOutputParser
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import BaseTool

from src.agent.breakdown_graph import AnalyzeCancelledError, run_breakdown_graph
from src.agent.llm_factory import AgentModelConfig, build_chat_model
from src.agent.prompts import build_react_breakdown_prompt
from src.agent.tools import build_douyin_tools
from src.domain.models import AgentCallMode, AgentRunResult, AgentStepTrace, VideoItem
from src.sources.douyin_crawler import DouyinCrawlerSource
from src.sources.video_frames import extract_douyin_stream_shots


def _safe_filename(text: str, max_len: int = 32) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", (text or "").strip())
    cleaned = cleaned.strip("._ ")
    return (cleaned or "breakdown")[:max_len]


def _extract_step_traces(intermediate_steps: List[Any]) -> List[AgentStepTrace]:
    traces: List[AgentStepTrace] = []
    for idx, pair in enumerate(intermediate_steps or [], start=1):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        action, observation = pair
        traces.append(
            AgentStepTrace(
                step=idx,
                tool=str(getattr(action, "tool", "") or ""),
                tool_input=str(getattr(action, "tool_input", "") or ""),
                log=str(getattr(action, "log", "") or ""),
                observation=str(observation or ""),
            )
        )
    return traces


class SafeReActOutputParser(ReActSingleInputOutputParser):
    """兼容忽略 stop 停止词的模型网关（如部分国产推理模型或自定义 Muse 网关）。

    当模型在输出 `Action` 与 `Action Input` 后未停顿、继续自行编造 `Observation:`
    乃至 `Final Answer:` 时，自动截断到首个 `Observation:` 之前，丢弃幻觉续写并交由
    AgentExecutor 真正执行工具。
    """

    _ACTION_PATTERN = re.compile(r"Action\s*:\s*(.+?)\nAction\s*Input\s*:\s*", re.IGNORECASE | re.DOTALL)
    _OBS_SPLIT_PATTERN = re.compile(r"\n\s*Observation\s*:", re.IGNORECASE)

    def parse(self, text: str) -> Union[AgentAction, AgentFinish]:
        raw = (text or "").strip()
        if self._ACTION_PATTERN.search(raw):
            obs_match = self._OBS_SPLIT_PATTERN.search(raw)
            if obs_match:
                raw = raw[: obs_match.start()].rstrip()
        return super().parse(raw)


class DouyinBreakdownAgent:
    """抖音爆款视频拆解智能体（LangChain ReAct 架构，支持写入 API 与 Muse 双调用模式）。"""

    def __init__(
        self,
        config: Optional[AgentModelConfig] = None,
        llm: Optional[BaseChatModel] = None,
        tools: Optional[List[BaseTool]] = None,
        prompt: Optional[PromptTemplate] = None,
        crawler_source: Optional[DouyinCrawlerSource] = None,
        extra_instructions: str = "",
        max_iterations: int = 8,
        verbose: bool = False,
    ):
        self.config = config or AgentModelConfig.from_env()
        self.llm = llm or build_chat_model(self.config)
        self.tools = (
            list(tools)
            if tools is not None
            else build_douyin_tools(crawler_source=crawler_source, vision_llm=self.llm)
        )
        self.prompt = prompt or build_react_breakdown_prompt(extra_instructions=extra_instructions)
        self.max_iterations = max(1, int(max_iterations))
        self.verbose = bool(verbose)

        # 使用 LangChain 标准 create_react_agent 构建智能体与执行器（附带防幻觉截断解析器）
        self.output_parser = SafeReActOutputParser()
        self.agent = create_react_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=self.prompt,
            output_parser=self.output_parser,
        )
        self.executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            verbose=self.verbose,
            max_iterations=self.max_iterations,
            return_intermediate_steps=True,
            handle_parsing_errors=True,
        )

    @classmethod
    def from_api(
        cls,
        api_key: str,
        base_url: str = "",
        model: str = "",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        timeout: float = 120.0,
        extra_headers: Optional[Dict[str, str]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> "DouyinBreakdownAgent":
        """方式一：直接写入 API 参数创建智能体。"""
        cfg = AgentModelConfig.for_api(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            extra_headers=extra_headers,
            extra_body=extra_body,
        )
        return cls(config=cfg, **kwargs)

    @classmethod
    def from_env(
        cls,
        mode: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: int = 4096,
        timeout: float = 120.0,
        **kwargs,
    ) -> "DouyinBreakdownAgent":
        """从本地 .env / 环境变量加载 OpenAI 兼容多模态配置并创建智能体。"""
        cfg = AgentModelConfig.from_env(
            mode=mode,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        return cls(config=cfg, **kwargs)

    def run(self, query: str, video: Optional[VideoItem] = None) -> AgentRunResult:
        """执行通用 ReAct 视频拆解任务。"""
        clean_query = (query or "").strip()
        if not clean_query:
            raise ValueError("拆解任务指令不能为空。")

        raw = self.executor.invoke({"input": clean_query})
        final_answer = str(raw.get("output", "") or "").strip()
        steps = _extract_step_traces(raw.get("intermediate_steps", []))
        return AgentRunResult(
            query=clean_query,
            final_answer=final_answer,
            mode=self.config.mode if isinstance(self.config.mode, AgentCallMode) else AgentCallMode(self.config.mode),
            model=self.config.model,
            base_url=self.config.base_url,
            video=video,
            steps=steps,
            raw_output={"output": final_answer, "step_count": len(steps)},
        )

    def analyze_extracted_shots(
        self,
        shots_data: Dict[str, Any],
        focus: str = "",
        video_item: Optional[VideoItem] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
        max_workers: int = 3,
        max_repair_rounds: int = 1,
        cancel_event: Optional[threading.Event] = None,
    ) -> AgentRunResult:
        """基于 LangGraph 状态机执行并发摄影取证、强类型结构化汇总与规则自修复，产出拉片报告。"""
        inspect_tool = next((t for t in self.tools if t.name == "inspect_shot_frames"), None)
        if inspect_tool is None or not (shots_data.get("shots") or []):
            raise RuntimeError("未找到多模态看帧工具或抽帧镜头列表为空，无法执行逐帧拆解。")

        final_state = run_breakdown_graph(
            llm=self.llm,
            inspect_tool=inspect_tool,
            shots_data=shots_data,
            focus=focus,
            video_item=video_item,
            progress_callback=progress_callback,
            max_workers=max_workers,
            max_repair_rounds=max_repair_rounds,
            cancel_event=cancel_event,
        )

        final_answer = str(final_state.get("final_markdown") or "").strip()
        steps = list(final_state.get("steps") or [])
        script_obj = final_state.get("script")
        traces = [t.model_dump() for t in (final_state.get("node_traces") or [])]
        warnings = list(final_state.get("validation_warnings") or [])
        repair_round = int(final_state.get("repair_round") or 0)
        total_shots = len(shots_data.get("shots") or [])

        return AgentRunResult(
            mode=self.config.mode,
            model=self.config.model,
            base_url=self.config.base_url,
            query=f"LangGraph 状态机逐秒看帧拉片（共 {total_shots} 镜）",
            final_answer=final_answer,
            video=video_item,
            steps=steps,
            raw_output={
                "output": final_answer,
                "step_count": len(steps),
                "parallel_vision": True,
                "orchestrator": "langgraph",
                "structured_script": script_obj.model_dump() if script_obj is not None else None,
                "shot_cards": final_state.get("shot_cards") or [],
                "global_anchors": final_state.get("global_anchors") or "",
                "graph_trace": traces,
                "repair_rounds": repair_round,
                "validation_passed": not warnings and not bool(final_state.get("used_fallback_markdown")),
                "validation_warnings": warnings,
                "used_fallback_markdown": bool(final_state.get("used_fallback_markdown")),
            },
        )

    def analyze_video(self, video: VideoItem, focus: str = "", stream_extract: bool = False) -> AgentRunResult:
        """针对已知 `VideoItem` 发起拆解（通过 ffmpeg 一步直连拉流抽帧，零 MP4 落盘）。"""
        if stream_extract and (video.aweme_id or video.play_url or video.video_url):
            shots_data = extract_douyin_stream_shots(
                aweme_id=video.aweme_id,
                video_url=video.video_url,
                play_url=video.play_url,
            )
            if not shots_data.get("ok"):
                raise RuntimeError(f"ffmpeg 流式拉流抽帧失败，无法逐帧观看：{shots_data.get('error', '未知错误')}")
            return self.analyze_extracted_shots(shots_data, focus=focus, video_item=video)

        payload = {
            "aweme_id": video.aweme_id,
            "title": video.title,
            "tags": video.tags,
            "heat": video.heat,
            "duration_str": video.duration_str,
            "duration_ms": video.duration_ms,
            "video_url": video.video_url,
            "play_url": video.play_url,
            "source": video.source,
            "high_quality_text": video.high_quality_text,
        }
        focus_line = f"\n补充拆解侧重点：{focus.strip()}" if focus.strip() else ""
        query = (
            "请对以下抖音视频执行精简逐秒拉片拆解。"
            "请先调用 extract_video_shots（直接传 aweme_id 或 play_url，由 ffmpeg 直连拉流一步逐秒抽帧），"
            "再逐镜头调用 inspect_shot_frames 完整看帧，每个镜头仅输出「逐秒拆解时间轴」与「首帧生图提示词（T2I 中/英文）」：\n"
            f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
            f"{focus_line}"
        )
        return self.run(query=query, video=video)

    def analyze_by_url_or_id(self, url_or_id: str, focus: str = "") -> AgentRunResult:
        """根据抖音视频链接或作品 ID，由 ffmpeg 一步直连拉流抽帧后执行逐镜头真实看帧拆解（零 MP4 落盘）。"""
        target = (url_or_id or "").strip()
        if not target:
            raise ValueError("请提供有效的抖音视频链接或作品 ID。")
        focus_line = f" 拆解侧重点：{focus.strip()}。" if focus.strip() else ""
        query = (
            f"请对抖音视频「{target}」执行真实逐镜头、精确到每秒的拉片拆解：\n"
            f"1. 先调用 extract_video_shots 并传入「{target}」，由 ffmpeg 带请求头直连拉流一步完成镜头切分与逐秒（1fps）抽帧（零 MP4 下载）；\n"
            "2. 对拆出的每一个镜头逐个调用 inspect_shot_frames 完整查看全部逐秒画面；\n"
            "3. 严格按照全局一致性锚点与精简拆解格式输出报告，每个镜头仅保留「逐秒拆解时间轴（Per-Second Breakdown）」与「首帧生图提示词（T2I 中/英文）」两部分。"
            f"{focus_line}"
        )
        return self.run(query=query)

    @staticmethod
    def save_report(
        result: AgentRunResult,
        output_dir: Optional[str] = None,
        shots_preview: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """将拆解报告、推理轨迹与关键帧预览元数据持久化到本地 Markdown 与 JSON 文件。"""
        target_dir = output_dir or str(Path(__file__).resolve().parents[2] / "data" / "breakdown_reports")
        os.makedirs(target_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        label = _safe_filename(result.video.title if result.video else result.query)
        stem = f"breakdown_{ts}_{label}"

        md_path = os.path.join(target_dir, f"{stem}.md")
        json_path = os.path.join(target_dir, f"{stem}.json")

        md_lines = [
            f"# 抖音爆款视频拆解报告",
            "",
            f"- **生成时间**：{result.created_at}",
            f"- **调用通道**：`{result.mode.value}`",
            f"- **模型名称**：`{result.model}`",
            f"- **推理步数**：{len(result.steps)}",
            "",
            "---",
            "",
            result.final_answer,
            "",
        ]
        if result.steps:
            md_lines.extend(["---", "", "## ReAct 推理与工具调用轨迹", ""])
            for s in result.steps:
                md_lines.append(f"### Step {s.step}: `{s.tool}`")
                md_lines.append(f"- **Action Input**：`{s.tool_input}`")
                obs_preview = s.observation if len(s.observation) <= 1200 else s.observation[:1200] + "\n...（已截断）"
                md_lines.append(f"- **Observation**：\n```json\n{obs_preview}\n```\n")

        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines))

        payload = result.model_dump()
        if shots_preview and shots_preview.get("shots"):
            payload["shots_preview"] = {
                "ok": True,
                "shot_count": shots_preview.get("shot_count", len(shots_preview.get("shots", []))),
                "video": shots_preview.get("video", {}),
                "shots": [
                    {
                        "shot_id": s.get("shot_id"),
                        "time_range": s.get("time_range", ""),
                        "duration_sec": s.get("duration_sec", 0),
                        "frames": [
                            {
                                "stage": fr.get("stage", ""),
                                "timestamp_sec": fr.get("timestamp_sec", 0),
                                "image_url": fr.get("image_url", ""),
                                "image_path": fr.get("image_path", ""),
                            }
                            for fr in s.get("frames", [])
                        ],
                    }
                    for s in shots_preview.get("shots", [])
                ],
            }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        return {"markdown": md_path, "json": json_path}
