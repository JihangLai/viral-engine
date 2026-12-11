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
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from langchain.agents import AgentExecutor, create_react_agent
from langchain.agents.output_parsers.react_single_input import ReActSingleInputOutputParser
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import BaseTool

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
    def from_muse(
        cls,
        api_key: str = "",
        base_url: str = "",
        model: str = "",
        temperature: float = 0.2,
        max_tokens: int = 4096,
        timeout: float = 120.0,
        extra_headers: Optional[Dict[str, str]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> "DouyinBreakdownAgent":
        """方式二：通过 Muse OpenAI 兼容接口创建智能体。"""
        cfg = AgentModelConfig.for_muse(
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
        """从 .env / 环境变量加载配置并创建智能体（mode 支持 'api' 或 'muse'）。"""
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
    ) -> AgentRunResult:
        """基于已完成镜头切分与关键帧抽取的结果，直接由多模态智能体逐镜头看帧输出拉片报告（避免重复拉流）。"""
        compact_shots = [
            {
                "shot_id": s.get("shot_id"),
                "time_range": s.get("time_range"),
                "duration_sec": s.get("duration_sec"),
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
            for s in shots_data.get("shots", [])
        ]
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
                "\n附带抖音采集元数据（仅作背景参考，所有画面/景别/光影/运镜/每秒动作必须严格以逐帧真实观察结果为准，禁止脑补）：\n"
                f"{json.dumps(meta_info, ensure_ascii=False, indent=2)}\n"
            )
        focus_line = f"\n补充拆解侧重点：{focus.strip()}" if focus.strip() else ""
        query = (
            "已完成该视频的镜头切换检测与逐秒（1fps）关键帧抽取，无需再重复调用 extract_video_shots。\n"
            f"视频画幅与时长信息：{json.dumps(shots_data.get('video', {}), ensure_ascii=False)}\n"
            f"已抽取的全部镜头与逐秒关键帧路径如下：\n{json.dumps(compact_shots, ensure_ascii=False, indent=2)}\n"
            "请你严格按以下步骤完成拉片：\n"
            "1. 对上方列出的每一个镜头，将完整的 frame_paths 传入 inspect_shot_frames 逐秒查看全部真实画面（绝不跳过任何镜头或任何秒数，也绝不脑补未看到的细节）；\n"
            "2. 汇总全部镜头的逐秒真实视觉观察结果，严格按照全局一致性锚点与逐镜头深度拆解格式输出最终报告——"
            "每个镜头必须包含完整的「逐秒拆解时间轴（Per-Second Breakdown）」（按 1 秒步长连续覆盖起止全段，不得跳秒），"
            "且在「图生视频动态词（I2V 中/英文）」中按秒时间轴分段（如 [0s-1s] ...; [1s-2s] ...）编写动作与运镜提示词。"
            f"{meta_block}"
            f"{focus_line}"
        )
        return self.run(query=query, video=video_item)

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
            "请对以下抖音视频执行专业拉片与精确到每秒的 AI 视觉提示词逆向拆解。"
            "请先调用 extract_video_shots（直接传 aweme_id 或 play_url，由 ffmpeg 直连拉流一步逐秒抽帧），"
            "再逐镜头调用 inspect_shot_frames 完整看帧，输出包含逐秒拆解时间轴与按秒编排 I2V 提示词的完整报告：\n"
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
            "3. 严格按照全局一致性锚点与逐镜头深度拆解格式输出完整报告，每个镜头必须包含完整的「逐秒拆解时间轴（Per-Second Breakdown）」以及按秒编排的中英文 T2I/I2V 提示词。"
            f"{focus_line}"
        )
        return self.run(query=query)

    @staticmethod
    def save_report(
        result: AgentRunResult,
        output_dir: Optional[str] = None,
    ) -> Dict[str, str]:
        """将拆解报告与推理轨迹持久化到本地 Markdown 与 JSON 文件。"""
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
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(result.model_dump_json(indent=2))

        return {"markdown": md_path, "json": json_path}
