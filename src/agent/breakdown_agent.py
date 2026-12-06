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
from src.sources.douyin_cli import DouyinCLISource
from src.sources.douyin_crawler import DouyinCrawlerSource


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
        cli_source: Optional[DouyinCLISource] = None,
        extra_instructions: str = "",
        max_iterations: int = 8,
        verbose: bool = False,
    ):
        self.config = config or AgentModelConfig.from_env()
        self.llm = llm or build_chat_model(self.config)
        self.tools = (
            list(tools)
            if tools is not None
            else build_douyin_tools(crawler_source=crawler_source, cli_source=cli_source)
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
        temperature: float = 0.2,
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
        temperature: float = 0.2,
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

    def analyze_video(self, video: VideoItem, focus: str = "") -> AgentRunResult:
        """针对已知的 `VideoItem` 对象发起深度拆解（必要时智能体仍可调用工具补全文本）。"""
        payload = {
            "aweme_id": video.aweme_id,
            "title": video.title,
            "tags": video.tags,
            "heat": video.heat,
            "duration_str": video.duration_str,
            "duration_ms": video.duration_ms,
            "video_url": video.video_url,
            "source": video.source,
            "high_quality_text": video.high_quality_text,
        }
        focus_line = f"\n补充拆解侧重点：{focus.strip()}" if focus.strip() else ""
        query = (
            "请对以下抖音视频执行专业拉片与 AI 视觉提示词逆向拆解。"
            "若该视频存在 aweme_id 且 high_quality_text 为空，可先尝试调用 get_douyin_video_detail 补全信息，"
            "随后严格按照全局一致性锚点与逐镜头深度拆解格式（含中英文 T2I/I2V 提示词）输出完整报告：\n"
            f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
            f"{focus_line}"
        )
        return self.run(query=query, video=video)

    def analyze_by_url_or_id(self, url_or_id: str, focus: str = "") -> AgentRunResult:
        """根据抖音视频链接或作品 ID，由智能体自主检索元数据并完成拆解。"""
        target = (url_or_id or "").strip()
        if not target:
            raise ValueError("请提供有效的抖音视频链接或作品 ID。")
        focus_line = f" 拆解侧重点：{focus.strip()}。" if focus.strip() else ""
        query = (
            f"请先使用 get_douyin_video_detail 获取抖音视频「{target}」的完整元数据与可用文本，"
            f"随后严格按照全局一致性锚点与逐镜头深度拆解格式（含中英文 T2I/I2V 提示词）输出完整拉片报告。{focus_line}"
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
