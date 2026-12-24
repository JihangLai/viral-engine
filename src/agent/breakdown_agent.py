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
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from langchain.agents import AgentExecutor, create_react_agent
from langchain.agents.output_parsers.react_single_input import ReActSingleInputOutputParser
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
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
        progress_callback: Optional[Callable[[str], None]] = None,
        max_workers: int = 3,
    ) -> AgentRunResult:
        """基于已完成镜头切分与逐秒抽帧的结果，并发执行多模态逐秒看帧并一次汇总输出精简拉片报告。"""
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

        inspect_tool = next((t for t in self.tools if t.name == "inspect_shot_frames"), None)
        if inspect_tool is None or not compact_shots:
            raise RuntimeError("未找到多模态看帧工具或抽帧镜头列表为空，无法执行逐帧拆解。")

        def _notify(msg: str) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(msg)
                except Exception:
                    pass

        total_shots = len(compact_shots)
        _notify(f"抽帧完成（共 {total_shots} 个镜头），正在并发调用多模态模型逐秒看帧（0/{total_shots}）...")

        def _inspect_one(shot_obj: Dict[str, Any]) -> Dict[str, Any]:
            tool_payload = json.dumps(
                {
                    "shot_id": shot_obj.get("shot_id"),
                    "time_range": shot_obj.get("time_range"),
                    "frame_paths": shot_obj.get("frame_paths", []),
                },
                ensure_ascii=False,
            )
            raw_obs = str(inspect_tool.invoke(tool_payload) or "")
            try:
                parsed = json.loads(raw_obs)
            except Exception:
                parsed = {"ok": False, "error": raw_obs[:300]}
            return {
                "shot_id": shot_obj.get("shot_id"),
                "time_range": shot_obj.get("time_range"),
                "duration_sec": shot_obj.get("duration_sec"),
                "tool_input": tool_payload,
                "raw_observation": raw_obs,
                "parsed": parsed,
            }

        shot_results_by_id: Dict[Any, Dict[str, Any]] = {}
        worker_cnt = max(1, min(int(max_workers or 3), total_shots))
        done_cnt = 0
        with ThreadPoolExecutor(max_workers=worker_cnt) as pool:
            future_map = {pool.submit(_inspect_one, s): s for s in compact_shots}
            for fut in as_completed(future_map):
                res_item = fut.result()
                shot_results_by_id[res_item["shot_id"]] = res_item
                done_cnt += 1
                _notify(f"多模态正在逐秒看帧（已完成 {done_cnt}/{total_shots} 镜）...")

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
                    log=f"并发逐秒看帧：镜头 {item['shot_id']} ({item['time_range']})",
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

        _notify(f"全部 {total_shots} 个镜头看帧完成，正在汇总生成逐秒拆解时间轴与首帧生图词...")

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
                "\n【视频元数据（仅作背景参考，所有画面/景别/光影/运镜/每秒动作严格以上方真实看帧记录为准，严禁脑补）】\n"
                f"{json.dumps(meta_info, ensure_ascii=False, indent=2)}\n"
            )
        focus_line = f"\n【补充拆解侧重点】{focus.strip()}\n" if focus.strip() else ""

        synthesis_prompt = (
            "你是一位资深的抖音爆款短视频拉片导演兼 AI 视觉提示词逆向工程师。\n"
            "下方已提供全片每个镜头的真实逐秒多模态视觉观察记录。请你严格遵守「所见即所得、严禁脑补、禁用空洞虚词」原则，"
            "直接按以下精简双输出 Markdown 格式汇总最终拉片报告（严禁输出 Thought/Action，严禁输出多维度反推清单、剪辑备注或 I2V 段落）：\n\n"
            "## 一、全片概览与全局一致性锚点（Global Consistency Bible）\n"
            "- **视频基础信息**：总时长 | 镜头总数 | 平均单镜时长 | 画面比例 | 核心节奏特征\n"
            "- **核心视觉流派与影调**：...\n"
            "- **固定主角锚点（Character Anchor，后续镜头强制复用）**：`...`\n"
            "- **固定场景锚点（Environment Anchor，如适用）**：`...`\n\n"
            "## 二、逐镜头拆解（Shot-by-Shot Breakdown）\n\n"
            "### 镜头 01 | `00:00.0 - 00:04.0`（4.0s）\n"
            "- **逐秒拆解时间轴（Per-Second Breakdown）**：\n"
            "  - `00:00 - 00:01`（第 1 秒）：主体与画面：... | 动作与动态：... | 运镜与景别：... | 光影/字幕/节奏：...\n"
            "  - （严格按 1 秒步长连续写到该镜头最后一秒，不得跳秒或合并）\n"
            "- **首帧生图提示词（T2I - 英文）**：\n"
            "  纯英文首帧静态生图提示词正文（融合全局锚点、主体细节、前中远景置景、焦段景深、光源色温与真实胶片质感，锁定第 1 秒静态画面，不含动态词，末尾附 `--ar 9:16`）\n"
            "- **首帧生图提示词（T2I - 中文）**：\n"
            "  纯中文首帧静态生图提示词正文\n\n"
            f"【视频基础参数】\n{json.dumps(shots_data.get('video', {}), ensure_ascii=False)}\n"
            f"{meta_block}"
            f"{focus_line}"
            "\n【全片各镜头真实逐秒视觉观察记录】\n\n"
            + "\n\n".join(obs_sections)
        )

        resp = self.llm.invoke([HumanMessage(content=synthesis_prompt)])
        final_answer = str(getattr(resp, "content", "") or "").strip()
        if not final_answer:
            raise RuntimeError("多模态模型汇总返回空内容，请检查模型配额或重试。")

        return AgentRunResult(
            mode=self.config.mode,
            model=self.config.model,
            query=f"并发逐秒看帧拉片（共 {total_shots} 镜）",
            final_answer=final_answer,
            video=video_item,
            steps=steps,
            raw_output={"output": final_answer, "step_count": len(steps), "parallel_vision": True},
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
