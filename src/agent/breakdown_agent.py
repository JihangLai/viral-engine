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


class AnalyzeCancelledError(RuntimeError):
    """用户手动取消拆解任务时抛出，用于安全中断并发看帧与汇总流程。"""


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
        cancel_event: Optional[threading.Event] = None,
    ) -> AgentRunResult:
        """基于已完成镜头切分与逐秒抽帧的结果，并发执行多模态逐秒看帧并一次汇总输出精简拉片报告。"""
        def _check_cancel() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise AnalyzeCancelledError("拆解任务已手动取消。")

        _check_cancel()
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
            _check_cancel()
            tool_payload = json.dumps(
                {
                    "shot_id": shot_obj.get("shot_id"),
                    "time_range": shot_obj.get("time_range"),
                    "frame_paths": shot_obj.get("frame_paths", []),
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
                _notify(f"多模态正在逐秒看帧（已完成 {done_cnt}/{total_shots} 镜）...")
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

        video_info = shots_data.get("video") or {}
        real_ar = str(video_info.get("aspect_ratio") or "9:16").strip() or "9:16"
        real_w = video_info.get("width") or ""
        real_h = video_info.get("height") or ""
        ar_desc = f"{real_ar}（{real_w}×{real_h}）" if (real_w and real_h) else real_ar

        synthesis_prompt = (
            "你是一位精通电影视听语言、摄影机物理规律与 AI 图/视频生成模型（Gemini/Kling/Veo/Runway/Seedance）提示词语法的资深短视频编导。\n"
            "下方已提供全片每个镜头的真实逐帧摄影视觉取证记录。你的核心目标不是写人类体检报表，而是产出**能够让 AI 生图与视频生成模型高还原度复刻原片质感、构图比例与运镜节奏的导演级执行提示词**。\n\n"
            "【核心编导铁律（违反任意一条都将导致复刻严重失真，必须严格执行）】\n"
            f"1. **真实画幅强锁定**：本片实测画幅为 `{ar_desc}`，所有构图描述与英文 T2I 末尾参数必须严格使用 `--ar {real_ar}`，严禁擅自改成其他比例。\n"
            "2. **尊重真实拍摄载体**：若原片是手机手持纪实/日常广角实拍，就如实描述手机/微单写实广角与全景深，严禁无脑套用 `35mm film grain`、`shallow depth of field`、`cinematic blockbuster` 等假电影词导致失真。\n"
            "3. **纯正向视觉语言（禁用否定词与表格噪声）**：\n"
            "   - 严禁在提示词中出现 `主体与画面：| 动作与动态：| 运镜与景别：| 光影/字幕/节奏：` 等表格字段名和竖线分隔符 `|`；\n"
            "   - 严禁出现 `无字幕、无暖光、无硬影、无新增元素、光线无变化、no text、no people、no warm light` 等任何否定词或流水账废话（扩散模型会反向画出否定词）；全文只陈述画面中真实存在的光影、主体与运动。\n"
            "4. **运镜与景物位移物理自洽**：严格遵循摄影机物理规律（相机左摇 Pan Left 时静止景物向右移；相机右摇 Pan Right 时静止景物向左移；推近时主体占比增大；拉远时主体占比缩小、视野变宽），绝不允许写出方向互相矛盾的描述。\n"
            "5. **按运镜节拍组织时间轴（Shot Beats）**：\n"
            "   - 若单镜头 ≤ 5 秒：用 1~2 个紧凑的时间节拍段写出完整连贯的「起幅构图 → 运镜与主体动态 → 落幅收束」；\n"
            "   - 若单镜头 > 5 秒：按运镜方向拐点、景别变化或 `[镜头硬切点]` 拆分为 2~4 个 **2~5 秒的连续节拍段**（如 `00:00 - 00:04`、`00:04 - 00:09`、`00:09 - 00:13`），合并同一匀速运镜下的重复秒，用流畅导演自然语言写出相机运动轨迹、速度感（极缓/匀速/渐缓）、主体位移与环境微动（微风、雾气、水波），严禁机械逐秒重复抄写同一动作。\n"
            "6. **首帧主体提纯与几何坐标定量**：\n"
            "   - 首帧生图提示词（T2I）必须严格按五段语序撰写：①真实拍摄载体、机位高度与景别 → ②真实画幅与九宫格几何构图（地平线位置 + 核心主体方位与占画幅百分比） → ③核心主体形态/材质/服饰细节 → ④前中远三层空间层次 → ⑤主光源方向、真实色板、反差与景深；\n"
            "   - 若第 0 秒为起幅模糊、黑帧或边缘杂物遮挡，优先锁定该镜头前 1~2 秒最清晰代表性的核心构图作为首帧，不让边缘路灯/电线杆/路人抢占主体权重。\n\n"
            "请严格按以下 Markdown 格式直接输出最终报告（严禁输出 Thought/Action，严禁增删字段标题）：\n\n"
            "## 一、全片概览与全局一致性锚点（Global Consistency Bible）\n"
            f"- **视频基础信息**：总时长 | 镜头总数 | 平均单镜时长 | 画面比例 {ar_desc} | 拍摄载体与核心节奏\n"
            "- **核心视觉流派与影调**：真实拍摄载体、色板构成、主光源方向与反差特征（纯正向陈述）\n"
            "- **固定主角锚点（Character Anchor，后续镜头强制复用）**：`...`\n"
            "- **固定场景锚点（Environment Anchor，如适用）**：`...`\n\n"
            "## 二、逐镜头拆解（Shot-by-Shot Breakdown）\n\n"
            "### 镜头 01 | `00:00.0 - 00:05.0`（5.0s）\n"
            "- **逐秒拆解时间轴（Per-Second Breakdown）**：\n"
            f"  【全镜基调】一句话锁定本镜真实拍摄载体（如 {real_ar} 手机写实/风光稳定器实拍）、主光源色板与整体运动节奏。\n"
            "  - `00:00 - 00:03`（起幅与主运镜）：流畅自然语言描述起幅景别与主体位置占比，紧接经物理校验的相机运镜方向与速度感、主体动作及环境次级微动。\n"
            "  - `00:03 - 00:05`（中后段与落幅）：自然衔接上一段画面，描述运镜拐点或持续变化后的落幅构图与主体最终位置占比。\n"
            "- **首帧生图提示词（T2I - 英文）**：\n"
            f"  纯英文正向静态首帧提示词正文（严格遵循五段摄影机精确构图公式，含真实拍摄载体、{real_ar} 构图比例、地平线与核心主体占比%、材质细节、前中远层次与真实光色，绝不含否定词与动态词，末尾附 `--ar {real_ar}`）\n"
            "- **首帧生图提示词（T2I - 中文）**：\n"
            f"  与上方英文严格一一对应的纯中文正向静态首帧提示词正文（末尾附 `--ar {real_ar}`）\n\n"
            f"【视频基础参数】\n{json.dumps(video_info, ensure_ascii=False)}\n"
            f"{meta_block}"
            f"{focus_line}"
            "\n【全片各镜头真实摄影视觉取证记录】\n\n"
            + "\n\n".join(obs_sections)
        )

        _check_cancel()
        resp = self.llm.invoke([HumanMessage(content=synthesis_prompt)])
        _check_cancel()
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
