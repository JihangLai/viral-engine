# -*- coding: utf-8 -*-
"""
抖音爆款视频拆解智能体命令行入口 (LangChain create_react_agent)

支持两种模型调用方式：
1. 写入 API 模式 (`--mode api`)：可直接通过命令行传入 --api-key / --base-url / --model，或读取 .env
2. Muse 调用模式 (`--mode muse`)：读取 .env 中的 MUSE_* 或通过命令行覆盖

示例：
  # 1) 使用 .env 中配置的 API，自主读取最新爬虫 CSV 中热度最高的视频并拆解
  python run_breakdown_agent.py --mode api --query "读取最新爬虫 CSV 中热度最高的视频并进行爆款拆解" --save

  # 2) 直接在命令中写入 API 参数拆解指定视频 ID
  python run_breakdown_agent.py --mode api --api-key your_api_key_here --base-url https://your-llm-endpoint/v1 --model your_model_name --video-id 7612897462147217061

  # 3) 使用 Muse 兼容通道触发扫码爬虫采集或读取爬虫 CSV 拆解
  python run_breakdown_agent.py --mode muse --query "先调用 crawl_douyin_by_qrcode 扫码爬取关键词“防脱洗发水”，再对热度最高的第 1 条做拉片拆解" --verbose
"""
import argparse
import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if sys.platform == "win32":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

from src.agent import AgentModelConfig, DouyinBreakdownAgent, ModelConfigError
from src.sources import DouyinCrawlerSource


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="基于 LangChain create_react_agent 的抖音爆款视频拆解智能体（支持写入 API 与 Muse 双模式）"
    )
    parser.add_argument(
        "--mode",
        choices=["api", "muse"],
        default=None,
        help="大模型调用方式：api（写入/直连 API）或 muse（Muse OpenAI 兼容接口）；默认读取 .env 中的 AGENT_MODE",
    )
    parser.add_argument("--api-key", default="", help="显式写入 API Key（api 模式）或 Muse API Key（muse 模式）")
    parser.add_argument("--base-url", default="", help="显式写入接口 Base URL")
    parser.add_argument("--model", default="", help="显式写入模型名称")
    parser.add_argument("--temperature", type=float, default=0.7, help="模型采样温度（默认 0.7）")
    parser.add_argument("--max-iterations", type=int, default=8, help="ReAct 最大推理步数（默认 8）")

    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument("--query", default="", help="自由拆解任务指令（智能体将自主选择工具执行）")
    target_group.add_argument("--video-id", default="", help="直接按抖音作品 ID 或分享链接流式抽帧并逐帧拆解")
    target_group.add_argument("--csv-latest", action="store_true", help="读取最新爬虫 CSV 中的指定序号视频流式抽帧并逐帧拆解")
    target_group.add_argument("--csv-file", default="", help="指定爬虫 CSV 文件路径并流式抽帧拆解其中视频")

    parser.add_argument("--index", type=int, default=0, help="配合 --csv-latest / --csv-file 使用，选择热度排序后的第 N 条（从 0 开始）")
    parser.add_argument("--focus", default="", help="额外拆解侧重点（如：重点分析前3秒钩子与带货转化）")
    parser.add_argument("--save", action="store_true", help="将拆解报告与推理轨迹保存到 data/breakdown_reports/")
    parser.add_argument("--output-dir", default=os.path.join(ROOT_DIR, "data", "breakdown_reports"), help="报告输出目录")
    parser.add_argument("--verbose", action="store_true", help="实时打印 ReAct Thought/Action/Observation 思考链")
    return parser


def _build_agent_from_args(args: argparse.Namespace) -> DouyinBreakdownAgent:
    mode = args.mode
    has_explicit = any([args.api_key, args.base_url, args.model])

    if mode == "muse":
        cfg = AgentModelConfig.for_muse(
            api_key=args.api_key,
            base_url=args.base_url,
            model=args.model,
            temperature=args.temperature,
        )
    elif mode == "api":
        if has_explicit:
            cfg = AgentModelConfig.for_api(
                api_key=args.api_key or AgentModelConfig.from_env("api").api_key,
                base_url=args.base_url,
                model=args.model,
                temperature=args.temperature,
            )
        else:
            cfg = AgentModelConfig.from_env(mode="api", temperature=args.temperature)
    else:
        cfg = AgentModelConfig.from_env(mode=None, temperature=args.temperature)
        if args.api_key:
            cfg.api_key = args.api_key.strip()
        if args.base_url:
            cfg.base_url = args.base_url.strip()
        if args.model:
            cfg.model = args.model.strip()

    return DouyinBreakdownAgent(
        config=cfg,
        max_iterations=args.max_iterations,
        verbose=args.verbose,
    )


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        agent = _build_agent_from_args(args)
    except ModelConfigError as exc:
        print(f"[配置错误] {exc}", file=sys.stderr)
        return 2

    if args.query:
        result = agent.run(args.query)
    elif args.video_id:
        result = agent.analyze_by_url_or_id(args.video_id, focus=args.focus)
    else:
        crawler = DouyinCrawlerSource()
        csv_path = args.csv_file or crawler.get_latest_csv()
        if not csv_path or not os.path.isfile(csv_path):
            print("[数据错误] 未找到可用的抖音爬虫 CSV 文件，请先运行 run_douyin_custom.py 采集数据。", file=sys.stderr)
            return 3
        videos = crawler.fetch_videos(csv_path=csv_path)
        if not videos:
            print(f"[数据错误] CSV 文件无可用视频记录: {csv_path}", file=sys.stderr)
            return 3
        videos.sort(key=lambda item: item.heat, reverse=True)
        idx = max(0, min(len(videos) - 1, args.index))
        result = agent.analyze_video(videos[idx], focus=args.focus, stream_extract=True)

    print("=" * 72)
    print(f"调用通道: {result.mode.value} | 模型: {result.model} | 推理步数: {len(result.steps)}")
    print("=" * 72)
    print(result.final_answer)

    if args.save:
        paths = DouyinBreakdownAgent.save_report(result, output_dir=args.output_dir)
        print("\n" + "-" * 72)
        print(f"已保存 Markdown 报告: {paths['markdown']}")
        print(f"已保存 JSON 报告:     {paths['json']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
