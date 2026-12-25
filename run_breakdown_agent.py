# -*- coding: utf-8 -*-
"""
抖音爆款视频拆解智能体命令行入口 (LangChain create_react_agent)

统一基于 OpenAI 兼容多模态视觉协议调用：
- 默认直接读取本地 `.env` 中的 `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL`；
- 也支持通过命令行 `--api-key` / `--base-url` / `--model` 临时覆盖。

示例：
  # 1) 使用 .env 中配置的多模态模型，对最新爬虫 CSV 中热度最高的第 1 条视频做流式抽帧拆解
  python run_breakdown_agent.py --csv-latest --save --verbose

  # 2) 按抖音作品 ID 或链接流式抽帧拆解
  python run_breakdown_agent.py --video-id 7612897462147217061 --save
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
        description="基于 LangChain 的抖音爆款视频流式逐秒拉片拆解智能体（OpenAI 兼容多模态协议）"
    )
    parser.add_argument("--api-key", default="", help="可选临时覆盖 API Key（默认读取本地 .env）")
    parser.add_argument("--base-url", default="", help="可选临时覆盖接口 Base URL（默认读取本地 .env）")
    parser.add_argument("--model", default="", help="可选临时覆盖模型名称（默认读取本地 .env）")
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
    cfg = AgentModelConfig.from_env(temperature=args.temperature)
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
