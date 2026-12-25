# -*- coding: utf-8 -*-
"""
抖音扫码登录爬虫独立执行入口。

默认行为：
- 启动可视化 Chromium 浏览器（HEADLESS=False）并采用抖音 App 扫码登录（LOGIN_TYPE="qrcode"）；
- 开启浏览器登录态持久化（SAVE_LOGIN_STATE=True，保存至 browser_data/dy_user_data_dir），
  首次扫码成功后后续运行自动复用登录态，失效时自动再次弹出扫码；
- 所有采集结果自动落盘至 data/douyin/*.csv，供 LangChain 拉片拆解智能体直接读取。

示例：
  1) 扫码后按关键词按热度搜索采集：
     python run_douyin_custom.py 防脱洗发水 --max-count 20 --sort most_like
  2) 扫码后进入手动浏览模式（你在浏览器里自行搜索，爬虫自动监听落盘）：
     python run_douyin_custom.py --manual
  3) 扫码后直接按作品 ID 或抖音链接抓取详情：
     python run_douyin_custom.py --video-id https://www.douyin.com/video/7638522063426276642
"""
import argparse
import asyncio
import os
import sys
from typing import List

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

import config
from media_platform.douyin.core import DouYinCrawler
from src.sources.utils import extract_video_id


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="抖音扫码登录爬虫（支持关键词搜索 / 手动浏览 / 指定作品 ID 详情采集）")
    parser.add_argument("keyword", nargs="?", type=str, default="", help="搜索关键词（多个关键词用英文逗号分隔）")
    parser.add_argument("--manual", action="store_true", help="进入浏览器手动搜索监听模式")
    parser.add_argument(
        "--video-id",
        default="",
        help="按指定作品 ID 或抖音分享链接抓取详情（多个用英文逗号分隔）",
    )
    parser.add_argument(
        "--sort",
        choices=["most_like", "general", "latest"],
        default="most_like",
        help="关键词搜索排序方式（默认 most_like 最多点赞）",
    )
    parser.add_argument("--max-count", type=int, default=20, help="单个关键词最多采集条数（默认 20）")
    parser.add_argument("--with-comments", action="store_true", help="同时抓取评论区（默认关闭以加快视频信息采集）")
    parser.add_argument("--headless", action="store_true", help="无头模式（仅建议已在 browser_data 保存有效登录态后使用）")
    return parser


def _parse_video_ids(raw: str) -> List[str]:
    ids: List[str] = []
    for part in (raw or "").split(","):
        vid = extract_video_id(part.strip())
        if vid and vid not in ids:
            ids.append(vid)
    return ids


async def run_crawler(args: argparse.Namespace) -> None:
    video_ids = _parse_video_ids(args.video_id)
    if video_ids:
        crawler_type = "detail"
        keyword = ""
    elif args.manual:
        crawler_type = "search"
        keyword = ""
    elif args.keyword.strip():
        crawler_type = "search"
        keyword = args.keyword.strip()
    else:
        print("未提供参数，进入交互模式。")
        user_input = input("请输入搜索关键词（直接回车进入浏览器扫码手动搜索模式）: ").strip()
        crawler_type = "search"
        keyword = user_input

    # 强制使用扫码登录 + 登录态持久化 + 本地 CSV 存储
    config.PLATFORM = "dy"
    config.KEYWORDS = keyword
    config.SAVE_DATA_OPTION = "csv"
    config.LOGIN_TYPE = "qrcode"
    config.SAVE_LOGIN_STATE = True
    config.CRAWLER_TYPE = crawler_type
    config.START_PAGE = 1
    config.CRAWLER_MAX_NOTES_COUNT = max(1, min(100, int(args.max_count)))
    config.ENABLE_GET_COMMENTS = bool(args.with_comments)
    config.HEADLESS = bool(args.headless)

    print("开始启动抖音扫码登录爬虫...")
    print(f"采集模式: {'指定作品详情' if crawler_type == 'detail' else ('手动搜索监听' if not keyword else '关键词搜索')}")
    if keyword:
        print(f"关键词: {keyword} | 排序: {args.sort} | 最大条数: {config.CRAWLER_MAX_NOTES_COUNT}")
    if video_ids:
        print(f"目标作品 ID: {', '.join(video_ids)}")
    print(f"登录方式: 抖音 App 扫码登录（持久化目录 browser_data/dy_user_data_dir）")
    print(f"存储方式: CSV（data/douyin/） | 抓取评论: {'开启' if config.ENABLE_GET_COMMENTS else '关闭'}")

    crawler = DouYinCrawler()
    crawler.task_id = "local_task"
    crawler.user_id = "local_user"
    crawler.stop_event = asyncio.Event()
    crawler.init_config(
        platform="dy",
        login_type="qrcode",
        crawler_type=crawler_type,
        start_page=0,
        keyword=keyword,
        sort_type=args.sort,
        specified_id_list=video_ids,
    )
    await crawler.start()


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        asyncio.run(run_crawler(args))
        return 0
    except KeyboardInterrupt:
        print("\n已手动中断抖音爬虫。")
        return 130
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"抖音爬虫运行失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
