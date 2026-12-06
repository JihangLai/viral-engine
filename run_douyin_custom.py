import asyncio
import sys
import argparse
import config
from media_platform.douyin.core import DouYinCrawler
from base.base_crawler import AbstractCrawler

# 解析命令行参数
parser = argparse.ArgumentParser(description="Douyin Crawler")
parser.add_argument("keyword", nargs="?", type=str, help="Search keyword (optional)")
parser.add_argument("--manual", action="store_true", help="Enable manual search mode")
args = parser.parse_args()

# 获取关键词逻辑
if args.manual:
    KEYWORD = "" # 空字符串表示手动模式
elif args.keyword:
    KEYWORD = args.keyword
else:
    # 提示用户输入，如果用户直接回车则使用默认值
    print("未提供参数，进入交互模式。")
    user_input = input("请输入搜索关键词 (直接回车可进入浏览器手动搜索模式): ").strip()
    KEYWORD = user_input if user_input else "" # 空字符串表示手动模式

# 临时修改配置
config.PLATFORM = "dy"
config.KEYWORDS = KEYWORD
config.SAVE_DATA_OPTION = "csv" # 强制使用 CSV，避免数据库问题
config.LOGIN_TYPE = "cookie"
config.CRAWLER_TYPE = "search"
config.START_PAGE = 1
config.ENABLE_GET_COMMENTS = True # 开启评论爬取
config.HEADLESS = True  # 无头模式，避免浏览器窗口被关闭

async def run():
    print(f"开始运行抖音爬虫...")
    print(f"关键词: {KEYWORD}")
    print(f"存储方式: {config.SAVE_DATA_OPTION}")
    print(f"排序方式: 最多点赞 (most_like)")
    
    crawler = DouYinCrawler()
    
    # 手动初始化必要的属性，避免 AttributeError
    crawler.task_id = "local_task"
    crawler.user_id = "local_user"
    crawler.stop_event = asyncio.Event()

    crawler.init_config(
        platform="dy",
        login_type="qrcode",
        crawler_type="search",
        start_page=0, # 从第0页开始
        keyword=KEYWORD,
        sort_type="most_like" # 使用热度排序
    )
    await crawler.start()

if __name__ == "__main__":
    try:
        asyncio.run(run())
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Error: {e}")
