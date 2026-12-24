import asyncio
import os
import random
import urllib.parse
from asyncio import Task
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from playwright.async_api import (BrowserContext, BrowserType, Page,
                                  async_playwright)

import config
from base.base_crawler import AbstractCrawler
from proxy.proxy_ip_pool import IpInfoModel, create_ip_pool
from store import douyin as douyin_store
from tools import utils
from var import crawler_type_var

from .client import DOUYINClient
from .exception import DataFetchError
from .field import PublishTimeType, SearchSortType
from .login import DouYinLogin


class DouYinCrawler(AbstractCrawler):
    platform: str
    login_type: str
    crawler_type: str
    context_page: Page
    dy_client: DOUYINClient
    browser_context: BrowserContext

    def __init__(self) -> None:
        self.user_agent = (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
        self.index_url = "https://www.douyin.com"
        self.stop_event = asyncio.Event()
        self.specified_id_list: List[str] = []
        self._project_root = Path(__file__).resolve().parents[2]

    def init_config(
        self,
        platform: str,
        login_type: str,
        crawler_type: str,
        start_page: int,
        keyword: str,
        sort_type: str = "general",
        specified_id_list: Optional[List[str]] = None,
    ) -> None:
        self.platform = platform
        self.login_type = login_type
        self.crawler_type = crawler_type
        self.start_page = start_page
        self.keyword = keyword
        self.sort_type = sort_type
        self.specified_id_list = list(specified_id_list or [])

    async def _perform_qrcode_login(self) -> None:
        login_obj = DouYinLogin(
            login_type=self.login_type,
            login_phone="",
            browser_context=self.browser_context,
            context_page=self.context_page,
            cookie_str=config.COOKIES,
        )
        await login_obj.begin()
        await self.dy_client.update_cookies(browser_context=self.browser_context)

    async def start(self) -> None:
        playwright_proxy_format, httpx_proxy_format = None, None
        if config.ENABLE_IP_PROXY:
            ip_proxy_pool = await create_ip_pool(config.IP_PROXY_POOL_COUNT, enable_validate_ip=True)
            ip_proxy_info: IpInfoModel = await ip_proxy_pool.get_proxy()
            playwright_proxy_format, httpx_proxy_format = self.format_proxy_info(ip_proxy_info)

        async with async_playwright() as playwright:
            # Launch a browser context.
            chromium = playwright.chromium
            self.browser_context = await self.launch_browser(
                chromium,
                None,
                self.user_agent,
                headless=config.HEADLESS
            )
            # stealth.min.js 锚定到项目根目录，避免跨目录启动报错
            stealth_path = self._project_root / "libs" / "stealth.min.js"
            if stealth_path.is_file():
                await self.browser_context.add_init_script(path=str(stealth_path))
            existing_pages = self.browser_context.pages
            self.context_page = existing_pages[0] if existing_pages else await self.browser_context.new_page()
            try:
                await self.context_page.bring_to_front()
            except Exception:
                pass
            utils.logger.info(f"[DouYinCrawler.start] 正在打开抖音首页: {self.index_url} ...")
            try:
                await self.context_page.goto(self.index_url, wait_until="commit", timeout=30000)
            except Exception as nav_exc:
                utils.logger.warning(f"[DouYinCrawler.start] 首页初始连接较慢（{nav_exc}），继续等待渲染...")

            # 等待抖音首次 1574B JS 安全跳转壳完成二次跳转并渲染出主页面
            for _ in range(15):
                try:
                    html_len = len(await self.context_page.content())
                    if html_len > 5000:
                        break
                except Exception:
                    pass
                await asyncio.sleep(1)
            await asyncio.sleep(1.5)

            self.dy_client = await self.create_douyin_client(httpx_proxy_format)
            try:
                if not await self.dy_client.pong(browser_context=self.browser_context):
                    await self._perform_qrcode_login()
                crawler_type_var.set(self.crawler_type)
                if self.crawler_type == "search":
                    await self.search()
                elif self.crawler_type == "detail":
                    await self.get_specified_awemes()
            finally:
                await self.dy_client.close()
                await self.close()

            utils.logger.info("[DouYinCrawler.start] Douyin Crawler finished ...")

    async def search(self) -> None:
        utils.logger.info("[DouYinCrawler.search] Begin search douyin keywords")
        
        # If no keyword provided, enter manual mode
        if not self.keyword:
             await self.manual_search_loop()
             return

        # Determine sort type for configured keywords
        sort_type_enum = SearchSortType.GENERAL
        if hasattr(self, 'sort_type'):
            if self.sort_type == "most_like":
                sort_type_enum = SearchSortType.MOST_LIKE
            elif self.sort_type == "latest":
                sort_type_enum = SearchSortType.LATEST

        for keyword in self.keyword.split(","):
            await self.crawl_keyword(keyword, sort_type_enum)

    async def manual_search_loop(self):
        utils.logger.info("[DouYinCrawler.manual_search_loop] Waiting for user to search in browser...")
        last_url = ""
        while not self.stop_event.is_set():
            current_url = self.context_page.url
            if "/search/" in current_url and current_url != last_url:
                # Parse URL
                try:
                    parsed = urllib.parse.urlparse(current_url)
                    path_parts = parsed.path.split("/search/")
                    if len(path_parts) > 1:
                        raw_keyword = path_parts[1]
                        keyword = urllib.parse.unquote(raw_keyword)
                        
                        # Parse sort_type from query
                        query_params = urllib.parse.parse_qs(parsed.query)
                        sort_type_val = query_params.get("sort_type", ["0"])[0]
                        
                        sort_type_enum = SearchSortType.GENERAL
                        if sort_type_val == "2":
                            sort_type_enum = SearchSortType.MOST_LIKE
                        elif sort_type_val == "1":
                            sort_type_enum = SearchSortType.LATEST
                            
                        utils.logger.info(f"[Manual Mode] Detected search: {keyword}, sort: {sort_type_enum}")
                        
                        await self.crawl_keyword(keyword, sort_type_enum)
                        last_url = current_url
                        utils.logger.info("[Manual Mode] Finished. Waiting for new search...")
                except Exception as e:
                    utils.logger.error(f"[Manual Mode] Error parsing URL: {e}")
            
            await asyncio.sleep(2)

    async def crawl_keyword(self, keyword: str, sort_type_enum: SearchSortType):
        utils.logger.info(f"[DouYinCrawler.search] Current keyword: {keyword}, sort_type: {sort_type_enum}")
        dy_limit_count = 10
        if config.CRAWLER_MAX_NOTES_COUNT < dy_limit_count:
            config.CRAWLER_MAX_NOTES_COUNT = dy_limit_count
        
        start_page = self.start_page
        aweme_list: List[str] = []
        page = 0
        relogin_tried = False
        while (page - start_page + 1) * dy_limit_count <= config.CRAWLER_MAX_NOTES_COUNT:
            if page < start_page:
                utils.logger.info(f"[DouYinCrawler.search] Skip {page}")
                page += 1
                continue
            try:
                posts_res = await self.dy_client.search_info_by_keyword(keyword=keyword,
                                                                        offset=page * dy_limit_count,
                                                                        sort_type=sort_type_enum,
                                                                        publish_time=PublishTimeType.UNLIMITED
                                                                        )
            except DataFetchError:
                if not relogin_tried and self.login_type == "qrcode":
                    relogin_tried = True
                    utils.logger.warning(f"[DouYinCrawler.search] 搜索请求失败，怀疑本地登录态已过期，自动唤起扫码重新登录...")
                    await self._perform_qrcode_login()
                    continue
                utils.logger.error(f"[DouYinCrawler.search] search douyin keyword: {keyword} failed")
                break

            if "data" not in posts_res or not posts_res.get("data"):
                if not relogin_tried and self.login_type == "qrcode" and page == start_page:
                    relogin_tried = True
                    utils.logger.warning(
                        f"[DouYinCrawler.search] 搜索返回空数据（keys={list(posts_res.keys())}），自动唤起扫码重新登录并重试..."
                    )
                    await self._perform_qrcode_login()
                    continue
                utils.logger.error(f"[DouYinCrawler.search] search douyin keyword: {keyword} failed，账号也许被风控或未登录。Response keys: {posts_res.keys()}")
                break

            page += 1
            data_list = posts_res.get("data")
            utils.logger.info(f"[DouYinCrawler.search] Received data length: {len(data_list) if data_list else 0}")

            for post_item in data_list:
                try:
                    aweme_info: Dict = post_item.get("aweme_info") or \
                                       post_item.get("aweme_mix_info", {}).get("mix_items")[0]
                except (TypeError, IndexError, AttributeError) as e:
                    utils.logger.warning(f"[DouYinCrawler.search] Parse item failed: {e}. Item keys: {post_item.keys() if isinstance(post_item, dict) else 'Not a dict'}")
                    continue
                if not aweme_info:
                    utils.logger.warning(f"[DouYinCrawler.search] No aweme_info found in item. Keys: {post_item.keys()}")
                    continue
                aweme_list.append(aweme_info.get("aweme_id", ""))
                await douyin_store.update_douyin_aweme(aweme_item=aweme_info)
        utils.logger.info(f"[DouYinCrawler.search] keyword:{keyword}, aweme_list:{aweme_list}")
        await self.batch_get_note_comments(aweme_list)

    async def get_specified_awemes(self):
        """按指定作品 ID 列表抓取视频详情（必要时抓取评论）。"""
        id_list = list(self.specified_id_list or getattr(config, "N_DY_SPECIFIED_ID_LIST", []))
        if not id_list:
            utils.logger.warning("[DouYinCrawler.get_specified_awemes] 未提供待抓取的视频 ID 列表。")
            return
        semaphore = asyncio.Semaphore(config.MAX_CONCURRENCY_NUM)
        task_list = [
            self.get_aweme_detail(aweme_id=aweme_id, semaphore=semaphore) for aweme_id in id_list
        ]
        aweme_details = await asyncio.gather(*task_list)
        for aweme_detail in aweme_details:
            if aweme_detail is not None:
                await douyin_store.update_douyin_aweme(aweme_detail)
        await self.batch_get_note_comments(id_list)

    async def get_aweme_detail(self, aweme_id: str, semaphore: asyncio.Semaphore) -> Any:
        """Get note detail"""
        async with semaphore:
            try:
                return await self.dy_client.get_video_by_id(aweme_id)
            except DataFetchError as ex:
                utils.logger.error(f"[DouYinCrawler.get_aweme_detail] Get aweme detail error: {ex}")
                return None
            except KeyError as ex:
                utils.logger.error(f"[DouYinCrawler.get_aweme_detail] have not fund note detail aweme_id:{aweme_id}, err: {ex}")
                return None

    async def batch_get_note_comments(self, aweme_list: List[str]) -> None:
        if not config.ENABLE_GET_COMMENTS:
            utils.logger.info(f"[DouYinCrawler.batch_get_note_comments] Crawling comment mode is not enabled")
            return

        task_list: List[Task] = []
        semaphore = asyncio.Semaphore(config.MAX_CONCURRENCY_NUM)
        for aweme_id in aweme_list:
            utils.logger.info(f"[DouYinCrawler.batch_get_note_comments] Crawling comment awame_id: {aweme_id}")
            task = asyncio.create_task(
                self.get_comments(aweme_id, semaphore), name=aweme_id)
            task_list.append(task)
        if len(task_list) > 0:
            await asyncio.wait(task_list)

    async def get_comments(self, aweme_id: str, semaphore: asyncio.Semaphore) -> None:
        async with semaphore:
            if self.stop_event.is_set():
                utils.logger.info(
                    f"[DOUYINClient.get_aweme_all_comments] Stop event triggered, stopping crawler for aweme_id: {aweme_id}")
                return  # 如果停止信号已经设置，停止当前操作

            try:
                # 将关键词列表传递给 get_aweme_all_comments 方法
                await self.dy_client.get_aweme_all_comments(
                    aweme_id=aweme_id,
                    crawl_interval=random.random(),
                    callback=douyin_store.batch_update_dy_aweme_comments,
                )
                utils.logger.info(f"[DouYinCrawler.get_comments] aweme_id: {aweme_id} comments have all been obtained and filtered ...")
            except DataFetchError as e:
                utils.logger.error(f"[DouYinCrawler.get_comments] aweme_id: {aweme_id} get comments failed, error: {e}")

    @staticmethod
    def format_proxy_info(ip_proxy_info: IpInfoModel) -> Tuple[Optional[Dict], Optional[Dict]]:
        """format proxy info for playwright and httpx"""
        playwright_proxy = {
            "server": f"{ip_proxy_info.protocol}{ip_proxy_info.ip}:{ip_proxy_info.port}",
            "username": ip_proxy_info.user,
            "password": ip_proxy_info.password,
        }
        httpx_proxy = {
            f"{ip_proxy_info.protocol}": f"http://{ip_proxy_info.user}:{ip_proxy_info.password}@{ip_proxy_info.ip}:{ip_proxy_info.port}"
        }
        return playwright_proxy, httpx_proxy

    async def create_douyin_client(self, httpx_proxy: Optional[str]) -> DOUYINClient:
        """Create douyin client"""
        cookie_str, cookie_dict = utils.convert_cookies(await self.browser_context.cookies())  # type: ignore
        douyin_client = DOUYINClient(
            proxies=httpx_proxy,
            headers={
                "User-Agent": self.user_agent,
                "Cookie": cookie_str,
                "Host": "www.douyin.com",
                "Origin": "https://www.douyin.com/",
                "Referer": "https://www.douyin.com/",
                "Content-Type": "application/json;charset=UTF-8"
            },
            playwright_page=self.context_page,
            cookie_dict=cookie_dict,
            task_id=self.task_id,
            user_id=self.user_id,
            stop_event=self.stop_event,
        )
        return douyin_client

    async def launch_browser(
            self,
            chromium: BrowserType,
            playwright_proxy: Optional[Dict],
            user_agent: Optional[str],
            headless: bool = True
    ) -> BrowserContext:
        """Launch browser and create browser context"""
        launch_args = ["--start-maximized", "--disable-blink-features=AutomationControlled"] if not headless else ["--disable-blink-features=AutomationControlled"]
        if config.SAVE_LOGIN_STATE:
            user_data_dir = str(
                self._project_root / "browser_data" / (config.USER_DATA_DIR % self.platform)
            )  # type: ignore
            for channel_opt in ("chrome", None):
                try:
                    kwargs: Dict[str, Any] = dict(
                        user_data_dir=user_data_dir,
                        accept_downloads=True,
                        headless=headless,
                        proxy=playwright_proxy,  # type: ignore
                        viewport={"width": 1440, "height": 900},
                        user_agent=user_agent,
                        args=launch_args,
                    )
                    if channel_opt:
                        kwargs["channel"] = channel_opt
                    return await chromium.launch_persistent_context(**kwargs)
                except Exception as exc:
                    if channel_opt is None:
                        raise
                    utils.logger.warning(f"[DouYinCrawler.launch_browser] 系统 Chrome 启动失败，回退内置 Chromium: {exc}")
        else:
            browser = await chromium.launch(headless=headless, proxy=playwright_proxy, args=launch_args)  # type: ignore
            browser_context = await browser.new_context(
                viewport={"width": 1440, "height": 900},
                user_agent=user_agent
            )
            return browser_context

    async def close(self) -> None:
        """Close browser context"""
        await self.browser_context.close()
        utils.logger.info("[DouYinCrawler.close] Browser context closed ...")
