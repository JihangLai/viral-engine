import asyncio
import copy
import inspect
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import execjs
import httpx
from playwright.async_api import BrowserContext, Page

from base.base_crawler import AbstractApiClient
from tools import utils
from var import request_keyword_var

from .exception import *
from .field import *


class DOUYINClient(AbstractApiClient):
    def __init__(
            self,
            timeout=30,
            proxies=None,
            *,
            headers: Dict,
            playwright_page: Optional[Page],
            cookie_dict: Dict,
            task_id: str,
            user_id: str,
            stop_event: asyncio.Event  # 添加 stop_event
    ):
        self.proxies = proxies
        self.timeout = timeout
        self.headers = headers
        self._host = "https://www.douyin.com"
        self.playwright_page = playwright_page
        self.cookie_dict = cookie_dict
        self.task_id = task_id
        self.user_id = user_id
        self.stop_event = stop_event # 保存stop_event
        # 预编译 JS 签名脚本（锚定项目根目录，避免跨目录启动找不到文件）
        js_path = Path(__file__).resolve().parents[2] / "libs" / "douyin.js"
        with open(js_path, "r", encoding="utf-8") as js_file:
            self._douyin_js_obj = execjs.compile(js_file.read())
        # 持久化 HTTP 客户端（兼容 httpx 0.24~0.27 的 proxies 与 httpx>=0.28 的 proxy 参数）
        proxy = self.proxies.get("http://") if self.proxies and isinstance(self.proxies, dict) else self.proxies
        if isinstance(proxy, dict):
            proxy = proxy.get("http") or proxy.get("https")
        client_kwargs: Dict[str, Any] = {"timeout": self.timeout}
        if proxy:
            init_params = inspect.signature(httpx.AsyncClient.__init__).parameters
            if "proxy" in init_params:
                client_kwargs["proxy"] = proxy
            else:
                client_kwargs["proxies"] = proxy
        self._http_client = httpx.AsyncClient(**client_kwargs)

    async def __process_req_params(self, params: Optional[Dict] = None, headers: Optional[Dict] = None):
        if not params:
            return
        headers = headers or self.headers
        local_storage: Dict = await self.playwright_page.evaluate("() => window.localStorage")  # type: ignore
        douyin_js_obj = self._douyin_js_obj
        common_params = {
            "device_platform": "webapp",
            "aid": "6383",
            "channel": "channel_pc_web",
            "cookie_enabled": "true",
            "browser_language": "zh-CN",
            "browser_platform": "Win32",
            "browser_name": "Firefox",
            "browser_version": "110.0",
            "browser_online": "true",
            "engine_name": "Gecko",
            "os_name": "Windows",
            "os_version": "10",
            "engine_version": "109.0",
            "platform": "PC",
            "screen_width": "1920",
            "screen_height": "1200",
            # " webid": douyin_js_obj.call("get_web_id"),
            "msToken": local_storage.get("xmst", ""),
            # "msToken": "abL8SeUTPa9-EToD8qfC7toScSADxpg6yLh2dbNcpWHzE0bT04txM_4UwquIcRvkRb9IU8sifwgM1Kwf1Lsld81o9Irt2_yNyUbbQPSUO8EfVlZJ_78FckDFnwVBVUVK",
        }
        params.update(common_params)
        query = '&'.join([f'{k}={v}' for k, v in params.items()])
        x_bogus = douyin_js_obj.call('sign', query, headers["User-Agent"])
        params["X-Bogus"] = x_bogus
        # print(x_bogus, query)

    async def request(self, method, url, **kwargs):
        response = await self._http_client.request(
            method, url, timeout=self.timeout,
            **kwargs
        )
        try:
            return response.json()
        except Exception as e:
            raise DataFetchError(f"{e}, {response.text}")

    async def close(self):
        """关闭 HTTP 客户端，释放连接。"""
        await self._http_client.aclose()

    async def get(self, uri: str, params: Optional[Dict] = None, headers: Optional[Dict] = None):
        await self.__process_req_params(params, headers)
        headers = headers or self.headers
        return await self.request(method="GET", url=f"{self._host}{uri}", params=params, headers=headers)

    async def post(self, uri: str, data: dict, headers: Optional[Dict] = None):
        await self.__process_req_params(data, headers)
        headers = headers or self.headers
        return await self.request(method="POST", url=f"{self._host}{uri}", data=data, headers=headers)

    async def pong(self, browser_context: BrowserContext) -> bool:
        """真实核验抖音登录态是否仍有效（同时检查未过期 sessionid 与页面是否弹出登录框/显示登录按钮）。"""
        now_ts = time.time()
        raw_cookies = await browser_context.cookies()
        valid_session = False
        for ck in raw_cookies:
            name = str(ck.get("name") or "")
            val = str(ck.get("value") or "").strip()
            exp = ck.get("expires")
            if name in ("sessionid", "sessionid_ss") and val:
                if exp is None or exp <= 0 or float(exp) > now_ts + 60:
                    valid_session = True
                    break
        if not valid_session:
            utils.logger.info("[DOUYINClient.pong] 本地无有效未过期 sessionid，需要扫码登录。")
            return False

        # 二次核验页面真实 DOM 状态：若页面已弹出扫码/登录框或右上角仍为「登录」按钮，说明旧 Cookie 已在服务端失效
        if self.playwright_page is not None:
            try:
                dom_state = await self.playwright_page.evaluate(
                    """() => {
                        const isVisible = (el) => {
                            if (!el) return false;
                            const st = window.getComputedStyle(el);
                            if (!st || st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) === 0) return false;
                            const r = el.getBoundingClientRect();
                            return r.width > 10 && r.height > 10;
                        };
                        const loginDialog = document.querySelector("[id*='login-pannel'], [id*='login-full-panel'], [class*='web-login']");
                        const hasDialog = isVisible(loginDialog);
                        const btns = Array.from(document.querySelectorAll('button, a, p, span'));
                        const hasLoginBtn = btns.some(el => {
                            const t = (el.textContent || '').trim();
                            if (t !== '登录') return false;
                            const r = el.getBoundingClientRect();
                            return isVisible(el) && r.top >= 0 && r.top <= 120 && r.width <= 160;
                        });
                        const hasScanText = Array.from(document.querySelectorAll('div, p, span, h1, h2, h3')).some(el => {
                            const t = (el.textContent || '').trim();
                            return (t === '扫码登录' || t.includes('打开抖音App') || t.includes('扫码登录更安全')) && isVisible(el);
                        });
                        return { hasDialog, hasLoginBtn, hasScanText };
                    }"""
                )
                if isinstance(dom_state, dict) and (
                    dom_state.get("hasDialog") or dom_state.get("hasLoginBtn") or dom_state.get("hasScanText")
                ):
                    utils.logger.info(
                        f"[DOUYINClient.pong] 检测到页面处于未登录/需扫码状态（{dom_state}），本地旧 Cookie 已失效，切换为重新扫码登录。"
                    )
                    return False
            except Exception as exc:
                utils.logger.warning(f"[DOUYINClient.pong] 页面登录态 DOM 检查异常（继续按 Cookie 判定）: {exc}")

        return True

    async def update_cookies(self, browser_context: BrowserContext):
        cookie_str, cookie_dict = utils.convert_cookies(await browser_context.cookies())
        self.headers["Cookie"] = cookie_str
        self.cookie_dict = cookie_dict

    async def search_info_by_keyword(
            self,
            keyword: str,
            offset: int = 0,
            search_channel: SearchChannelType = SearchChannelType.GENERAL,
            sort_type: SearchSortType = SearchSortType.GENERAL,
            publish_time: PublishTimeType = PublishTimeType.UNLIMITED
    ):
        """
        DouYin Web Search API
        :param keyword:
        :param offset:
        :param search_channel:
        :param sort_type:
        :param publish_time: ·
        :return:
        """
        params = {
            "keyword": keyword,
            "search_channel": search_channel.value,
            "sort_type": sort_type.value,
            "publish_time": publish_time.value,
            "search_source": "normal_search",
            "query_correct_type": "1",
            "is_filter_search": "0",
            "offset": offset,
            "count": 10  # must be set to 10
        }
        referer_url = "https://www.douyin.com/search/" + keyword
        referer_url += f"?publish_time={publish_time.value}&sort_type={sort_type.value}&type=general"

        if self.playwright_page:
            try:
                page_params = copy.deepcopy(params)
                await self.__process_req_params(page_params, self.headers)
                query = '&'.join([f'{k}={v}' for k, v in page_params.items()])
                url = f"{self._host}/aweme/v1/web/general/search/single/?{query}"
                utils.logger.info(f"[DOUYINClient] Fetching via Playwright: {url}")
                
                # Encode referer if needed, but usually fetch handles it. 
                # Keeping it consistent with httpx path:
                quoted_referer = urllib.parse.quote(referer_url, safe=':/')
                
                js_code = f"""
                async () => {{
                    const response = await fetch("{url}", {{
                        method: "GET",
                        headers: {{
                            "Referer": "{quoted_referer}",
                            "User-Agent": "{self.headers.get('User-Agent')}"
                        }}
                    }});
                    return await response.json();
                }}
                """
                return await self.playwright_page.evaluate(js_code)
            except Exception as e:
                utils.logger.error(f"[DOUYINClient] Playwright fetch failed: {e}, falling back to httpx")

        headers = copy.copy(self.headers)
        headers["Referer"] = urllib.parse.quote(referer_url, safe=':/')
        return await self.get("/aweme/v1/web/general/search/single/", params, headers=headers)

    async def get_video_by_id(self, aweme_id: str) -> Any:
        """
        DouYin Video Detail API（优先走 Playwright 同源 fetch 携带浏览器 Uifid 与登录指纹）
        """
        params = {
            "aweme_id": aweme_id
        }
        if self.playwright_page:
            try:
                page_params = copy.deepcopy(params)
                await self.__process_req_params(page_params, self.headers)
                query = '&'.join([f'{k}={v}' for k, v in page_params.items()])
                url = f"{self._host}/aweme/v1/web/aweme/detail/?{query}"
                utils.logger.info(f"[DOUYINClient] Fetching detail via Playwright: {url}")
                js_code = """
                async (targetUrl) => {
                    const response = await fetch(targetUrl, {
                        method: "GET",
                        credentials: "include"
                    });
                    return await response.json();
                }
                """
                res = await self.playwright_page.evaluate(js_code, url)
                if isinstance(res, dict) and res.get("aweme_detail"):
                    return res.get("aweme_detail", {})
            except Exception as e:
                utils.logger.warning(f"[DOUYINClient] Playwright detail fetch failed: {e}, falling back to httpx")

        headers = copy.copy(self.headers)
        headers.pop("Origin", None)
        res = await self.get("/aweme/v1/web/aweme/detail/", params, headers)
        return res.get("aweme_detail", {})

    async def get_aweme_comments(self, aweme_id: str, cursor: int = 0):
        """get note comments

        """
        uri = "/aweme/v1/web/comment/list/"
        params = {
            "aweme_id": aweme_id,
            "cursor": cursor,
            "count": 20,
            "item_type": 0
        }
        keywords = request_keyword_var.get()
        referer_url = "https://www.douyin.com/search/" + keywords + '?aid=3a3cec5a-9e27-4040-b6aa-ef548c2c1138&publish_time=0&sort_type=0&source=search_history&type=general'
        headers = copy.copy(self.headers)
        headers["Referer"] = urllib.parse.quote(referer_url, safe=':/')
        return await self.get(uri, params)

    async def get_aweme_all_comments(
            self,
            aweme_id: str,
            crawl_interval: float = 1.0,
            is_fetch_sub_comments=False,
            callback: Optional[Callable] = None,
    ):
        """
        获取帖子的所有评论，包括子评论
        :param aweme_id: 帖子ID
        :param crawl_interval: 抓取间隔
        :param is_fetch_sub_comments: 是否抓取子评论
        :param callback: 回调函数，用于处理抓取到的评论
        :return: 评论列表
        """
        result = []
        comments_has_more = 1
        comments_cursor = 0
        while comments_has_more:
            # 在每次抓取前检查 stop_event
            if self.stop_event.is_set():
                utils.logger.info(
                    f"[DOUYINClient.get_aweme_all_comments] Stop event triggered, stopping crawler for aweme_id: {aweme_id}")
                break  # 如果 stop_event 被触发，停止抓取

            comments_res = await self.get_aweme_comments(aweme_id, comments_cursor)
            comments_has_more = comments_res.get("has_more", 0)
            comments_cursor = comments_res.get("cursor", 0)
            comments = comments_res.get("comments", [])
            if not comments:
                continue
            result.extend(comments)
            if callback:  # 如果有回调函数，就执行回调函数
                await callback(aweme_id, comments, self.task_id, self.user_id)

            await asyncio.sleep(crawl_interval)
            if not is_fetch_sub_comments:
                continue
            # todo fetch sub comments
        return result
