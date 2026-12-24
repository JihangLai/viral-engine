import asyncio
import base64
import functools
import sys
from pathlib import Path
from typing import Optional

import redis
from playwright.async_api import BrowserContext, Page
from playwright.async_api import TimeoutError as PlaywrightTimeoutError
from tenacity import (RetryError, retry, retry_if_result, stop_after_attempt,
                      wait_fixed)

import config
from base.base_crawler import AbstractLogin
from tools import utils


class DouYinLogin(AbstractLogin):

    def __init__(self,
                 login_type: str,
                 browser_context: BrowserContext, # type: ignore
                 context_page: Page, # type: ignore
                 login_phone: Optional[str] = "",
                 cookie_str: Optional[str] = ""
                 ):
        self.login_type = login_type
        self.browser_context = browser_context
        self.context_page = context_page
        self.login_phone = login_phone
        self.scan_qrcode_time = 60
        self.cookie_str = cookie_str
        self._stale_sessions: set[str] = set()

    async def _snapshot_stale_sessions(self) -> None:
        """记录进入扫码流程前浏览器内残存的旧（已失效）sessionid，防止被旧 Cookie 误判为刚登录成功而秒退。"""
        try:
            current_cookie = await self.browser_context.cookies()
            _, cookie_dict = utils.convert_cookies(current_cookie)
            for k in ("sessionid", "sessionid_ss"):
                val = str(cookie_dict.get(k) or "").strip()
                if val:
                    self._stale_sessions.add(val)
        except Exception:
            pass

    async def begin(self):
        """
            Start login douyin website
            滑块中间页面的验证准确率不太OK... 如果没有特俗要求，建议不开抖音登录，或者使用cookies登录
        """
        # 先记录当前已失效的旧 sessionid，避免 wait_for_login_with_qr_refresh 第 0 秒被旧 Cookie 骗过直接退出
        await self._snapshot_stale_sessions()

        # popup login dialog
        await self.popup_login_dialog()

        # select login type
        if self.login_type == "qrcode":
            await self.login_by_qrcode()
        elif self.login_type == "phone":
            await self.login_by_mobile()
        elif self.login_type == "cookie":
            await self.login_by_cookies()
        else:
            raise ValueError("[DouYinLogin.begin] Invalid Login Type Currently only supported qrcode or phone or cookie ...")

        # 如果页面重定向到滑动验证码页面，需要再次滑动滑块
        # await asyncio.sleep(120)
        # current_page_title = await self.context_page.title()
        # if "验证码中间页" in current_page_title:
        #     await self.check_page_display_slider(move_step=3, slider_level="hard")

        # 等待用户完成登录并检查登录态（每 3 秒自动刷新一次前端二维码预览）
        utils.logger.info("[DouYinLogin.begin] 等待抖音扫码登录确认（请使用抖音 App 扫码，前端二维码每 3 秒自动刷新）...")
        qr_file = Path(__file__).resolve().parents[2] / "data" / "extracted_frames" / "login_qrcode.png"
        try:
            await self.wait_for_login_with_qr_refresh(qr_file=qr_file, timeout_sec=180)
            utils.logger.info("[DouYinLogin.begin] 检测到抖音登录成功！")
        except TimeoutError:
            utils.logger.error("[DouYinLogin.begin] 等待扫码登录超时（180秒内未检测到登录态），请重新运行并完成扫码。")
            raise
        finally:
            try:
                if qr_file.is_file():
                    qr_file.unlink()
            except Exception:
                pass

        # 登录后稍作等待确保页面 Cookie 与会话落稳
        wait_redirect_seconds = 3
        utils.logger.info(f"[DouYinLogin.begin] 登录成功，等待 {wait_redirect_seconds} 秒完成会话同步...")
        await asyncio.sleep(wait_redirect_seconds)

    async def _is_logged_in(self) -> bool:
        current_cookie = await self.browser_context.cookies()
        _, cookie_dict = utils.convert_cookies(current_cookie)
        sid = str(cookie_dict.get("sessionid") or "").strip()
        sid_ss = str(cookie_dict.get("sessionid_ss") or "").strip()

        # 必须是扫码后新拿到的 sessionid/sessionid_ss（排除进入登录前已失效的旧 Cookie）
        has_fresh_session = (bool(sid) and sid not in self._stale_sessions) or (
            bool(sid_ss) and sid_ss not in self._stale_sessions
        )
        if not has_fresh_session:
            # 若无 stale 基线且未出现登录弹窗，兼容纯 LOGIN_STATUS=1 场景
            if not self._stale_sessions and cookie_dict.get("LOGIN_STATUS") == "1" and (sid or sid_ss):
                has_fresh_session = True
            else:
                return False

        # 再确认扫码弹窗已关闭，避免扫码刚触发中途误判
        try:
            still_in_dialog = await self.context_page.evaluate(
                """() => {
                    const isVisible = (el) => {
                        if (!el) return false;
                        const st = window.getComputedStyle(el);
                        if (!st || st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) === 0) return false;
                        const r = el.getBoundingClientRect();
                        return r.width > 10 && r.height > 10;
                    };
                    const dlg = document.querySelector("[id*='login-pannel'], [id*='login-full-panel'], [class*='web-login']");
                    return isVisible(dlg);
                }"""
            )
            if still_in_dialog:
                return False
        except Exception:
            pass
        return True

    async def wait_for_login_with_qr_refresh(self, qr_file: Path, timeout_sec: int = 180) -> None:
        """轮询登录态，同时在等待期间每 3 秒刷新一次二维码/登录页截图供前端实时扫码。"""
        for elapsed in range(max(10, int(timeout_sec))):
            if await self._is_logged_in():
                return
            if self.login_type == "qrcode" and elapsed > 0 and elapsed % 3 == 0:
                await self._capture_qrcode_snapshot(qr_file)
            await asyncio.sleep(1)
        raise TimeoutError("等待抖音扫码登录超时（180秒内未检测到登录态），请重新运行并完成扫码。")

    @retry(stop=stop_after_attempt(180), wait=wait_fixed(1), retry=retry_if_result(lambda value: value is False))
    async def check_login_state(self):
        """轮询浏览器 Cookie 判断是否已完成扫码登录（兼容 sessionid / sessionid_ss / LOGIN_STATUS）。"""
        return await self._is_logged_in()

    async def popup_login_dialog(self):
        """快速唤起抖音登录弹窗并切换到扫码登录（总耗时控制在 3~5 秒内）。"""
        dialog_selector = (
            "xpath=//div[contains(@id, 'login-pannel')] | "
            "//div[contains(@id, 'login-full-panel')] | "
            "//div[contains(@class, 'web-login')] | "
            "//*[contains(text(), '扫码登录')]"
        )
        try:
            await self.context_page.wait_for_selector(dialog_selector, timeout=3000)
            utils.logger.info("[DouYinLogin.popup_login_dialog] 检测到抖音登录弹窗已弹出。")
        except Exception:
            utils.logger.info("[DouYinLogin.popup_login_dialog] 登录框未自动弹出，正在自动点击页面「登录」按钮...")
            clicked = False
            for sel in (
                "button:has-text('登录')",
                "xpath=//p[normalize-space(text())='登录']",
                "xpath=//span[normalize-space(text())='登录']",
                "xpath=//a[normalize-space(text())='登录']",
                "xpath=//*[contains(@class, 'login') and contains(text(), '登录')]",
            ):
                try:
                    loc = self.context_page.locator(sel).first
                    if await loc.is_visible(timeout=1200):
                        await loc.click(timeout=2000)
                        clicked = True
                        utils.logger.info(f"[DouYinLogin.popup_login_dialog] 已点击登录按钮: {sel}")
                        await asyncio.sleep(1.5)
                        break
                except Exception:
                    continue
            if not clicked:
                utils.logger.info("[DouYinLogin.popup_login_dialog] 未匹配到登录按钮，尝试直接导航至抖音登录触发页...")
                try:
                    await self.context_page.goto("https://www.douyin.com/user/self", wait_until="domcontentloaded", timeout=20000)
                    await asyncio.sleep(2)
                except Exception:
                    pass

        # 若登录框默认停留在短信/密码登录，尝试切到「扫码登录」
        for tab_sel in ("xpath=//*[contains(text(), '扫码登录')]", "xpath=//*[contains(@class, 'qrcode-icon')]"):
            try:
                loc = self.context_page.locator(tab_sel).first
                if await loc.is_visible(timeout=1000):
                    await loc.click(timeout=1500)
                    await asyncio.sleep(1)
                    break
            except Exception:
                continue

    async def _extract_qrcode_b64_fast(self) -> Optional[str]:
        """0.1 秒内从当前 DOM 极速提取抖音扫码二维码（支持 img base64 与 canvas）。"""
        js = """() => {
            const imgs = Array.from(document.querySelectorAll('img'));
            for (const img of imgs) {
                const src = img.getAttribute('src') || '';
                const rect = img.getBoundingClientRect();
                const isSquare = rect.width >= 90 && rect.width <= 380 && Math.abs(rect.width - rect.height) <= 25;
                if (src.startsWith('data:image/') && isSquare) {
                    return src;
                }
            }
            const canvases = Array.from(document.querySelectorAll('canvas'));
            for (const c of canvases) {
                const rect = c.getBoundingClientRect();
                const isSquare = rect.width >= 90 && rect.width <= 380 && Math.abs(rect.width - rect.height) <= 25;
                if (isSquare) {
                    try { return c.toDataURL('image/png'); } catch (e) {}
                }
            }
            return '';
        }"""
        try:
            data_url = await self.context_page.evaluate(js)
            if isinstance(data_url, str) and data_url.startswith("data:image/"):
                return data_url
        except Exception:
            pass
        return None

    async def _capture_qrcode_snapshot(self, qr_out: Path) -> bool:
        """极速保存当前抖音二维码（优先精准二维码图，兜底整页实时截图）供前端直接扫码。"""
        qr_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = qr_out.with_suffix(".tmp.png")
        try:
            b64_url = await self._extract_qrcode_b64_fast()
            if b64_url:
                raw_b64 = b64_url.split(",", 1)[-1]
                tmp_out.write_bytes(base64.b64decode(raw_b64))
                tmp_out.replace(qr_out)
                return True
            await self.context_page.screenshot(path=str(tmp_out), full_page=False, timeout=5000, animations="disabled")
            tmp_out.replace(qr_out)
            return True
        except Exception:
            return False

    async def login_by_qrcode(self):
        utils.logger.info("[DouYinLogin.login_by_qrcode] 正在极速捕获抖音登录二维码...")
        qr_out = Path(__file__).resolve().parents[2] / "data" / "extracted_frames" / "login_qrcode.png"
        ok = await self._capture_qrcode_snapshot(qr_out)
        if ok:
            utils.logger.info("[DouYinLogin.login_by_qrcode] 已将抖音扫码画面同步到前端工作台，请直接用抖音 App 扫码登录！")
        else:
            utils.logger.info("[DouYinLogin.login_by_qrcode] 请在弹出的浏览器窗口中使用抖音 App 扫码登录。")
        await asyncio.sleep(1)

    async def login_by_mobile(self):
        utils.logger.info("[DouYinLogin.login_by_mobile] Begin login douyin by mobile ...")
        mobile_tap_ele = self.context_page.locator("xpath=//li[text() = '验证码登录']")
        await mobile_tap_ele.click()
        await self.context_page.wait_for_selector("xpath=//article[@class='web-login-mobile-code']")
        mobile_input_ele = self.context_page.locator("xpath=//input[@placeholder='手机号']")
        await mobile_input_ele.fill(self.login_phone)
        await asyncio.sleep(0.5)
        send_sms_code_btn = self.context_page.locator("xpath=//span[text() = '获取验证码']")
        await send_sms_code_btn.click()

        # 检查是否有滑动验证码
        await self.check_page_display_slider(move_step=10, slider_level="easy")
        redis_obj = redis.Redis(host=config.REDIS_DB_HOST, password=config.REDIS_DB_PWD)
        max_get_sms_code_time = 60 * 2  # 最长获取验证码的时间为2分钟
        while max_get_sms_code_time > 0:
            utils.logger.info(f"[DouYinLogin.login_by_mobile] get douyin sms code from redis remaining time {max_get_sms_code_time}s ...")
            await asyncio.sleep(1)
            sms_code_key = f"dy_{self.login_phone}"
            sms_code_value = redis_obj.get(sms_code_key)
            if not sms_code_value:
                max_get_sms_code_time -= 1
                continue

            sms_code_input_ele = self.context_page.locator("xpath=//input[@placeholder='请输入验证码']")
            await sms_code_input_ele.fill(value=sms_code_value.decode())
            await asyncio.sleep(0.5)
            submit_btn_ele = self.context_page.locator("xpath=//button[@class='web-login-button']")
            await submit_btn_ele.click()  # 点击登录
            # todo ... 应该还需要检查验证码的正确性有可能输入的验证码不正确
            break

    async def check_page_display_slider(self, move_step: int = 10, slider_level: str = "easy"):
        """
        检查页面是否出现滑动验证码
        :return:
        """
        # 等待滑动验证码的出现
        back_selector = "#captcha-verify-image"
        try:
            await self.context_page.wait_for_selector(selector=back_selector, state="visible", timeout=30 * 1000)
        except PlaywrightTimeoutError:  # 没有滑动验证码，直接返回
            return

        gap_selector = 'xpath=//*[@id="captcha_container"]/div/div[2]/img[2]'
        max_slider_try_times = 20
        slider_verify_success = False
        while not slider_verify_success:
            if max_slider_try_times <= 0:
                utils.logger.error("[DouYinLogin.check_page_display_slider] slider verify failed ...")
                sys.exit()
            try:
                await self.move_slider(back_selector, gap_selector, move_step, slider_level)
                await asyncio.sleep(1)

                # 如果滑块滑动慢了，或者验证失败了，会提示操作过慢，这里点一下刷新按钮
                page_content = await self.context_page.content()
                if "操作过慢" in page_content or "提示重新操作" in page_content:
                    utils.logger.info("[DouYinLogin.check_page_display_slider] slider verify failed, retry ...")
                    await self.context_page.click(selector="//a[contains(@class, 'secsdk_captcha_refresh')]")
                    continue

                # 滑动成功后，等待滑块消失
                await self.context_page.wait_for_selector(selector=back_selector, state="hidden", timeout=1000)
                # 如果滑块消失了，说明验证成功了，跳出循环，如果没有消失，说明验证失败了，上面这一行代码会抛出异常被捕获后继续循环滑动验证码
                utils.logger.info("[DouYinLogin.check_page_display_slider] slider verify success ...")
                slider_verify_success = True
            except Exception as e:
                utils.logger.error(f"[DouYinLogin.check_page_display_slider] slider verify failed, error: {e}")
                await asyncio.sleep(1)
                max_slider_try_times -= 1
                utils.logger.info(f"[DouYinLogin.check_page_display_slider] remaining slider try times: {max_slider_try_times}")
                continue

    async def move_slider(self, back_selector: str, gap_selector: str, move_step: int = 10, slider_level="easy"):
        """
        Move the slider to the right to complete the verification
        :param back_selector: 滑动验证码背景图片的选择器
        :param gap_selector:  滑动验证码的滑块选择器
        :param move_step: 是控制单次移动速度的比例是1/10 默认是1 相当于 传入的这个距离不管多远0.1秒钟移动完 越大越慢
        :param slider_level: 滑块难度 easy hard,分别对应手机验证码的滑块和验证码中间的滑块
        :return:
        """

        # get slider background image
        slider_back_elements = await self.context_page.wait_for_selector(
            selector=back_selector,
            timeout=1000 * 10,  # wait 10 seconds
        )
        slide_back = str(await slider_back_elements.get_property("src")) # type: ignore

        # get slider gap image
        gap_elements = await self.context_page.wait_for_selector(
            selector=gap_selector,
            timeout=1000 * 10,  # wait 10 seconds
        )
        gap_src = str(await gap_elements.get_property("src")) # type: ignore

        # 识别滑块位置
        slide_app = utils.Slide(gap=gap_src, bg=slide_back)
        distance = slide_app.discern()

        # 获取移动轨迹
        tracks = utils.get_tracks(distance, slider_level)
        new_1 = tracks[-1] - (sum(tracks) - distance)
        tracks.pop()
        tracks.append(new_1)

        # 根据轨迹拖拽滑块到指定位置
        element = await self.context_page.query_selector(gap_selector)
        bounding_box = await element.bounding_box() # type: ignore

        await self.context_page.mouse.move(bounding_box["x"] + bounding_box["width"] / 2, # type: ignore
                                           bounding_box["y"] + bounding_box["height"] / 2) # type: ignore
        # 这里获取到x坐标中心点位置
        x = bounding_box["x"] + bounding_box["width"] / 2 # type: ignore
        # 模拟滑动操作
        await element.hover() # type: ignore
        await self.context_page.mouse.down()

        for track in tracks:
            # 循环鼠标按照轨迹移动
            # steps 是控制单次移动速度的比例是1/10 默认是1 相当于 传入的这个距离不管多远0.1秒钟移动完 越大越慢
            await self.context_page.mouse.move(x + track, 0, steps=move_step)
            x += track
        await self.context_page.mouse.up()

    async def login_by_cookies(self):
        utils.logger.info("[DouYinLogin.login_by_cookies] Begin login douyin by cookie ...")
        for key, value in utils.convert_str_cookie_to_dict(self.cookie_str).items():
            await self.browser_context.add_cookies([{
                'name': key,
                'value': value,
                'domain': ".douyin.com",
                'path': "/"
            }])
        # Refresh page to apply cookies
        utils.logger.info("[DouYinLogin.login_by_cookies] Cookies set, refreshing page ...")
        await self.context_page.reload()
        await asyncio.sleep(3)  # Wait for page to load with new cookies
