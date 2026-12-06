# -*- coding: utf-8 -*-
"""
页面 1：数据采集与项目导入 (collect_page.py)
统一整合：抖音开放 CLI / 关键词爬虫与历史 CSV / 本地视频上传。
"""
import os
import time
from typing import List

import pandas as pd
import streamlit as st

from src.domain.models import VideoItem
from src.sources.douyin_cli import DouyinCLISource
from src.sources.douyin_crawler import DouyinCrawlerSource
from src.sources.local_video import LocalVideoSource
from src.storage.project_store import ProjectStore


def _activate_video_as_project(store: ProjectStore, video: VideoItem, cli_source: DouyinCLISource) -> None:
    """为选中的视频自动尝试补充官方文本并创建持久化项目。"""
    enriched, note = cli_source.enrich_video_text(video)
    state = store.create_project(enriched)
    st.session_state["active_project_id"] = state.project_id
    if enriched.high_quality_text and not video.high_quality_text:
        st.toast("✅ 已自动补充抖音官方高质量文本并创建项目")
    elif note:
        st.info(f"ℹ️ {note}")
    st.success(f"✅ 已创建项目 `{state.project_id}`，请切换到左侧 **「🧠 爆款拆解与改写」** 继续处理。")


def _render_video_table_and_create(
    videos: List[VideoItem], key_prefix: str, store: ProjectStore, cli_source: DouyinCLISource
) -> None:
    if not videos:
        st.info("暂无可展示的视频数据。")
        return
    rows = [
        {
            "title": v.title,
            "heat": v.heat,
            "duration": v.duration_str,
            "video_url": v.video_url,
            "tags": v.tags,
            "aweme_id": v.aweme_id,
        }
        for v in videos
    ]
    st.dataframe(
        pd.DataFrame(rows),
        column_config={
            "video_url": st.column_config.LinkColumn("视频链接", display_text="点击观看"),
            "heat": st.column_config.NumberColumn("热度", format="%d"),
            "duration": st.column_config.TextColumn("时长"),
            "title": st.column_config.TextColumn("标题", width="medium"),
            "tags": st.column_config.TextColumn("标签", width="small"),
            "aweme_id": st.column_config.TextColumn("视频 ID", width="small"),
        },
        use_container_width=True,
        hide_index=True,
    )
    chosen_idx = st.selectbox(
        "选择一个视频创建复刻项目",
        options=list(range(len(videos))),
        format_func=lambda i: f"❤️ {videos[i].heat} | {videos[i].title[:40]}",
        key=f"sel_{key_prefix}",
    )
    if st.button("🚀 选中并创建复刻项目", type="primary", key=f"create_{key_prefix}"):
        _activate_video_as_project(store, videos[chosen_idx], cli_source)


def render_collect_page(store: ProjectStore) -> None:
    st.header("📥 数据采集与项目导入")
    cli_source = DouyinCLISource()
    crawler_source = DouyinCrawlerSource()

    tab_cli, tab_csv, tab_local = st.tabs(["📲 抖音开放 CLI", "🕷️ 关键词爬虫 / 历史 CSV", "🎞️ 本地视频上传"])

    with tab_cli:
        if not cli_source.is_available():
            st.error("未检测到 `douyin-open-cli`，请先按官方指南完成安装。")
        else:
            c1, c2 = st.columns([4, 1], vertical_alignment="center")
            with c2:
                if st.button("🔄 刷新授权", use_container_width=True):
                    st.session_state["cli_auth_info"] = cli_source.auth_status()
            if "cli_auth_info" not in st.session_state:
                st.session_state["cli_auth_info"] = cli_source.auth_status()
            auth = st.session_state["cli_auth_info"]
            with c1:
                if auth.get("logged_in"):
                    st.success(f"✅ 已授权（{cli_source.get_version()}，有效至 {auth.get('expires_at', '未知')}）")
                else:
                    st.warning("⚠️ 未登录，请在终端执行 `douyin-open-cli auth login` 完成扫码授权后点击刷新。")

            sub_mode = st.radio("选择 CLI 采集方式", ["⭐ 我的抖音收藏", "🎬 我的发布作品", "🔗 作品链接 / ID 直提"], horizontal=True)
            if sub_mode in ("⭐ 我的抖音收藏", "🎬 我的发布作品"):
                api_mode = "favorites" if sub_mode.startswith("⭐") else "my_videos"
                count = st.slider("拉取条数", 1, 30, 10, key=f"cnt_{api_mode}")
                if st.button("📥 开始拉取", type="primary", key=f"btn_{api_mode}"):
                    with st.spinner("正在调用抖音开放平台拉取作品..."):
                        vids, meta = cli_source.fetch_with_meta(mode=api_mode, count=count)
                        st.session_state[f"cli_res_{api_mode}"] = (vids, meta)
                res_pair = st.session_state.get(f"cli_res_{api_mode}")
                if res_pair:
                    vids, meta = res_pair
                    if not meta.get("ok"):
                        st.error(f"拉取失败：{meta.get('error_msg')}")
                    else:
                        if meta.get("filter_reason"):
                            st.info(f"ℹ️ 有 {len(meta['filter_reason'])} 条作品因隐私/权限设置被过滤。")
                        if vids and st.button("💾 另存为本地 CSV", key=f"export_{api_mode}"):
                            path = cli_source.export_to_csv(vids, prefix=f"cli_{api_mode}")
                            st.success(f"已导出：{os.path.basename(path)}")
                        _render_video_table_and_create(vids, f"cli_{api_mode}", store, cli_source)
            else:
                raw_input = st.text_input("输入抖音视频链接或纯数字 ID", placeholder="https://www.douyin.com/video/...")
                if st.button("🔍 解析并创建项目", type="primary", key="btn_cli_direct"):
                    item, note = cli_source.create_item_from_input(raw_input)
                    if not item:
                        st.error(note)
                    else:
                        state = store.create_project(item)
                        st.session_state["active_project_id"] = state.project_id
                        if item.high_quality_text:
                            st.success(f"✅ 已提取官方文本并创建项目 `{state.project_id}`")
                        else:
                            st.warning(f"已创建项目 `{state.project_id}`，但未获取到官方文本：{note}")

    with tab_csv:
        col1, col2 = st.columns([3, 1], vertical_alignment="bottom")
        with col1:
            keyword = st.text_input("抖音关键词搜索（调用本地 Playwright 爬虫）", value="洗发水")
        with col2:
            if st.button("🚀 启动爬取", type="primary", use_container_width=True):
                if not keyword.strip():
                    st.error("请输入搜索关键词。")
                else:
                    proc = crawler_source.start_crawler_process(keyword.strip(), is_manual=False)
                    log_box = st.empty()
                    logs = ""
                    with st.spinner("爬虫运行中（如触发抖音风控，建议改用抖音开放 CLI 收藏模式）..."):
                        for line in iter(proc.stdout.readline, ""):
                            logs += line
                            log_box.code("\n".join(logs.splitlines()[-25:]))
                        proc.wait()
                    st.info(f"爬虫进程结束（退出码：{proc.returncode}）")

        st.divider()
        csv_files = crawler_source.list_csv_files()
        if not csv_files:
            st.info("`data/douyin/` 下暂无历史 CSV 记录。")
        else:
            chosen_csv = st.selectbox(
                "选择历史 CSV 文件",
                options=csv_files,
                format_func=lambda p: os.path.basename(p),
            )
            videos = crawler_source.fetch_videos(chosen_csv)
            _render_video_table_and_create(videos, "csv", store, cli_source)

    with tab_local:
        st.caption("直接上传本地 MP4/MOV/MKV 视频，创建项目后可进行 ffmpeg 逐帧视觉拆解。")
        title_input = st.text_input("视频标题（可选）", placeholder="留空则使用文件名")
        uploaded = st.file_uploader("上传本地视频", type=["mp4", "mov", "mkv"])
        if uploaded and st.button("🚀 保存视频并创建项目", type="primary", key="btn_local_create"):
            raw_bytes = uploaded.read()
            temp_item = VideoItem(title=title_input.strip() or os.path.splitext(uploaded.name)[0], source="local_video")
            state = store.create_project(temp_item)
            saved_path = store.save_bytes(state.project_id, "source", f"video_{int(time.time())}_{uploaded.name}", raw_bytes)
            dur_ms = LocalVideoSource.probe_duration_ms(saved_path)
            state.video.local_video_path = saved_path
            state.video.duration_ms = dur_ms
            store.save_state(state)
            st.session_state["active_project_id"] = state.project_id
            st.success(f"✅ 已保存视频并创建项目 `{state.project_id}`（时长：{state.video.duration_str}），请前往 **「🧠 爆款拆解与改写」**。")
