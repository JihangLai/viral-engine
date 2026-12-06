# -*- coding: utf-8 -*-
"""
Streamlit Web UI 兼容启动入口
原 1100+ 行单体脚本已按五层架构拆分至 src/domain, src/sources, src/providers, src/pipeline, src/storage, src/ui。
保留本文件以确保 start_ui.bat 与 `streamlit run web_ui.py` 无缝兼容。
"""
import os
import sys

# 确保 crawl-services 根目录位于 sys.path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.ui.app import main

main()
