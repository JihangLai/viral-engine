# -*- coding: utf-8 -*-
from .analyze_page import render_analyze_page
from .collect_page import render_collect_page
from .generate_page import render_generate_page
from .history_page import render_history_page

__all__ = [
    "render_collect_page",
    "render_analyze_page",
    "render_generate_page",
    "render_history_page",
]
