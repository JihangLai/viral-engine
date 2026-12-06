# -*- coding: utf-8 -*-
"""
LangChain create_react_agent 抖音视频拆解智能体单元测试。

覆盖：
1. 内置 create_react_agent 提示词模板结构与必要占位符校验；
2. 双调用模式（写入 API 与使用 Muse 调用）的配置解析、ChatOpenAI 构建与缺失校验；
3. 抖音采集数据与元数据读取工具（CSV 列表/筛选、开放 CLI、单视频详情补全）；
4. 使用 FakeListChatModel 跑通完整的 LangChain create_react_agent + AgentExecutor 多步推理循环与报告落盘。
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402

from douyin_cli_client import DouyinOpenCLIClient  # noqa: E402
from src.agent import (  # noqa: E402
    AgentModelConfig,
    DouyinBreakdownAgent,
    ModelConfigError,
    build_chat_model,
    build_douyin_tools,
    build_react_breakdown_prompt,
    parse_react_tool_input,
)
from src.domain.models import AgentCallMode, VideoItem  # noqa: E402
from src.sources.douyin_cli import DouyinCLISource  # noqa: E402
from src.sources.douyin_crawler import DouyinCrawlerSource  # noqa: E402


class TestReactPromptTemplate(unittest.TestCase):
    def test_prompt_has_required_create_react_agent_variables(self):
        prompt = build_react_breakdown_prompt()
        required = {"tools", "tool_names", "input", "agent_scratchpad"}
        self.assertEqual(set(prompt.input_variables), required)
        for marker in (
            "Question:",
            "Thought:",
            "Action:",
            "Action Input:",
            "Observation:",
            "Final Answer:",
            "Global Consistency Bible",
            "Shot-by-Shot Breakdown",
            "[画面不可见/模糊]",
            "T2I - 英文",
            "I2V - 英文",
            "--ar 9:16",
        ):
            self.assertIn(marker, prompt.template)

    def test_prompt_supports_extra_instructions(self):
        prompt = build_react_breakdown_prompt(extra_instructions="重点关注带货转化钩子")
        self.assertIn("重点关注带货转化钩子", prompt.template)
        self.assertEqual(set(prompt.input_variables), {"tools", "tool_names", "input", "agent_scratchpad"})


class TestDualModeLLMFactory(unittest.TestCase):
    def test_api_mode_explicit_config_builds_chat_openai(self):
        cfg = AgentModelConfig.for_api(
            api_key="test-api-key",
            base_url="https://api.example.com/v1",
            model="test-llm-model",
            temperature=0.1,
        )
        self.assertEqual(cfg.mode, AgentCallMode.API)
        llm = build_chat_model(cfg)
        self.assertIsInstance(llm, ChatOpenAI)
        self.assertEqual(llm.model_name, "test-llm-model")
        self.assertEqual(llm.openai_api_base, "https://api.example.com/v1")

    def test_muse_mode_explicit_config_builds_chat_openai_with_headers(self):
        cfg = AgentModelConfig.for_muse(
            api_key="test-muse-key",
            base_url="https://muse.example.com/v1",
            model="muse-video-analyst",
            extra_headers={"X-Muse-Tenant": "demo"},
            extra_body={"scene": "douyin_breakdown"},
        )
        self.assertEqual(cfg.mode, AgentCallMode.MUSE)
        llm = build_chat_model(cfg)
        self.assertIsInstance(llm, ChatOpenAI)
        self.assertEqual(llm.model_name, "muse-video-analyst")
        self.assertEqual(llm.openai_api_base, "https://muse.example.com/v1")
        self.assertEqual(llm.default_headers, {"X-Muse-Tenant": "demo"})

    def test_missing_muse_fields_raise_clear_error(self):
        cfg = AgentModelConfig(mode=AgentCallMode.MUSE, api_key="", base_url="", model="")
        with self.assertRaises(ModelConfigError) as ctx:
            build_chat_model(cfg)
        self.assertIn("MUSE_API_KEY", str(ctx.exception))
        self.assertIn("MUSE_BASE_URL", str(ctx.exception))
        self.assertIn("MUSE_MODEL", str(ctx.exception))

    def test_missing_api_key_raises_clear_error(self):
        cfg = AgentModelConfig(mode=AgentCallMode.API, api_key="", base_url="https://api.example.com/v1", model="m1")
        with self.assertRaises(ModelConfigError) as ctx:
            build_chat_model(cfg)
        self.assertIn("api_key", str(ctx.exception))

    def test_invalid_mode_in_from_env_raises_error(self):
        with self.assertRaises(ModelConfigError):
            AgentModelConfig.from_env(mode="unknown_mode")


class TestDouyinToolsAndReactAgent(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.csv_path = os.path.join(self.tmp_dir.name, "1_search_contents_2026-12-06.csv")
        csv_content = (
            "aweme_id,title,video_url,tags,heat,duration,high_quality_text\n"
            "7612897462147217061,油头救星！3秒蓬松控油实测 #护发 #好物,https://www.douyin.com/video/7612897462147217061,\"护发,好物\",185000,28000,\n"
            "7612897462147217062,周末镰仓海边日落随拍 #旅行,https://www.douyin.com/video/7612897462147217062,旅行,32000,15000,\n"
        )
        with open(self.csv_path, "w", encoding="utf-8") as f:
            f.write(csv_content)

        self.crawler = DouyinCrawlerSource(data_dir=self.tmp_dir.name)

        fake_cli_client = DouyinOpenCLIClient(bin_path="/nonexistent/douyin-open-cli")
        fake_cli_client.is_available = lambda: True
        fake_cli_client.get_favorites = lambda count=20, max_time=0, enrich_text=False: {
            "ok": True,
            "videos": [
                {
                    "aweme_id": "7714323836976809097",
                    "title": "学了这么多年语文 此情此景如何描述 #风景",
                    "video_url": "https://www.douyin.com/video/7714323836976809097",
                    "tags": "风景",
                    "heat": 389159,
                    "duration": 0,
                    "high_quality_text": "",
                }
            ],
            "has_more": False,
            "cursor": 0,
            "filter_reason": {},
            "id_only": False,
            "enriched": 0,
        }
        fake_cli_client.get_video_text = lambda vid: (
            {
                "ok": True,
                "available": True,
                "text": "油头姐妹看过来！3秒教你洗出高颅顶蓬松感。",
            }
            if vid == "7612897462147217061"
            else {"ok": False, "available": False, "text": "", "reason": "仅支持本人作品提取文案"}
        )
        self.cli = DouyinCLISource(client=fake_cli_client)
        self.tools = {t.name: t for t in build_douyin_tools(crawler_source=self.crawler, cli_source=self.cli)}

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_parse_react_tool_input_variants(self):
        self.assertEqual(parse_react_tool_input('{"limit": 5, "keyword": "护发"}'), {"limit": 5, "keyword": "护发"})
        self.assertEqual(parse_react_tool_input("limit=3, keyword=旅行"), {"limit": "3", "keyword": "旅行"})
        self.assertEqual(parse_react_tool_input('"favorites"', default_key="mode"), {"mode": "favorites"})
        self.assertEqual(parse_react_tool_input(""), {})

    def test_tools_list_load_cli_and_detail(self):
        listed = json.loads(self.tools["list_douyin_csv_files"].invoke(""))
        self.assertTrue(listed["ok"])
        self.assertEqual(listed["count"], 1)

        loaded = json.loads(self.tools["load_douyin_csv_videos"].invoke('{"limit": 5, "sort_by_heat": true}'))
        self.assertTrue(loaded["ok"])
        self.assertEqual(loaded["returned_count"], 2)
        self.assertEqual(loaded["videos"][0]["aweme_id"], "7612897462147217061")

        cli_res = json.loads(self.tools["fetch_douyin_cli_videos"].invoke("favorites"))
        self.assertTrue(cli_res["ok"])
        self.assertEqual(cli_res["videos"][0]["heat"], 389159)

        detail = json.loads(self.tools["get_douyin_video_detail"].invoke("https://www.douyin.com/video/7612897462147217061"))
        self.assertTrue(detail["ok"])
        self.assertIn("高颅顶蓬松感", detail["video"]["high_quality_text"])

    def test_end_to_end_create_react_agent_execution_and_save(self):
        fake_llm = FakeListChatModel(
            responses=[
                (
                    "Thought: 我需要先读取最新爬虫 CSV 中热度最高的抖音视频列表。\n"
                    "Action: load_douyin_csv_videos\n"
                    'Action Input: {"limit": 1, "sort_by_heat": true}'
                ),
                (
                    "Thought: 已经拿到热度最高的视频 ID 7612897462147217061，我再获取它的完整详情和文案。\n"
                    "Action: get_douyin_video_detail\n"
                    "Action Input: 7612897462147217061"
                ),
                (
                    "Thought: 我现在已经掌握足够信息，可以输出最终拆解报告。\n"
                    "Final Answer: 【一、视频基础信息】作品 7612897462147217061（热度 185000，时长 00:28）。\n"
                    "【二、开场钩子与留存机制】以“油头救星！3秒蓬松”直击细分痛点。\n"
                    "【三、剧情/内容结构推演】前3秒抛出痛点，中段实测对比，结尾转化。"
                ),
            ]
        )
        cfg = AgentModelConfig.for_muse(
            api_key="mock-muse-key",
            base_url="https://muse.example.com/v1",
            model="muse-test-v1",
        )
        agent = DouyinBreakdownAgent(
            config=cfg,
            llm=fake_llm,
            crawler_source=self.crawler,
            cli_source=self.cli,
        )

        result = agent.run("读取最新爬虫 CSV 中热度最高的抖音视频并做爆款拆解")
        self.assertEqual(result.mode, AgentCallMode.MUSE)
        self.assertEqual(result.model, "muse-test-v1")
        self.assertEqual(len(result.steps), 2)
        self.assertEqual(result.steps[0].tool, "load_douyin_csv_videos")
        self.assertEqual(result.steps[1].tool, "get_douyin_video_detail")
        self.assertIn("高颅顶蓬松感", result.steps[1].observation)
        self.assertIn("【一、视频基础信息】", result.final_answer)

        report_dir = os.path.join(self.tmp_dir.name, "reports")
        paths = DouyinBreakdownAgent.save_report(result, output_dir=report_dir)
        self.assertTrue(os.path.isfile(paths["markdown"]))
        self.assertTrue(os.path.isfile(paths["json"]))
        with open(paths["json"], "r", encoding="utf-8") as f:
            saved = json.load(f)
        self.assertEqual(saved["mode"], "muse")
        self.assertEqual(len(saved["steps"]), 2)

    def test_analyze_video_helper_api_mode(self):
        fake_llm = FakeListChatModel(
            responses=[
                (
                    "Thought: 已有完整元数据与高质量文案，可直接完成六大模块拆解。\n"
                    "Final Answer: 【一、视频基础信息】油头实测拆解完成。"
                )
            ]
        )
        cfg = AgentModelConfig.for_api(
            api_key="mock-api-key",
            base_url="https://api.example.com/v1",
            model="api-test-v1",
        )
        agent = DouyinBreakdownAgent(
            config=cfg,
            llm=fake_llm,
            crawler_source=self.crawler,
            cli_source=self.cli,
        )
        video = VideoItem(
            aweme_id="7612897462147217061",
            title="油头救星！3秒蓬松控油实测",
            tags="护发,好物",
            heat=185000,
            duration_ms=28000,
            high_quality_text="油头姐妹看过来！3秒教你洗出高颅顶蓬松感。",
            source="csv",
        )
        result = agent.analyze_video(video, focus="重点分析开场3秒痛点钩子")
        self.assertEqual(result.mode, AgentCallMode.API)
        self.assertEqual(result.video.aweme_id, "7612897462147217061")
        self.assertIn("油头实测拆解完成", result.final_answer)

    def test_safe_react_parser_truncates_hallucinated_observation(self):
        """验证当模型网关忽略 stop 停止词并脑补假 Observation/Final Answer 时，智能体仍强制执行真实工具。"""
        fake_llm = FakeListChatModel(
            responses=[
                (
                    "Thought: 我需要先读取爬虫 CSV 列表。\n"
                    "Action: load_douyin_csv_videos\n"
                    'Action Input: {"limit": 1, "sort_by_heat": true}\n'
                    "Observation: 假数据（模型自行脑补）\n"
                    "Final Answer: 假报告（应被丢弃）"
                ),
                (
                    "Thought: 已拿到真实工具返回数据，现在输出真实拆解报告。\n"
                    "Final Answer: 【一、视频基础信息】真实作品 7612897462147217061（热度 185000）。"
                ),
            ]
        )
        cfg = AgentModelConfig.for_api(
            api_key="mock-api-key",
            base_url="https://api.example.com/v1",
            model="reasoning-model",
        )
        agent = DouyinBreakdownAgent(
            config=cfg,
            llm=fake_llm,
            crawler_source=self.crawler,
            cli_source=self.cli,
        )
        result = agent.run("读取最新爬虫 CSV 热度第一条并拆解")
        self.assertEqual(len(result.steps), 1)
        self.assertEqual(result.steps[0].tool, "load_douyin_csv_videos")
        self.assertIn("7612897462147217061", result.steps[0].observation)
        self.assertIn("真实作品 7612897462147217061", result.final_answer)


if __name__ == "__main__":
    unittest.main()
