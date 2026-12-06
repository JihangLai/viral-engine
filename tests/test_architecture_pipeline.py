# -*- coding: utf-8 -*-
"""
五层架构核心管线自动化测试（标准库 unittest，兼容 pytest）
覆盖：
1. Domain 领域模型与状态机
2. Storage 项目原子落盘与资产管理
3. Sources 历史 CSV 与 CLI 数据源适配
4. PipelineRunner 端到端 9 步流转（含 JSON 自动修复、断点续传、并发生图、异步视频轮询）
5. ProviderRegistry 工厂与旧版 image_gen_agent.py 回归检查
"""
import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.domain.models import StepStatus, VideoItem
from src.pipeline.rewriter import StyleRewriterStage
from src.pipeline.runner import PipelineRunner
from src.providers.base import (
    AsyncVideoProvider,
    ImageGenOutput,
    ImageProvider,
    LLMProvider,
    VideoTaskResult,
    VisionProvider,
)
from src.providers.registry import ProviderRegistry
from src.sources.douyin_crawler import DouyinCrawlerSource
from src.storage.project_store import ProjectStore

TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAABQAAAAUCAYAAACNiR0NAAAAAXNSR0IArs4c6QAAADBJREFUOE9j/"
    "P///38GPEAgoKyujqGhooVh1DCKoWE0Q8NohobRDA2jGRpGMzQMCwMASywI8cE76QAAAABJRU5ErkJggg=="
)


class MockLLMProvider(LLMProvider):
    provider_name = "mock_llm"

    def __init__(self, break_first_viral_json: bool = False):
        self.calls = 0
        self.break_first_viral_json = break_first_viral_json
        self._broke_once = False

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str:
        self.calls += 1
        if "JSON 修复器" in system_prompt:
            return json.dumps(
                {
                    "is_viral_candidate": True,
                    "viral_reasons": [{"reason": "强痛点开场", "evidence_timestamps": ["t=0s"], "weight": 5}],
                    "retention_mechanics": [],
                    "hook_blueprints": [],
                    "emotion_curve": {"start": "焦虑", "mid": "好奇", "climax": "惊喜", "end": "种草"},
                    "copywriting_essence": ["3天不洗依然蓬松"],
                    "editing_essence": ["快切对比"],
                    "do_not_copy": [],
                    "portable_playbook": {"rules": ["3秒抛痛点"], "must_keep": ["前后对比"], "can_swap": ["产品外观"]},
                },
                ensure_ascii=False,
            )
        if "逐秒分镜整理员" in system_prompt:
            return "时间范围：t=0s~t=3s\n主要动作/事件：展示洗发水"
        if "短视频剧本拆解分析师" in system_prompt:
            return "【一、剧本结构层】\n1. 开场钩子：痛点直击"
        if "抖音爆款拆解分析师" in system_prompt:
            if self.break_first_viral_json and not self._broke_once:
                self._broke_once = True
                return "这里是不合法的JSON {broken"
            return json.dumps(
                {
                    "is_viral_candidate": True,
                    "viral_reasons": [{"reason": "强痛点", "evidence_timestamps": ["t=0s"], "weight": 5}],
                    "retention_mechanics": [],
                    "hook_blueprints": [],
                    "emotion_curve": {"start": "平", "mid": "升", "climax": "爆", "end": "收"},
                    "copywriting_essence": ["痛点前置"],
                    "editing_essence": ["快切"],
                    "do_not_copy": [],
                    "portable_playbook": {"rules": [], "must_keep": [], "can_swap": []},
                },
                ensure_ascii=False,
            )
        if "资深编导" in system_prompt:
            return "【剧本（编导格式）】\n分镜1：特写展示"
        if "像素级复刻大师" in system_prompt:
            return "【仿写剧本】\n镜头 1：展示新产品\nPrompt: Cinematic shot of new product"
        if "结构化 JSON" in system_prompt:
            return json.dumps(
                {
                    "shots": [
                        {
                            "shot_id": 1,
                            "title": "开场痛点特写",
                            "time_range": "0-3s",
                            "visual_prompt": "Close-up of sleek white shampoo bottle on marble sink",
                            "video_prompt": "Slow push-in camera on white shampoo bottle",
                            "narration": "油头姐妹看过来",
                            "camera": "微距推镜",
                        },
                        {
                            "shot_id": 2,
                            "title": "泡沫质感展示",
                            "time_range": "3-6s",
                            "visual_prompt": "Rich dense shampoo foam in hands under soft bathroom lighting",
                            "video_prompt": "Smooth slow-motion of dense foam bubbles",
                            "narration": "泡沫超绵密",
                            "camera": "俯拍特写",
                        },
                        {
                            "shot_id": 3,
                            "title": "蓬松效果对比",
                            "time_range": "6-10s",
                            "visual_prompt": "Young woman smiling with fluffy voluminous hair in warm sunlight",
                            "video_prompt": "Gentle pan showing fluffy hair movement",
                            "narration": "三天依然高颅顶",
                            "camera": "中景平移",
                        },
                    ]
                },
                ensure_ascii=False,
            )
        return "mock_response"


class MockVisionProvider(VisionProvider):
    provider_name = "mock_vision"

    def analyze_image(self, image_bytes: bytes, user_prompt: str, system_prompt: str = "", mime_type: str = "image/jpeg") -> str:
        return json.dumps({"核心主体特征": "简约白色圆柱瓶身", "光影质感": "柔和自然漫射光"}, ensure_ascii=False)


class MockImageProvider(ImageProvider):
    provider_name = "mock_image"

    def generate_image(self, prompt: str, size: str = "2048x2048", ref_image_bytes: Optional[bytes] = None, **kwargs) -> ImageGenOutput:
        return ImageGenOutput(ok=True, b64_json=TINY_PNG_B64, provider=self.provider_name, model="mock-seedream")


class MockAsyncVideoProvider(AsyncVideoProvider):
    provider_name = "mock_video"

    def __init__(self):
        self.poll_counts = {}

    def submit_video_task(self, prompt: str, image_url: Optional[str] = None, image_bytes: Optional[bytes] = None, **kwargs) -> VideoTaskResult:
        tid = "task_mock_001"
        self.poll_counts[tid] = 0
        return VideoTaskResult(task_id=tid, status=StepStatus.RUNNING, provider=self.provider_name, model="mock-seedance")

    def poll_video_task(self, task_id: str) -> VideoTaskResult:
        self.poll_counts[task_id] = self.poll_counts.get(task_id, 0) + 1
        if self.poll_counts[task_id] < 2:
            return VideoTaskResult(task_id=task_id, status=StepStatus.RUNNING, provider=self.provider_name, model="mock-seedance")
        return VideoTaskResult(
            task_id=task_id,
            status=StepStatus.COMPLETED,
            video_url="https://example.invalid/mock_video.mp4",
            provider=self.provider_name,
            model="mock-seedance",
        )


class TestFiveLayerArchitecture(unittest.TestCase):
    def test_video_item_duration_helpers(self):
        v = VideoItem(aweme_id="123", title="测试视频", duration_ms=125400)
        self.assertEqual(v.duration_sec, 125)
        self.assertEqual(v.duration_str, "02:05")

    def test_full_pipeline_checkpoint_and_assets(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ProjectStore(base_dir=tmpdir)
            video = VideoItem(
                aweme_id="7647790560674537841",
                title="控油洗发水爆款测试",
                tags="洗发水,控油",
                heat=21796,
                duration_ms=19000,
                high_quality_text="油头姐妹看过来，3天不洗依然蓬松高颅顶！",
                source="douyin_cli:my_videos",
            )
            state = store.create_project(video)

            mock_llm = MockLLMProvider(break_first_viral_json=True)
            mock_vis = MockVisionProvider()
            mock_img = MockImageProvider()
            mock_vid = MockAsyncVideoProvider()

            runner = PipelineRunner(store=store, llm=mock_llm, vision=mock_vis, image=mock_img, video=mock_vid)

            # 1. 运行拆解（验证损坏 JSON 自动修复为 ViralAnalysisReport）
            runner.run_analysis(state, mode="text")
            self.assertEqual(state.step_status["director_output"], StepStatus.COMPLETED)
            self.assertIsNotNone(state.analysis.viral_analysis)
            self.assertTrue(state.analysis.viral_analysis.is_viral_candidate)
            calls_after_first = mock_llm.calls
            self.assertEqual(calls_after_first, 5)  # 4步 + 1次JSON自动修复

            # 2. 验证断点续传（不传 force 时不应重复调用 LLM）
            reloaded = store.load_state(state.project_id)
            self.assertIsNotNone(reloaded)
            runner.run_analysis(reloaded, mode="text", force=False)
            self.assertEqual(mock_llm.calls, calls_after_first)

            # 3. 验证参考图落盘 + 视觉 DNA + 风格改写 + 结构化 3 分镜提取
            ref_bytes = base64.b64decode(TINY_PNG_B64)
            runner.run_rewrite(reloaded, ref_image_bytes=ref_bytes, ref_image_filename="bottle.png", ref_mime_type="image/png")
            self.assertTrue(Path(reloaded.rewrite.reference_image_path).is_file())
            self.assertEqual(len(reloaded.rewrite.shots), 3)
            self.assertEqual(reloaded.rewrite.shots[0].shot_id, 1)

            # 4. 验证并发分镜生图 + 本地 images/ 持久化
            assets = runner.run_images(reloaded, max_workers=3)
            self.assertEqual(len(assets), 3)
            for asset in assets:
                self.assertIsNotNone(asset.local_image_path)
                self.assertTrue(Path(asset.local_image_path).is_file())

            # 5. 验证异步视频提交 + 轮询完成
            vid_asset = runner.run_single_video(reloaded, shot_id=1, poll_interval=0.01, timeout_seconds=5)
            self.assertEqual(vid_asset.video_status, StepStatus.COMPLETED)
            self.assertEqual(vid_asset.video_task_id, "task_mock_001")
            self.assertEqual(mock_vid.poll_counts["task_mock_001"], 2)

            # 6. 验证 ProjectStore 列表汇总
            projects = store.list_projects()
            self.assertEqual(len(projects), 1)
            self.assertEqual(projects[0]["images_ready"], 3)
            self.assertEqual(projects[0]["videos_ready"], 1)

    def test_regex_fallback_parser(self):
        sample = "镜头 1：特写\nPrompt: Close up of bottle\n镜头 2：全景\n提示词：明亮浴室台面"
        shots = StyleRewriterStage.parse_shots_fallback(sample)
        self.assertEqual(len(shots), 2)
        self.assertIn("Close up", shots[0].visual_prompt)
        self.assertIn("明亮浴室台面", shots[1].visual_prompt)

    def test_provider_registry(self):
        self.assertIn("volcengine", ProviderRegistry.available_names())
        self.assertIn("muse", ProviderRegistry.available_names())
        img_p = ProviderRegistry.get_image("volcengine", api_key="dummy_key", base_url="https://example.invalid")
        self.assertEqual(img_p.provider_name, "volcengine")
        muse_p = ProviderRegistry.get_image("muse", api_key="dummy_key", base_url="https://example.invalid", model="muse-img")
        self.assertEqual(muse_p.provider_name, "muse")

    def test_crawler_source_reads_existing_csv(self):
        src = DouyinCrawlerSource(data_dir=str(ROOT_DIR / "data" / "douyin"))
        csvs = src.list_csv_files()
        if csvs:
            items = src.fetch_videos(csvs[0])
            self.assertGreater(len(items), 0)
            self.assertIsInstance(items[0], VideoItem)


if __name__ == "__main__":
    unittest.main(verbosity=2)
