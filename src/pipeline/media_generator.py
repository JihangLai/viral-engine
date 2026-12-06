# -*- coding: utf-8 -*-
"""
媒体生成阶段 (MediaGeneratorStage)
- 支持单张与多线程并发分镜生图
- 自动将远端临时签名图片/视频下载落盘到 ProjectStore，避免链接过期
- 支持异步视频任务提交与轮询
"""
import base64
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, List, Optional

from src.domain.models import ProjectState, ShotAsset, ShotPrompt, StepStatus, now_iso
from src.providers.base import AsyncVideoProvider, ImageProvider
from src.storage.project_store import ProjectStore


class MediaGeneratorStage:
    def __init__(
        self,
        store: ProjectStore,
        image_provider: Optional[ImageProvider] = None,
        video_provider: Optional[AsyncVideoProvider] = None,
    ):
        self.store = store
        self.image_provider = image_provider
        self.video_provider = video_provider
        self._lock = threading.Lock()

    @staticmethod
    def _ensure_asset(state: ProjectState, shot: ShotPrompt) -> ShotAsset:
        for asset in state.assets:
            if asset.shot_id == shot.shot_id:
                asset.prompt = shot.visual_prompt
                asset.video_prompt = shot.video_prompt or shot.visual_prompt
                return asset
        asset = ShotAsset(
            shot_id=shot.shot_id,
            prompt=shot.visual_prompt,
            video_prompt=shot.video_prompt or shot.visual_prompt,
        )
        state.assets.append(asset)
        state.assets.sort(key=lambda a: a.shot_id)
        return asset

    def generate_shot_image(
        self,
        state: ProjectState,
        shot: ShotPrompt,
        ref_image_bytes: Optional[bytes] = None,
        size: str = "2048x2048",
    ) -> ShotAsset:
        if not self.image_provider:
            raise RuntimeError("未配置 ImageProvider")

        out = self.image_provider.generate_image(
            prompt=shot.visual_prompt,
            size=size,
            ref_image_bytes=ref_image_bytes,
        )

        local_path: Optional[str] = None
        if out.ok:
            if out.b64_json:
                raw = base64.b64decode(out.b64_json)
                local_path = self.store.save_bytes(
                    state.project_id, "images", f"shot_{shot.shot_id:02d}_{int(time.time())}.png", raw
                )
            elif out.url:
                local_path = self.store.download_asset(
                    state.project_id, "images", out.url, f"shot_{shot.shot_id:02d}", default_ext=".png"
                )

        with self._lock:
            asset = self._ensure_asset(state, shot)
            asset.image_provider = out.provider
            asset.updated_at = now_iso()
            if out.ok:
                asset.image_url = out.url
                asset.local_image_path = local_path
                asset.image_error = None
            else:
                asset.image_error = out.error or "图片生成失败"
            self.store.save_state(state)
            return asset

    def generate_all_images(
        self,
        state: ProjectState,
        ref_image_bytes: Optional[bytes] = None,
        size: str = "2048x2048",
        max_workers: int = 3,
        only_missing: bool = False,
        on_shot_done: Optional[Callable[[ShotAsset], None]] = None,
    ) -> List[ShotAsset]:
        shots = list(state.rewrite.shots)
        if not shots:
            return []

        if only_missing:
            done_ids = {a.shot_id for a in state.assets if (a.local_image_path or a.image_url) and not a.image_error}
            shots = [s for s in shots if s.shot_id not in done_ids]

        results: List[ShotAsset] = []
        workers = max(1, min(int(max_workers), len(shots))) if shots else 1
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(self.generate_shot_image, state, shot, ref_image_bytes, size): shot
                for shot in shots
            }
            for fut in as_completed(futs):
                asset = fut.result()
                results.append(asset)
                if on_shot_done:
                    on_shot_done(asset)

        results.sort(key=lambda a: a.shot_id)
        return results

    def generate_shot_video(
        self,
        state: ProjectState,
        shot_id: int,
        prompt_override: str = "",
        use_generated_image: bool = True,
        poll_interval: float = 5.0,
        timeout_seconds: float = 300.0,
    ) -> ShotAsset:
        if not self.video_provider:
            raise RuntimeError("未配置 AsyncVideoProvider")

        shot = next((s for s in state.rewrite.shots if s.shot_id == shot_id), None)
        if not shot:
            raise ValueError(f"未找到分镜 shot_id={shot_id}")

        with self._lock:
            asset = self._ensure_asset(state, shot)
            asset.video_status = StepStatus.RUNNING
            asset.video_error = None
            asset.updated_at = now_iso()
            self.store.save_state(state)

        video_prompt = (prompt_override or asset.video_prompt or shot.video_prompt or shot.visual_prompt).strip()
        image_url = asset.image_url if use_generated_image else None
        image_bytes = None
        if use_generated_image and not image_url and asset.local_image_path and Path(asset.local_image_path).is_file():
            image_bytes = Path(asset.local_image_path).read_bytes()

        res = self.video_provider.generate_video(
            prompt=video_prompt,
            image_url=image_url,
            image_bytes=image_bytes,
            poll_interval=poll_interval,
            timeout_seconds=timeout_seconds,
        )

        local_vid: Optional[str] = None
        if res.status == StepStatus.COMPLETED and res.video_url:
            local_vid = self.store.download_asset(
                state.project_id, "videos", res.video_url, f"shot_{shot_id:02d}", default_ext=".mp4", timeout=120
            )

        with self._lock:
            asset.video_provider = res.provider
            asset.video_task_id = res.task_id or None
            asset.video_status = res.status
            asset.updated_at = now_iso()
            if res.status == StepStatus.COMPLETED:
                asset.video_url = res.video_url
                asset.local_video_path = local_vid
                asset.video_error = None
            else:
                asset.video_error = res.error or "视频生成失败"
            self.store.save_state(state)
            return asset
