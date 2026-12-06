# -*- coding: utf-8 -*-
"""
本地视频数据源与 ffmpeg 抽帧工具 (LocalVideoSource)
负责本地视频时长探测与按帧率抽取关键帧，不直接耦合任何 LLM/视觉模型。
"""
import os
import subprocess
from pathlib import Path
from typing import List, Optional

from src.domain.models import VideoItem
from src.sources.base import VideoSource


class LocalVideoSource(VideoSource):
    """本地上传视频处理源。"""

    source_name = "local_video"

    def fetch_videos(self, video_path: str = "", title: str = "") -> List[VideoItem]:
        if not video_path or not os.path.isfile(video_path):
            return []
        dur_ms = self.probe_duration_ms(video_path)
        return [
            VideoItem(
                title=title or Path(video_path).stem,
                local_video_path=video_path,
                duration_ms=dur_ms,
                source=self.source_name,
            )
        ]

    @staticmethod
    def probe_duration_ms(video_path: str) -> int:
        """使用 ffprobe 获取本地视频时长（毫秒），失败时返回 0。"""
        try:
            cmd = [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                video_path,
            ]
            out = subprocess.check_output(cmd, stderr=subprocess.PIPE, text=True, timeout=15).strip()
            return max(0, int(float(out) * 1000))
        except Exception:
            return 0

    @staticmethod
    def extract_frames(video_path: str, out_dir: str, fps: float = 1.0, max_frames: Optional[int] = 60) -> List[str]:
        """调用 ffmpeg 按指定 fps 抽帧并保存为 JPG 列表。"""
        if not video_path or not os.path.isfile(video_path):
            return []
        os.makedirs(out_dir, exist_ok=True)
        # 清理旧帧，避免混入上一次抽帧残留
        for old in Path(out_dir).glob("frame_*.jpg"):
            try:
                old.unlink()
            except OSError:
                pass
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-vf",
            f"fps={fps}",
            "-qscale:v",
            "2",
            os.path.join(out_dir, "frame_%05d.jpg"),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
            frames = sorted(str(p) for p in Path(out_dir).glob("frame_*.jpg"))
            if max_frames and len(frames) > max_frames:
                frames = frames[:max_frames]
            return frames
        except Exception:
            return []
