# -*- coding: utf-8 -*-
"""
本地项目资产存储层 (Storage Layer)
按 data/projects/<project_id>/{state.json, frames/, refs/, images/, videos/} 组织，
支持原子落盘、自动下载远端图片/视频持久化，并兼容读取历史 data/analysis_results/analysis_*.json。
"""
import glob
import json
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.domain.models import ProjectState, VideoItem, now_iso


def _slugify(text: str, max_len: int = 24) -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", (text or "").strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return (cleaned[:max_len] or "untitled")


class ProjectStore:
    """本地工作空间项目仓库。"""

    def __init__(self, base_dir: str = "data"):
        self.base_dir = Path(base_dir)
        self.projects_dir = self.base_dir / "projects"
        self.legacy_analysis_dir = self.base_dir / "analysis_results"
        self.projects_dir.mkdir(parents=True, exist_ok=True)

    def project_dir(self, project_id: str) -> Path:
        p = self.projects_dir / project_id
        p.mkdir(parents=True, exist_ok=True)
        return p

    def subdir(self, project_id: str, name: str) -> Path:
        p = self.project_dir(project_id) / name
        p.mkdir(parents=True, exist_ok=True)
        return p

    def create_project(self, video: VideoItem) -> ProjectState:
        ts = time.strftime("%Y%m%d_%H%M%S")
        slug = _slugify(video.title)
        project_id = f"proj_{ts}_{slug}"
        # 防同秒冲突
        suffix = 1
        while (self.projects_dir / project_id).exists():
            project_id = f"proj_{ts}_{slug}_{suffix}"
            suffix += 1
        state = ProjectState(project_id=project_id, video=video)
        self.save_state(state)
        return state

    def save_state(self, state: ProjectState) -> Path:
        state.updated_at = now_iso()
        pdir = self.project_dir(state.project_id)
        target = pdir / "state.json"
        tmp = pdir / "state.json.tmp"
        payload = state.model_dump_json(indent=2)
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, target)
        return target

    def load_state(self, project_id: str) -> Optional[ProjectState]:
        target = self.projects_dir / project_id / "state.json"
        if not target.is_file():
            return None
        raw = target.read_text(encoding="utf-8")
        return ProjectState.model_validate_json(raw)

    def list_projects(self) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        if not self.projects_dir.exists():
            return results
        for state_file in self.projects_dir.glob("*/state.json"):
            try:
                state = ProjectState.model_validate_json(state_file.read_text(encoding="utf-8"))
                results.append(
                    {
                        "project_id": state.project_id,
                        "title": state.video.title,
                        "source": state.video.source,
                        "updated_at": state.updated_at,
                        "created_at": state.created_at,
                        "shots_count": len(state.rewrite.shots),
                        "images_ready": sum(1 for a in state.assets if a.local_image_path or a.image_url),
                        "videos_ready": sum(1 for a in state.assets if a.local_video_path or a.video_url),
                    }
                )
            except Exception:
                continue
        results.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
        return results

    def save_bytes(self, project_id: str, subdir_name: str, filename: str, data: bytes) -> str:
        """保存二进制文件到项目子目录，返回标准化相对路径字符串。"""
        safe_name = re.sub(r"[^\w.\-\u4e00-\u9fff]+", "_", filename)
        dest = self.subdir(project_id, subdir_name) / safe_name
        dest.write_bytes(data)
        return str(dest)

    def download_asset(
        self,
        project_id: str,
        subdir_name: str,
        url: str,
        filename_prefix: str,
        default_ext: str = ".png",
        timeout: int = 60,
    ) -> Optional[str]:
        """下载远端临时 URL 资产到本地项目目录，避免第三方签名链接过期。"""
        if not url or not url.startswith(("http://", "https://")):
            return None
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
                ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            ext = default_ext
            if "jpeg" in ctype or "jpg" in ctype:
                ext = ".jpg"
            elif "png" in ctype:
                ext = ".png"
            elif "webp" in ctype:
                ext = ".webp"
            elif "mp4" in ctype:
                ext = ".mp4"
            else:
                parsed_ext = Path(urllib.parse.urlparse(url).path).suffix.lower()
                if parsed_ext in (".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov", ".webm"):
                    ext = parsed_ext
            filename = f"{filename_prefix}_{int(time.time())}{ext}"
            return self.save_bytes(project_id, subdir_name, filename, data)
        except Exception:
            return None

    # ==================== 历史旧版记录兼容 ====================

    def list_legacy_analyses(self) -> List[str]:
        if not self.legacy_analysis_dir.exists():
            return []
        files = glob.glob(str(self.legacy_analysis_dir / "analysis_*.json"))
        files.sort(key=os.path.getmtime, reverse=True)
        return files

    @staticmethod
    def load_legacy_analysis(filepath: str) -> Optional[Dict[str, Any]]:
        if not filepath or not os.path.isfile(filepath):
            return None
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
