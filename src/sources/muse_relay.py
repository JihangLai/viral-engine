# -*- coding: utf-8 -*-
"""
Tailscale Muse 文件接力客户端模块（文件接力 + SSH + Hook 规范）。

协议约定：
1. 根目录通过 `.env` 的 `MUSE_RELAY_DIR` 配置（源码零硬编码本机路径），下设：
   - `inbox/req-<id>.json`：后端写入的请求文件（先写临时文件再 os.replace 原子改名，防 Hook 读半截）
   - `outbox/res-<id>.json`：Muse 回写的回答文件（固定三字段：id / answeredAt / answer）
   - `archive/req-<id>.json`：Muse 写完 res 并校验落盘后归档的请求文件
   - `artifacts/<id>/`（向前兼容预留）：Muse 生成图片/视频后通过 scp 回传的产物目录
   - `control.json`：若 `{"paused": true}` 表示当前接力轮询处于暂停状态
2. 回答文件 `answer` 若以 `ERROR:` 开头，判定为任务执行失败并透传失败原因。
"""
import json
import os
import re
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import secrets

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{4,120}$")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv"}


class MuseRelayError(RuntimeError):
    """Muse 文件接力配置缺失或读写失败时抛出。"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _sanitize_slug(raw: str, fallback: str = "video", max_len: int = 24) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "", str(raw or "")).strip()
    if not cleaned:
        return fallback
    return cleaned[:max_len]


def _extract_shot_no(title: str, fallback_idx: int = 1) -> str:
    m = re.search(r"镜头\s*(\d+)", str(title or ""))
    if m:
        return f"{int(m.group(1)):02d}"
    return f"{max(1, int(fallback_idx)):02d}"


def validate_relay_id(req_id: str) -> str:
    rid = (req_id or "").strip()
    if not SAFE_ID_RE.match(rid):
        raise MuseRelayError(f"非法的接力请求 ID: {req_id!r}")
    return rid


def extract_global_anchors_from_markdown(markdown_text: str) -> str:
    """从拉片报告 Markdown 中提取「一、全片概览与全局一致性锚点」章节。"""
    if not markdown_text:
        return ""
    m = re.search(
        r"(##\s*一、[^\r\n]*[\s\S]*?)(?=\r?\n##\s*二、|\r?\n###\s*镜头|\Z)",
        markdown_text,
    )
    return m.group(1).strip() if m else ""


def _format_single_shot_section(
    shot: Dict[str, Any],
    shot_index: int = 1,
    total_shots: int = 1,
    prev_shot_title: str = "",
) -> str:
    title = str(shot.get("title") or f"镜头 {shot_index:02d}").strip()
    per_second = str(shot.get("per_second") or "").strip()
    t2i_en = str(shot.get("t2i_en") or "").strip()
    t2i_zh = str(shot.get("t2i_zh") or "").strip()
    i2v_en = str(shot.get("i2v_en") or "").strip()
    i2v_zh = str(shot.get("i2v_zh") or "").strip()

    continuity_note = (
        f"首帧必须与上一镜（{prev_shot_title}）的尾帧在人物外观、服饰、光线色温与空间方位上保持严格连贯；"
        "尾帧需稳定定格，便于衔接下一镜。"
        if prev_shot_title
        else "作为开场镜头，首帧需严格锁定全局主角与场景锚点；尾帧需自然收束以便衔接后续镜头。"
    )

    lines: List[str] = [
        f"### {title}（第 {shot_index}/{total_shots} 镜）",
    ]
    if per_second:
        lines.append("【最终生成提示词（逐秒拆解时间轴 · 核心执行依据）】")
        lines.append(per_second)
    else:
        # 仅兼容无逐秒时间轴的旧版历史报告，自动兜底使用 T2I / I2V
        fallback_parts = [p for p in (t2i_zh or t2i_en, i2v_zh or i2v_en) if p]
        if fallback_parts:
            lines.append("【最终生成提示词（旧报告兼容回退）】")
            lines.extend(fallback_parts)

    lines.append("【首尾帧与镜头连贯性要求】")
    lines.append(continuity_note)
    return "\n".join(lines)


def build_relay_prompt(
    scope: str,
    video_title: str = "",
    film_id: str = "",
    global_anchors: str = "",
    shot: Optional[Dict[str, Any]] = None,
    shot_index: int = 1,
    shots: Optional[List[Dict[str, Any]]] = None,
    prev_shot_title: str = "",
    extra_note: str = "",
    req_id: str = "",
    aspect_ratio: str = "",
) -> str:
    """将编导级导演运镜时间轴作为核心最终提示词打包为面向 Muse / 视频生成模型执行的标准任务指令。"""
    is_full = scope == "full"
    header_title = (
        f"【全片多镜头生成任务】{video_title or film_id or '抖音拉片复刻项目'}"
        if is_full
        else f"【单镜头生成任务】{video_title or film_id or '抖音拉片复刻项目'} - {str((shot or {}).get('title') or f'镜头 {shot_index:02d}')}"
    )

    ar_clean = (aspect_ratio or "").strip()
    ar_clause = f"（目标画幅严格锁定 `{ar_clean}`）" if ar_clean else ""
    parts: List[str] = [
        header_title,
        f"请直接以以下编导级时间轴导演脚本作为核心视觉执行依据{ar_clause}，严格还原真实拍摄载体质感、画面构图占比、物理一致的运镜方向与节拍节奏：",
    ]
    if ar_clean:
        parts.append(f"- 目标画幅比例：`{ar_clean}`")
    if film_id:
        parts.append(f"- 关联作品 ID：`{film_id}`")
    if req_id:
        parts.append(f"- 接力请求 ID：`{req_id}`")

    anchors_clean = (global_anchors or "").strip()
    if anchors_clean:
        parts.append("\n## 全局一致性锚点（所有镜头强制遵守，防变脸/串景）\n" + anchors_clean)

    if is_full:
        shot_list = list(shots or [])
        parts.append(f"\n## 全片分镜提示词合集（共 {len(shot_list)} 镜，请按镜号依次生成并保证前后镜首尾帧衔接）")
        for idx, s in enumerate(shot_list, start=1):
            prev_t = str(shot_list[idx - 2].get("title") or f"镜头 {idx - 1:02d}") if idx > 1 else ""
            parts.append(
                "\n" + _format_single_shot_section(s, shot_index=idx, total_shots=len(shot_list), prev_shot_title=prev_t)
            )
    else:
        total_cnt = len(shots) if shots else max(1, shot_index)
        parts.append(
            "\n## 目标镜头结构化提示词\n"
            + _format_single_shot_section(
                shot or {},
                shot_index=shot_index,
                total_shots=total_cnt,
                prev_shot_title=prev_shot_title,
            )
        )

    if (extra_note or "").strip():
        parts.append("\n## 额外生成要求\n" + extra_note.strip())

    parts.append(
        "\n## 执行结果回报与生成物回传规范\n"
        "1. 完成后请将执行摘要、生成参数及产出说明写入对应 `outbox/res-<id>.json` 的 `answer` 字段；\n"
        "2. 生成图片/视频后请经 scp 回传至 `artifacts/<id>/`，统一按镜号命名（单镜图片 `shot_01_t2i.png`、视频 `shot_01_i2v.mp4`，多镜依次递增），先传临时文件校验完整后再原子重命名以防损坏，并在 `answer` 中列出回传文件名；\n"
        "3. 若某镜生成失败，请在 `answer` 中明确写明失败原因（整体失败以 `ERROR:` 开头），不要在 `artifacts/<id>/` 遗留空文件。"
    )
    return "\n".join(parts).strip()


class MuseRelayClient:
    """基于本地文件接力目录（inbox / outbox / archive / artifacts）的 Muse 投递与轮询客户端。"""

    def __init__(
        self,
        relay_dir: Optional[str] = None,
        workspace_root: Optional[str] = None,
        source: Optional[str] = None,
        answer_language: Optional[str] = None,
    ):
        raw_dir = secrets.MUSE_RELAY_DIR if relay_dir is None else relay_dir
        self.relay_dir = Path(raw_dir).expanduser() if (raw_dir or "").strip() else None
        self.workspace_root = (
            secrets.MUSE_RELAY_WORKSPACE_ROOT if workspace_root is None else workspace_root
        ).strip()
        self.source = (secrets.MUSE_RELAY_SOURCE if source is None else source).strip() or "pane"
        self.answer_language = (
            secrets.MUSE_RELAY_ANSWER_LANGUAGE if answer_language is None else answer_language
        ).strip() or "zh"

    @property
    def configured(self) -> bool:
        return self.relay_dir is not None

    def _require_dir(self) -> Path:
        if self.relay_dir is None:
            raise MuseRelayError("尚未在 .env 中配置 MUSE_RELAY_DIR（Tailscale Muse 文件接力根目录）。")
        return self.relay_dir

    def ensure_layout(self) -> Dict[str, Path]:
        root = self._require_dir()
        dirs = {
            "root": root,
            "inbox": root / "inbox",
            "outbox": root / "outbox",
            "archive": root / "archive",
            "artifacts": root / "artifacts",
        }
        for p in dirs.values():
            p.mkdir(parents=True, exist_ok=True)
        return dirs

    def is_paused(self) -> bool:
        if not self.configured:
            return False
        ctrl = self._require_dir() / "control.json"
        if not ctrl.is_file():
            return False
        try:
            data = json.loads(ctrl.read_text(encoding="utf-8"))
            return bool(isinstance(data, dict) and data.get("paused") is True)
        except Exception:
            return False

    def generate_request_id(self, scope: str, film_id: str = "", shot_title: str = "", shot_index: int = 1) -> str:
        ts = datetime.now().strftime("%Y%m%d%H%M%S")
        rand = uuid.uuid4().hex[:4]
        slug = _sanitize_slug(film_id, fallback="film", max_len=16)
        if scope == "full":
            return f"film-{slug}-all-{ts}-{rand}"
        shot_no = _extract_shot_no(shot_title, fallback_idx=shot_index)
        return f"shot-{slug}-{shot_no}-{ts}-{rand}"

    def submit_request(
        self,
        prompt: str,
        req_id: Optional[str] = None,
        answer_language: Optional[str] = None,
        source: Optional[str] = None,
        workspace_root: Optional[str] = None,
        active_file: Optional[str] = None,
        context_file: Optional[str] = None,
        attachment_paths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """按规范将请求（及可选首帧参考图附件）原子写入 `inbox/req-<id>.json`（先写临时文件 + fsync + os.replace）。"""
        prompt_text = (prompt or "").strip()
        if not prompt_text:
            raise MuseRelayError("推送给 Muse 的提示词内容不能为空。")

        dirs = self.ensure_layout()
        rid = validate_relay_id(req_id or f"pane-{uuid.uuid4().hex[:12]}")
        created_at = _utc_now_iso()

        # 接力 v2：若携带本镜已定稿首帧参考图，原子复制到 inbox/assets/ 并在请求中声明附件路径
        attached_rel: List[str] = []
        if attachment_paths:
            assets_dir = dirs["inbox"] / "assets"
            assets_dir.mkdir(parents=True, exist_ok=True)
            for idx_a, raw_p in enumerate(attachment_paths, start=1):
                src_p = Path(str(raw_p or ""))
                if not src_p.is_file() or src_p.stat().st_size <= 0:
                    continue
                ext = src_p.suffix.lower() or ".png"
                dst_name = f"{rid}_ref{idx_a}{ext}"
                dst_path = assets_dir / dst_name
                tmp_asset = assets_dir / f".tmp-{dst_name}-{uuid.uuid4().hex[:4]}"
                try:
                    shutil.copy2(src_p, tmp_asset)
                    os.replace(tmp_asset, dst_path)
                    attached_rel.append(f"inbox/assets/{dst_name}")
                except Exception:
                    tmp_asset.unlink(missing_ok=True)

        if attached_rel:
            prompt_text = (
                f"【已附带首帧参考图】`{', '.join(attached_rel)}`（请优先以该首帧图作为起始画面生成视频，保持主体与构图一致）\n\n"
                + prompt_text
            )

        payload: Dict[str, Any] = {
            "id": rid,
            "createdAt": created_at,
            "prompt": prompt_text,
            "answerLanguage": (answer_language or self.answer_language or "zh").strip(),
            "source": (source or self.source or "pane").strip(),
        }
        if attached_rel:
            payload["attachments"] = attached_rel
        ws = self.workspace_root if workspace_root is None else workspace_root.strip()
        if ws:
            payload["workspaceRoot"] = ws
        if active_file:
            payload["activeFile"] = active_file
        if context_file:
            payload["contextFile"] = context_file

        target_path = dirs["inbox"] / f"req-{rid}.json"
        tmp_path = dirs["inbox"] / f".tmp-req-{rid}-{uuid.uuid4().hex[:6]}.json"
        raw_bytes = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

        try:
            with open(tmp_path, "wb") as f:
                f.write(raw_bytes)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, target_path)
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            raise MuseRelayError(f"原子写入接力请求失败: {exc}") from exc

        return {
            "ok": True,
            "id": rid,
            "status": "queued",
            "createdAt": created_at,
            "paused": self.is_paused(),
            "request_file": target_path.name,
            "attachments": attached_rel,
            "prompt_length": len(prompt_text),
        }

    def cancel_queued_request(self, req_id: str) -> Dict[str, Any]:
        """将滞留在 inbox/ 中的待处理请求安全移入 archive/（加 cancelled- 前缀），避免死单堆积且不丢失记录。"""
        rid = validate_relay_id(req_id)
        dirs = self.ensure_layout()
        inbox_path = dirs["inbox"] / f"req-{rid}.json"
        if not inbox_path.is_file():
            return {"ok": False, "id": rid, "message": "该请求已不在 inbox 排队队列中。"}
        dst_path = dirs["archive"] / f"cancelled-req-{rid}.json"
        os.replace(inbox_path, dst_path)
        return {"ok": True, "id": rid, "status": "cancelled", "archived_as": dst_path.name}

    def find_artifacts_for_film(self, film_id: str) -> Dict[str, List[Dict[str, Any]]]:
        """按 film_id 关联扫描 artifacts/ 下各镜号历史 Muse 回传的图片/视频成品（按时间倒序）。"""
        if not self.configured:
            return {}
        slug = _sanitize_slug(film_id, fallback="", max_len=16)
        if not slug:
            return {}
        art_root = self._require_dir() / "artifacts"
        if not art_root.is_dir():
            return {}
        pat = re.compile(rf"^shot-{re.escape(slug)}-(\d+)-", re.I)
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for sub in sorted(art_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not sub.is_dir():
                continue
            m = pat.match(sub.name)
            if not m:
                continue
            shot_no = str(int(m.group(1)))
            media_items = [a for a in self.list_artifacts(sub.name) if a.get("kind") in ("image", "video")]
            if not media_items:
                continue
            grouped.setdefault(shot_no, []).append(
                {
                    "req_id": sub.name,
                    "artifacts": media_items,
                }
            )
        return grouped

    def list_artifacts(self, req_id: str) -> List[Dict[str, Any]]:
        """扫描 `artifacts/<id>/` 下由 Muse 回传的媒体成品（向前兼容）。"""
        if not self.configured:
            return []
        rid = validate_relay_id(req_id)
        art_dir = self._require_dir() / "artifacts" / rid
        if not art_dir.is_dir():
            return []
        items: List[Dict[str, Any]] = []
        for p in sorted(art_dir.iterdir(), key=lambda x: x.name):
            if not p.is_file() or p.name.startswith("."):
                continue
            size = p.stat().st_size
            if size <= 0:
                continue
            ext = p.suffix.lower()
            kind = "image" if ext in IMAGE_EXTS else ("video" if ext in VIDEO_EXTS else "file")
            items.append(
                {
                    "name": p.name,
                    "kind": kind,
                    "size_bytes": size,
                    "url": f"/api/muse-relay/artifacts/{rid}/{p.name}",
                }
            )
        return items

    def resolve_artifact_file(self, req_id: str, filename: str) -> Optional[Path]:
        """安全解析 `artifacts/<id>/<filename>`，严格拦截路径穿越。"""
        if not self.configured:
            return None
        rid = validate_relay_id(req_id)
        safe_name = os.path.basename(filename or "")
        if not safe_name or safe_name != filename or safe_name.startswith("."):
            return None
        base_dir = (self._require_dir() / "artifacts" / rid).resolve()
        candidate = (base_dir / safe_name).resolve()
        try:
            candidate.relative_to(base_dir)
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    def get_status(self, req_id: str) -> Dict[str, Any]:
        """查询单个接力 ID 的最新状态（配对 `outbox/res-<id>.json`、`archive/`、`inbox/` 与回传产物）。"""
        rid = validate_relay_id(req_id)
        root = self._require_dir()
        res_path = root / "outbox" / f"res-{rid}.json"
        if not res_path.is_file():
            arch_res_path = root / "archive" / f"res-{rid}.json"
            if arch_res_path.is_file():
                res_path = arch_res_path
        arch_path = root / "archive" / f"req-{rid}.json"
        inbox_path = root / "inbox" / f"req-{rid}.json"
        paused = self.is_paused()
        artifacts = self.list_artifacts(rid)

        if res_path.is_file():
            try:
                data = json.loads(res_path.read_text(encoding="utf-8"))
            except Exception as exc:
                return {
                    "ok": True,
                    "id": rid,
                    "status": "processing",
                    "paused": paused,
                    "message": f"检测到回答文件正在写入，稍后重试读取（{exc}）",
                    "artifacts": artifacts,
                }
            answer = str(data.get("answer") or "")
            answered_at = str(data.get("answeredAt") or "")
            is_err = answer.lstrip().upper().startswith("ERROR:")
            hook_restricted = bool(is_err and ("403" in answer or "事件钩子" in answer or "定时任务" in answer))
            return {
                "ok": True,
                "id": rid,
                "status": "failed" if is_err else "completed",
                "hook_restricted": hook_restricted,
                "paused": paused,
                "answeredAt": answered_at,
                "answer": answer,
                "artifacts": artifacts,
            }

        if arch_path.is_file():
            return {
                "ok": True,
                "id": rid,
                "status": "processing",
                "paused": paused,
                "message": "请求已归档，正在同步 Muse 回复...",
                "artifacts": artifacts,
            }

        if inbox_path.is_file():
            created_at = ""
            try:
                req_data = json.loads(inbox_path.read_text(encoding="utf-8"))
                created_at = str(req_data.get("createdAt") or "")
            except Exception:
                pass
            elapsed_sec = max(0, int(time.time() - inbox_path.stat().st_mtime))
            stalled = elapsed_sec >= 600
            stage_msg = ""
            st_file = root / "status" / f"st-{rid}.json"
            if st_file.is_file():
                try:
                    st_data = json.loads(st_file.read_text(encoding="utf-8"))
                    stage_msg = str(st_data.get("message") or "").strip()
                except Exception:
                    pass
            return {
                "ok": True,
                "id": rid,
                "status": "queued",
                "paused": paused,
                "stalled": stalled,
                "elapsed_sec": elapsed_sec,
                "createdAt": created_at,
                "message": stage_msg
                or (
                    "接力当前处于暂停状态（control.json paused=true）"
                    if paused
                    else (
                        f"已滞留排队超过 {elapsed_sec // 60} 分钟，可点击移出队列或改用多模态 API 直接生成"
                        if stalled
                        else "已投递至 inbox，等待 Muse 云电脑唤醒与回复（分钟级异步）..."
                    )
                ),
                "artifacts": artifacts,
            }

        return {
            "ok": False,
            "id": rid,
            "status": "not_found",
            "paused": paused,
            "message": "未找到对应的接力请求或回答记录。",
            "artifacts": [],
        }

    def list_recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        """列出最近的接力任务（合并 inbox / archive / outbox），便于刷新页面后继续跟踪进度。"""
        if not self.configured:
            return []
        root = self._require_dir()
        records: Dict[str, Dict[str, Any]] = {}

        def _scan_req(folder: Path, default_status: str) -> None:
            if not folder.is_dir():
                return
            for f in folder.glob("req-*.json"):
                rid = f.stem[4:]
                if not SAFE_ID_RE.match(rid):
                    continue
                mtime = f.stat().st_mtime
                if rid in records and records[rid]["_mtime"] >= mtime:
                    continue
                try:
                    data = json.loads(f.read_text(encoding="utf-8"))
                except Exception:
                    continue
                prompt_first = str(data.get("prompt") or "").strip().splitlines()
                title = prompt_first[0][:64] if prompt_first else rid
                records[rid] = {
                    "id": rid,
                    "title": title,
                    "status": default_status,
                    "createdAt": str(data.get("createdAt") or ""),
                    "answeredAt": "",
                    "answer_preview": "",
                    "source": str(data.get("source") or ""),
                    "_mtime": mtime,
                }

        _scan_req(root / "inbox", "queued")
        _scan_req(root / "archive", "processing")

        for res_dir in (root / "archive", root / "outbox"):
            if not res_dir.is_dir():
                continue
            for f in res_dir.glob("res-*.json"):
                rid = f.stem[4:]
                if not SAFE_ID_RE.match(rid):
                    continue
                mtime = f.stat().st_mtime
                try:
                    data = json.loads(f.read_text(encoding="utf-8"))
                except Exception:
                    continue
                answer = str(data.get("answer") or "")
                is_err = answer.lstrip().upper().startswith("ERROR:")
                rec = records.get(rid) or {
                    "id": rid,
                    "title": rid,
                    "createdAt": "",
                    "source": "",
                    "_mtime": mtime,
                }
                rec["status"] = "failed" if is_err else "completed"
                rec["answeredAt"] = str(data.get("answeredAt") or "")
                rec["answer_preview"] = answer[:160]
                rec["_mtime"] = max(rec["_mtime"], mtime)
                records[rid] = rec

        sorted_items = sorted(records.values(), key=lambda x: x["_mtime"], reverse=True)[: max(1, min(50, limit))]
        for it in sorted_items:
            it.pop("_mtime", None)
        return sorted_items
