# -*- coding: utf-8 -*-
r"""
模块三：离线量化评测脚本 (Offline Eval Runner · 零 API 费用)

基于本地真实产出的拉片报告（data/breakdown_reports/*.json）与首帧视觉自检记录
（data/generated_images/*.critic.json），自动统计并输出可复现的量化评测报告：
1. 拆解质量对比（旧版自由文本基线 vs 新版 LangGraph 状态机）：
   - 强类型卡片完整率（时间轴 + 英/中 T2I 齐全）
   - 原片真实画幅 `--ar` 严格一致率
   - 编导纯净率（无表格竖线噪声、无扩散模型禁用否定词反噬）
   - `[画面不可见/模糊]` 缺失占比、状态机自动修复触发率与节点耗时
2. Vision Critic 首帧视觉自检反思收益：
   - V1 初始均分 vs 择优定稿均分、平均涨分、达标率、四维分项均分与 Best-of-N 防退化次数

运行方式：
  .\.venv_312\Scripts\python.exe eval/run_eval.py
"""
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent.graph_state import (  # noqa: E402
    _AR_TAIL_RE,
    _FORBIDDEN_NEGATIVE_PATTERNS,
    _FORBIDDEN_TABLE_NOISE_RE,
)

_BLIND_PLACEHOLDER_RE = re.compile(r"\[画面不可见/模糊")


def _parse_legacy_cards_from_markdown(markdown_text: str) -> List[Dict[str, str]]:
    """兼容旧版历史报告（无 raw_output.shot_cards 时从 Markdown 正文提取镜头卡片）。"""
    if not markdown_text:
        return []
    sections = re.split(r"(?=^###\s*镜头\s*\d+)", markdown_text, flags=re.MULTILINE)
    cards: List[Dict[str, str]] = []
    for sec in sections:
        header_m = re.match(r"^###\s*(镜头\s*\d+[^\r\n]*)", sec.strip())
        if not header_m:
            continue

        def _extract_block(label_pattern: str) -> str:
            m = re.search(
                rf"-\s*\*\*{label_pattern}\*\*[：:]\s*\r?\n([\s\S]*?)(?=\r?\n-\s*\*\*|\r?\n###|\r?\n---|\Z)",
                sec,
            )
            if not m:
                return ""
            return re.sub(r"^```[a-zA-Z]*\r?\n|\r?\n```$", "", m.group(1).strip()).strip()

        def _extract_per_second() -> str:
            m = re.search(
                r"-\s*\*\*(?:逐秒拆解时间轴|视频生成导演脚本)(?:（[^）]*）)?\*\*[：:]\s*\r?\n"
                r"([\s\S]*?)(?=\r?\n-\s*\*\*(?:剪辑与视听备注|首帧生图提示词|图生视频动态词)|\r?\n###|\r?\n---|\Z)",
                sec,
            )
            return m.group(1).strip() if m else ""

        per_second = _extract_per_second()
        t2i_en = _extract_block(r"首帧生图提示词（T2I\s*-\s*英文）")
        t2i_zh = _extract_block(r"首帧生图提示词（T2I\s*-\s*中文）")
        if any([per_second, t2i_en, t2i_zh]):
            cards.append({"title": header_m.group(1).strip(), "per_second": per_second, "t2i_en": t2i_en, "t2i_zh": t2i_zh})
    return cards


def _pct(num: int, den: int) -> float:
    return round((num / den) * 100.0, 1) if den > 0 else 0.0


def _avg(values: List[float]) -> Optional[float]:
    return round(sum(values) / len(values), 2) if values else None


def evaluate_breakdown_reports(reports_dir: Path) -> Dict[str, Any]:
    """扫描并分组评测所有拉片报告（legacy 旧版基线组 vs langgraph 新版状态机组）。"""
    groups: Dict[str, List[Dict[str, Any]]] = {"legacy": [], "langgraph": []}
    for fp in sorted(reports_dir.glob("*.json")):
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        raw_output = data.get("raw_output") if isinstance(data.get("raw_output"), dict) else {}
        is_lg = raw_output.get("orchestrator") == "langgraph"
        group_key = "langgraph" if is_lg else "legacy"

        final_answer = str(data.get("final_answer") or "")
        structured_cards = raw_output.get("shot_cards")
        cards = structured_cards if (isinstance(structured_cards, list) and structured_cards) else _parse_legacy_cards_from_markdown(final_answer)

        shots_preview = data.get("shots_preview") if isinstance(data.get("shots_preview"), dict) else {}
        video_meta = shots_preview.get("video") if isinstance(shots_preview.get("video"), dict) else {}
        measured_ar = str(video_meta.get("aspect_ratio") or "").strip()
        expected_ar = measured_ar or "9:16"
        expected_shot_count = int(shots_preview.get("shot_count") or len(shots_preview.get("shots") or []))

        total_shots = len(cards)
        complete_shots = 0
        ar_matched_shots = 0
        clean_no_noise_shots = 0
        clean_no_neg_shots = 0
        blind_shots = 0

        for c in cards:
            per_sec = str(c.get("per_second") or "").strip()
            t2i_en = str(c.get("t2i_en") or "").strip()
            t2i_zh = str(c.get("t2i_zh") or "").strip()
            if per_sec and t2i_en and t2i_zh:
                complete_shots += 1
            ar_m = _AR_TAIL_RE.search(t2i_en)
            if ar_m and ar_m.group(1).replace(" ", "") == expected_ar:
                ar_matched_shots += 1
            combined = f"{per_sec}\n{t2i_en}\n{t2i_zh}"
            has_table_noise = bool(_FORBIDDEN_TABLE_NOISE_RE.search(combined) or " | " in per_sec)
            if not has_table_noise:
                clean_no_noise_shots += 1
            has_neg = any(pat.search(combined) for pat, _ in _FORBIDDEN_NEGATIVE_PATTERNS)
            if not has_neg:
                clean_no_neg_shots += 1
            if _BLIND_PLACEHOLDER_RE.search(combined):
                blind_shots += 1

        node_ms: Dict[str, int] = {}
        for tr in raw_output.get("graph_trace") or []:
            if isinstance(tr, dict) and tr.get("node"):
                node_name = str(tr["node"])
                node_ms[node_name] = node_ms.get(node_name, 0) + int(tr.get("elapsed_ms") or 0)

        groups[group_key].append(
            {
                "file_name": fp.name,
                "created_at": data.get("created_at", ""),
                "model": data.get("model", ""),
                "expected_ar": expected_ar,
                "has_measured_ar": bool(measured_ar),
                "expected_shot_count": expected_shot_count,
                "parsed_shot_count": total_shots,
                "complete_shots": complete_shots,
                "ar_matched_shots": ar_matched_shots,
                "clean_no_noise_shots": clean_no_noise_shots,
                "clean_no_neg_shots": clean_no_neg_shots,
                "blind_shots": blind_shots,
                "shot_count_aligned": (expected_shot_count == 0 or total_shots == expected_shot_count),
                "repair_rounds": int(raw_output.get("repair_rounds") or 0),
                "validation_passed": bool(raw_output.get("validation_passed", False)),
                "used_fallback_markdown": bool(raw_output.get("used_fallback_markdown", False)),
                "node_ms": node_ms,
            }
        )

    summary: Dict[str, Any] = {}
    for key, items in groups.items():
        shot_sum = sum(x["parsed_shot_count"] for x in items)
        complete_sum = sum(x["complete_shots"] for x in items)
        ar_sum = sum(x["ar_matched_shots"] for x in items)
        noise_clean_sum = sum(x["clean_no_noise_shots"] for x in items)
        neg_clean_sum = sum(x["clean_no_neg_shots"] for x in items)
        blind_sum = sum(x["blind_shots"] for x in items)

        node_buckets: Dict[str, List[float]] = {}
        for it in items:
            for n, ms in (it["node_ms"] or {}).items():
                node_buckets.setdefault(n, []).append(float(ms))

        summary[key] = {
            "report_count": len(items),
            "total_parsed_shots": shot_sum,
            "shot_field_complete_rate_pct": _pct(complete_sum, shot_sum),
            "ar_strict_match_rate_pct": _pct(ar_sum, shot_sum),
            "table_noise_free_rate_pct": _pct(noise_clean_sum, shot_sum),
            "negative_word_free_rate_pct": _pct(neg_clean_sum, shot_sum),
            "blind_placeholder_rate_pct": _pct(blind_sum, shot_sum),
            "shot_count_aligned_reports": sum(1 for x in items if x["shot_count_aligned"]),
            "validation_pass_rate_pct": _pct(sum(1 for x in items if x["validation_passed"]), len(items)) if key == "langgraph" else None,
            "auto_repair_trigger_rate_pct": _pct(sum(1 for x in items if x["repair_rounds"] > 0), len(items)) if key == "langgraph" else None,
            "avg_node_elapsed_ms": {k: _avg(v) for k, v in node_buckets.items()},
            "reports": items,
        }
    return summary


def evaluate_vision_critic_sidecars(images_dir: Path) -> Dict[str, Any]:
    """扫描 data/generated_images/*.critic.json，量化统计首帧视觉反思收益。"""
    records: List[Dict[str, Any]] = []
    for sc in sorted(images_dir.glob("*.critic.json")):
        try:
            data = json.loads(sc.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or not data.get("enabled"):
            continue
        if data.get("final_score") is None:
            continue
        rounds = data.get("rounds") or []
        best_no = int(data.get("best_round") or len(rounds) or 1)
        best_r = next((r for r in rounds if int(r.get("round") or 0) == best_no), rounds[-1] if rounds else {})
        best_crit = best_r.get("critique") if isinstance(best_r, dict) else {}
        records.append(
            {
                "sidecar_file": sc.name,
                "total_rounds": int(data.get("total_rounds") or len(rounds) or 1),
                "reflected_rounds": int(data.get("reflected_rounds") or 0),
                "best_round": best_no,
                "first_score": float(data.get("first_score")) if data.get("first_score") is not None else float(data["final_score"]),
                "final_score": float(data["final_score"]),
                "improved_delta": float(data.get("improved_delta") or 0.0),
                "passed": bool(data.get("passed", False)),
                "best_of_n_rolled_back": bool(len(rounds) > 1 and best_no < len(rounds)),
                "dimensions": {
                    "composition": float(best_crit.get("composition_score", 0.0)) if isinstance(best_crit, dict) else 0.0,
                    "subject": float(best_crit.get("subject_score", 0.0)) if isinstance(best_crit, dict) else 0.0,
                    "lighting_color": float(best_crit.get("lighting_color_score", 0.0)) if isinstance(best_crit, dict) else 0.0,
                    "camera_aspect": float(best_crit.get("camera_aspect_score", 0.0)) if isinstance(best_crit, dict) else 0.0,
                },
            }
        )

    total = len(records)
    reflected = [r for r in records if r["reflected_rounds"] > 0]
    return {
        "sample_count": total,
        "avg_first_score": _avg([r["first_score"] for r in records]),
        "avg_final_score": _avg([r["final_score"] for r in records]),
        "overall_avg_delta": _avg([r["final_score"] - r["first_score"] for r in records]),
        "reflect_triggered_count": len(reflected),
        "reflect_trigger_rate_pct": _pct(len(reflected), total),
        "reflected_avg_delta": _avg([r["improved_delta"] for r in reflected]),
        "pass_rate_pct": _pct(sum(1 for r in records if r["passed"]), total),
        "best_of_n_rollback_count": sum(1 for r in records if r["best_of_n_rolled_back"]),
        "avg_dimensions": {
            dim: _avg([r["dimensions"][dim] for r in records if r["dimensions"][dim] > 0])
            for dim in ("composition", "subject", "lighting_color", "camera_aspect")
        },
        "samples": records,
    }


def render_eval_markdown(payload: Dict[str, Any]) -> str:
    """将评测结果渲染为可直接用于复盘和面试展示的简体中文 Markdown 报告。"""
    bd = payload["breakdown_eval"]
    lg = bd["legacy"]
    ng = bd["langgraph"]
    vc = payload["vision_critic_eval"]

    def _fmt(v: Any, suffix: str = "") -> str:
        return "暂无样本" if v is None else f"{v}{suffix}"

    lines = [
        "# 抖音爆款拉片与视觉反思智能体 · 离线量化评测报告",
        "",
        f"- **评测时间**：{payload['generated_at']}",
        f"- **报告样本目录**：`{payload['reports_dir']}`",
        f"- **质检样本目录**：`{payload['images_dir']}`",
        "",
        "## 一、拆解链路质量对比（旧版自由文本基线 vs 新版 LangGraph 状态机）",
        "",
        "| 核心评测指标 | 旧版基线（Legacy） | 新版状态机（LangGraph） |",
        "| :--- | :---: | :---: |",
        f"| 评测报告数 / 镜头总数 | {lg['report_count']} 份 / {lg['total_parsed_shots']} 镜 | {ng['report_count']} 份 / {ng['total_parsed_shots']} 镜 |",
        f"| 镜头三要素完整率（时间轴 + 英/中 T2I） | {lg['shot_field_complete_rate_pct']}% | {_fmt(ng['shot_field_complete_rate_pct'], '%') if ng['report_count'] else '待实测积累样本'} |",
        f"| 原片真实画幅 `--ar` 严格一致率 | {lg['ar_strict_match_rate_pct']}% | {_fmt(ng['ar_strict_match_rate_pct'], '%') if ng['report_count'] else '待实测积累样本'} |",
        f"| 零表格竖线噪声纯净率 | {lg['table_noise_free_rate_pct']}% | {_fmt(ng['table_noise_free_rate_pct'], '%') if ng['report_count'] else '待实测积累样本'} |",
        f"| 零禁用否定词反噬纯净率 | {lg['negative_word_free_rate_pct']}% | {_fmt(ng['negative_word_free_rate_pct'], '%') if ng['report_count'] else '待实测积累样本'} |",
        f"| `[画面不可见/模糊]` 盲猜占位比例（越低越好） | {lg['blind_placeholder_rate_pct']}% | {_fmt(ng['blind_placeholder_rate_pct'], '%') if ng['report_count'] else '待实测积累样本'} |",
        f"| 状态机规则校验最终通过率 | - | {_fmt(ng['validation_pass_rate_pct'], '%') if ng['report_count'] else '待实测积累样本'} |",
        f"| 校验失败自动修复触发率 | - | {_fmt(ng['auto_repair_trigger_rate_pct'], '%') if ng['report_count'] else '待实测积累样本'} |",
        "",
    ]

    if ng["avg_node_elapsed_ms"]:
        lines.append("### 新版状态机各节点平均耗时")
        for node, ms in ng["avg_node_elapsed_ms"].items():
            lines.append(f"- `{node}`：{ms} ms")
        lines.append("")

    lines.extend(["## 二、首帧视觉自检与反思闭环收益（Vision Critic Agent）", ""])
    if vc["sample_count"] == 0:
        lines.append("> 当前尚无真机 `.critic.json` 质检样本。启动本地工作台并开启「首帧视觉自检（Critic Agent）」生成首帧图后，再次运行 `eval/run_eval.py` 即可自动汇总真实反思收益。")
    else:
        dims = vc["avg_dimensions"]
        lines.extend(
            [
                f"- **有效质检样本数**：{vc['sample_count']} 镜（触发自动反思重绘 {vc['reflect_triggered_count']} 镜，占比 {vc['reflect_trigger_rate_pct']}%）",
                f"- **V1 初始均分 → 择优定稿均分**：`{_fmt(vc['avg_first_score'])} / 10` → `{_fmt(vc['avg_final_score'])} / 10`（全样本均变 `{_fmt(vc['overall_avg_delta'])}`，触发重绘样本平均涨分 `{_fmt(vc['reflected_avg_delta'])}`）",
                f"- **最终视觉一致度达标率**：`{vc['pass_rate_pct']}%`",
                f"- **Best-of-N 防退化回锁次数**：{vc['best_of_n_rollback_count']} 次（重绘偶发退化时自动保底保留高分轮次）",
                f"- **四维分项均分**：构图占比 `{_fmt(dims['composition'])}` | 主体还原 `{_fmt(dims['subject'])}` | 光影色板 `{_fmt(dims['lighting_color'])}` | 质感画幅 `{_fmt(dims['camera_aspect'])}`",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def run_offline_eval(
    reports_dir: Path,
    images_dir: Path,
    output_dir: Path,
    save: bool = True,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "reports_dir": str(reports_dir),
        "images_dir": str(images_dir),
        "breakdown_eval": evaluate_breakdown_reports(reports_dir),
        "vision_critic_eval": evaluate_vision_critic_sidecars(images_dir),
    }
    md_text = render_eval_markdown(payload)
    saved: Dict[str, str] = {}
    if save:
        output_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = output_dir / f"eval_summary_{ts}.json"
        md_path = output_dir / f"eval_summary_{ts}.md"
        latest_md = output_dir / "latest_eval.md"
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path.write_text(md_text, encoding="utf-8")
        latest_md.write_text(md_text, encoding="utf-8")
        saved = {"json": str(json_path), "markdown": str(md_path), "latest_markdown": str(latest_md)}
    return {"payload": payload, "markdown": md_text, "saved": saved}


def main() -> int:
    parser = argparse.ArgumentParser(description="抖音拉片与视觉反思智能体离线量化评测脚本（零 API 费用）")
    parser.add_argument("--reports-dir", default=str(ROOT_DIR / "data" / "breakdown_reports"), help="拉片报告 JSON 目录")
    parser.add_argument("--images-dir", default=str(ROOT_DIR / "data" / "generated_images"), help="首帧图与 .critic.json 目录")
    parser.add_argument("--output-dir", default=str(ROOT_DIR / "data" / "eval_reports"), help="评测报告输出目录")
    parser.add_argument("--no-save", action="store_true", help="仅终端打印结果，不落盘报告文件")
    args = parser.parse_args()

    res = run_offline_eval(
        reports_dir=Path(args.reports_dir),
        images_dir=Path(args.images_dir),
        output_dir=Path(args.output_dir),
        save=not args.no_save,
    )
    print(res["markdown"])
    if res["saved"]:
        print(f"评测报告已保存：{res['saved']['latest_markdown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
