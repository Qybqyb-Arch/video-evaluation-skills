"""Audit the six local metrics of one named run and report available Scheme-2 weight."""
import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

from make_subset_prompts import read, write_json, rounds


# Module, display name, official output layout, raw score field and effective count.
METRICS = {
    "q_align": ("Vis", "q_align/{tag}.csv", "mean_score", "n"),
    "audiobox": ("Aud (PQ)", "audiobox_aesthetic/{tag}.csv", "mean_PQ", "n"),
    "syncformer": ("AV", "av_sync/{tag}.csv", "mean_abs_offset_cont_sec", "n"),
    "syncnet": ("Lip", "syncnet/{tag}/result.csv", "mean_abs_offset_frames", "n_tracks_pass_conf"),
    "videophy": ("Lo-Phy", "videophy2/{tag}.csv", "mean_score", "n"),
    "facial": ("Face", "facial/{tag}/eval_results.json", "mean_score_total", "count_scored_total"),
}


def tag_arg(value):
    if not re.fullmatch(r"[\w-]+", value):
        raise argparse.ArgumentTypeError("Use a run tag containing letters, digits, underscores or hyphens")
    return value


def score_result(root, tag, module, plan):
    name, template, field, size = METRICS[module]
    path = root / template.format(tag=tag)
    record = {"metric": name, "source": str(path), "n": None, "unit": "tracks" if module == "syncnet" else "videos",
              "raw": None, "status": "unavailable", "weight": 0.6 / 7 if module in ("videophy", "facial") else 0.1}
    if plan.get("round_layout"):
        samples = [score_result(root / folder, tag, module, subplan) for folder, subplan in rounds(plan)]
        record["rounds"] = samples
        if any(r["status"] != "ok" for r in samples):
            record["reason"] = "One or more sample rounds incomplete"
            return record
        n = sum(r["n"] for r in samples)
        record.update(status="ok", n=n, raw=sum(r["raw"] * r["n"] for r in samples) / n,
                      normalized=sum(r["normalized"] * r["n"] for r in samples) / n)
        return record
    try:
        planned_paths = {t["video"] for t in plan["tasks"]}
        if module == "facial":
            data = read(path)
            row = data["overall"]
            included = []
            for item in data["results"]:
                rel = "/".join(item["video_path"].replace("\\", "/").split("/")[-2:])
                if rel not in planned_paths and item["status"] == "missing_video":
                    continue  # Full expected-face labels can include out-of-subset prompts.
                if rel not in planned_paths or item["status"] not in ("ok", "no_faces_detected", "no_tracklets", "no_clusters"):
                    raise ValueError(f"Unexpected or failed Face input: {rel}")
                if item["status"] == "ok":
                    included.append(rel)
            if len(set(included)) != len(included) or len(included) != int(row[size]):
                raise ValueError("Face count differs from per-video results")
        else:
            key, label = ("class", "TOTAL") if module == "syncnet" else ("folder", "__ALL__")
            with path.open(newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            totals = [row for row in rows if row[key] == label]
            if len(totals) != 1:
                raise ValueError("Missing or duplicate overall row")
            row = totals[0]
        n = int(row[size])
        record["n"] = n
        if module == "syncnet" and (float(row["conf_th"]) != 1.0 or int(row["failures"]) != 0
                                    or int(row["n_videos_total"]) != len(planned_paths)):
            raise ValueError("Check SyncNet threshold, input count and failed videos")
        if n <= 0:
            raise ValueError("No contributing samples")
        if module == "syncformer" and not row.get(field):
            field = "mean_abs_offset_argmax_sec"
        value = float(row[field])
        if not math.isfinite(value):
            raise ValueError("Non-finite score")
        record.update(raw=value, field=field)
        expected = Counter(t["category"] for t in plan["tasks"])
        if module == "facial" and n > sum(expected.values()):
            raise ValueError("Scored more videos than planned")
        if module not in ("facial", "syncnet"):
            actual = {r[key]: int(r[size]) for r in rows if r[key] != label}
            if len(actual) != len(rows)-1 or actual != dict(expected) or n != sum(expected.values()):
                raise ValueError("Video counts by category differ from plan")
            detail = path.with_name(f"{tag}_per_video.csv")
            if detail.exists():
                with detail.open(newline="", encoding="utf-8-sig") as f:
                    names = ["/".join(r["video_path"].replace("\\", "/").split("/")[-2:]) for r in csv.DictReader(f)]
                if len(names) != len(planned_paths) or set(names) != planned_paths:
                    raise ValueError("Per-video identities differ from plan")
        normal = {"q_align": value * 100, "audiobox": value * 10, "syncformer": 100 * (1 - value / 0.5),
                  "syncnet": 100 * (1 - value / 8), "videophy": value * 20, "facial": value}
        record.update(status="ok", normalized=max(0, min(100, normal[module])))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        record["reason"] = str(exc)
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tag", "--run-tag", required=True, type=tag_arg)
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--modules", choices=METRICS, nargs="+", default=list(METRICS))
    ap.add_argument("--save-json", type=Path)
    ap.add_argument("--report", type=Path, help="Optional Markdown report")
    ap.add_argument("--model")
    ap.add_argument("--source-commit")
    a = ap.parse_args()
    plan = read(a.plan)
    metrics = [score_result(a.out_dir.resolve(), a.tag, m, plan) for m in dict.fromkeys(a.modules)]
    valid = [m for m in metrics if m["status"] == "ok"]
    weight = sum(m["weight"] for m in valid)
    result = {"run_tag": a.tag, "model": a.model, "source_commit": a.source_commit,
              "plan": str(a.plan.resolve()), "planned_videos": len(plan["tasks"]), "prompt_count": plan.get("prompt_count", len(plan["tasks"])), "videos_per_prompt": plan.get("videos_per_prompt", 1), "metrics": metrics,
              "metrics_available": len(valid), "benchmark_metrics": 11, "weight_coverage": weight,
              "partial_score": sum(m["weight"] * m["normalized"] for m in valid) / weight if weight else None}
    if a.save_json:
        write_json(a.save_json, result)
    pdf_path = (a.save_json or a.report or (a.out_dir / (a.tag + "_report.json"))).with_suffix(".pdf")
    from finish_report import export_pdf
    export_pdf(a.report if a.report and a.report.suffix.lower()==".pdf" else pdf_path, result)
    if a.report and a.report.suffix.lower()!=".pdf":
        lines = [f"# AVGen-Bench · {a.tag}", "", f"生成模型 {a.model or '未记录'}，评分源码 {a.source_commit or '未记录'}。",
                 "", f"{result['prompt_count']} 个提示词 × {result['videos_per_prompt']} 次，计划 {len(plan['tasks'])} 条视频，{len(valid)}/11 项有效，Scheme-2 权重覆盖率 {weight:.2%}。",
                 "", "| 指标 | 有效数 | 单位 | 原始值 | 状态 |", "|---|---:|---|---:|---|"]
        for m in metrics:
            raw = m['raw'] if m['status'] == 'ok' else '—'
            reason = m.get('reason', '已核验').replace('|', '／')
            lines.append(f"| {m['metric']} | {m['n'] if m['n'] is not None else '—'} | {m['unit']} | {raw} | {reason} |")
        if weight:
            lines.extend(["", f"可用指标参考分 {result['partial_score']:.3f}。"])
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(len(valid) != len(metrics))


if __name__ == "__main__":
    raise SystemExit(main())
