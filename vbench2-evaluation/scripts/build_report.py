"""Render audited standard VBench-2.0 results as Markdown."""
import argparse
from pathlib import Path

from make_tasks import load_json


def cell(value):
    if value is None:
        return "—"
    return str(value).replace("|", r"\|").replace("\n", " ")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = load_json(args.scores)
    if Path(args.out).suffix.lower() == ".pdf":
        from finish_report import export_pdf
        export_pdf(Path(args.out),data)
        return
    summary = data["summary"]
    scope = "全量计划" if data["scope"] == "full" else "官方提示词子集"
    lines = [f"# VBench-2.0 评测报告 · {scope}", "",
             f"生成模型 {cell(data['model'])} · 配置 {cell(data['config'])} · 评分源码 {cell(data['source_commit'])}",
             "", f"已核验 {summary['ok']} / {summary['total']} 个计划维度。", "",
             "| 维度 | 已核对视频 / 计划 | 有效 / 无效评分项 | 单位 | 官方维度分 | 状态或原因 |",
             "|---|---:|---:|---|---:|---|"]
    for dim, rec in data["dimensions"].items():
        lines.append(f"| {dim} | {rec['n_videos']} / {rec['expect']} | {rec['n_valid']} / {rec['n_invalid']} "
                     f"| {rec['unit']} | {cell(rec['score'])} | {cell(rec['error'] or rec['status'])} |")
    if data.get("standard_sample_counts") is False:
        lines.extend(["", "本次按指定重复次数采样，属于自定义评测。"])
    for dim, rec in data["dimensions"].items():
        if "prompt_count" in rec:
            lines.append(f"{dim}：{rec['prompt_count']} 个提示词 × {rec['videos_per_prompt']} 次。")
    if "total_score" in data:
        lines.extend(["", "## 五类能力与总分", ""])
        lines.extend(f"- {name}　{score:.6f}" for name, score in data["group_scores"].items())
        lines.append(f"- 总分　{data['total_score']:.6f}")
    lines.extend(["", f"逐维原始结果路径见 {Path(args.scores).name}。"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
