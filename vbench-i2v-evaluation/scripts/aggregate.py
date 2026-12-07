"""Audit planned samples and summarize official raw scores."""
import argparse
from pathlib import Path
import sys

from make_tasks import build, digest, load, save
from run_dim import audit


def coverage(plan, dim):
    return {(t["prompt"], t["image_name"], t["index"], t["output_name"])
            for t in plan["tasks"] if dim in t["dimensions"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("tasks", "results-root", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--repo", type=Path, help="official checkout used to score and compute the full total")
    ap.add_argument("--report", type=Path, help="also write a Markdown table")
    ap.add_argument("--model", help="generation model name for the report")
    a = ap.parse_args()
    plan = load(a.tasks)
    plan_id = digest(plan)
    report = {"protocol": plan["mode"], "ratio": plan["ratio"], "videos_per_prompt": plan["videos_per_pair"], "plan_digest": plan_id,
              "unique_videos_planned": len(plan["tasks"]), "dimensions": {}, "errors": {}}
    for dim in plan["dimensions"]:
        tasks = [t for t in plan["tasks"] if dim in t["dimensions"]]
        try:
            record = load(a.results_root / dim / "results.json")
            if record["plan_digest"] != plan_id:
                raise ValueError("result belongs to another plan")
            raw = record[dim]
            audit(dim, raw, tasks)
            item = {"prompts": len({t["prompt"] for t in tasks}), "expected": len(tasks), "scored": len(raw[-1]), "raw_score": raw[0]}
            if dim == "camera_motion":
                item["by_camera_type"] = raw[1]
            report["dimensions"][dim] = item
        except (OSError, KeyError, ValueError, TypeError) as exc:
            report["errors"][dim] = str(exc)
            report["dimensions"][dim] = {"expected": len(tasks), "scored": None, "raw_score": None}
    if a.repo and plan["mode"] == "full" and plan["videos_per_pair"] == 5:
        scripts = a.repo.resolve() / "scripts"
        sys.path.insert(0, str(scripts))
        import cal_i2v_final_score as official
        dims = list(official.I2VKEY)
        meta = load(a.repo / "vbench2_beta_i2v" / "vbench2_i2v_full_info.json")
        standard = build(meta, dims, "full", None, 5, plan["ratio"], 0)
        if all(d in report["dimensions"] and d not in report["errors"]
               and coverage(plan, d) == coverage(standard, d) for d in dims):
            scores = {official.I2VKEY[d]: report["dimensions"][d]["raw_score"] for d in dims}
            normal = official.get_nomalized_score(scores)
            quality = official.get_i2v_quality_score(normal)
            condition = official.get_i2v_score(normal)
            report["official_formula"] = {"quality": quality, "i2v": condition,
                                          "total": official.get_final_score(quality, condition)}
    report["model"] = a.model
    save(a.out, report)
    from finish_report import export_pdf
    export_pdf(a.report if a.report and a.report.suffix.lower()==".pdf" else a.out.with_suffix(".pdf"), report)
    if a.report and a.report.suffix.lower()!=".pdf":
        lines = ["# VBench-I2V", "", f"每个图文配对计划 {plan['videos_per_pair']} 次。计划：{plan['mode']}；裁剪比例：{plan['ratio']}；计划视频：{len(plan['tasks'])}。",
                 "", "| 维度 | 计划条数 | 有效条数 | 原始分 |", "|---|---:|---:|---:|"]
        for d, row in report["dimensions"].items():
            score = row["raw_score"]
            display = f"{score:.6f}" if score is not None else "待补评"
            lines.append(f"| {d} | {row['expected']} | {row['scored'] if score is not None else '—'} | {display} |")
        if "official_formula" in report:
            lines.extend(["", f"官方九维公式总分：{report['official_formula']['total']:.6f}"])
        elif plan["mode"] != "full":
            lines.extend(["", "抽样评测，仅报告各维原始分。"])
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(a.out.resolve())
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
