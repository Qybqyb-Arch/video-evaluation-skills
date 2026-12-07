"""Rebuild the VBench 2.0 PDF from the audited score JSON."""
import argparse
import json
from pathlib import Path

from report_pdf import number, render_report


def export_pdf(path, data):
    rows = {}
    for dim, r in data["dimensions"].items():
        rows[dim] = {"value": r.get("score"), "status": r["status"],
                     "coverage": f"{r['n_videos']} / {r['expect']} 视频；有效 {r['n_valid']} {('组' if dim=='Diversity' else '条')}",
                     "state": "已核验" if r["status"]=="ok" else "未完成"}
    total = data.get("total_score")
    scope = "全量提示词" if data["scope"]=="full" else "提示词子集"
    scope += "；官方采样次数" if data.get("standard_sample_counts") else "；自定义或未记录采样次数"
    groups = [{"name": data.get("config") or "本次配置", "rows":rows,
               "summary": f"五类能力综合分：{total:.4f}" if number(total) else ""}]
    render_report(path,data.get("model"),scope,groups,["评分源码版本："+str(data.get("source_commit") or "未记录"),
                  "Diversity 的有效数按提示词组统计，其余维度按视频统计。"])


def native_pdf(path, folder, model=None):
    from collections import Counter
    files = list(folder.glob("*_eval_results.json"))
    if len(files) != 1:
        raise ValueError("Use an output directory containing exactly one current custom run.")
    result = files[0]
    native = json.loads(result.read_bytes())
    sidecar = result.with_name(result.name.replace("_eval_results.json","_full_info.json"))
    info = json.loads(sidecar.read_bytes()) if sidecar.exists() else []
    rows = {}
    for d,(v,items) in native.items():
        groups = [r.get("video_list",[]) for r in info if d in r["dimension"]]
        expected = [p for group in groups for p in group]
        actual = [r.get("video_path") for r in items]
        names = [group[0] for group in groups if group] if d=="Diversity" else expected
        ok = bool(names) and Counter(names)==Counter(actual) and number(v) and v!=-1
        rows[d] = {"value":v if number(v) and v!=-1 else None,"status":"ok" if ok else "partial",
                   "coverage":f"{len(expected)} 个输入；有效 {sum(number(r.get('video_results')) and r['video_results']!=-1 for r in items)} 项"}
    render_report(path,model,"自定义输入；名次仅作同维数值参考",[{"name":"自定义视频","rows":rows}])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--scores",type=Path)
    src.add_argument("--native-dir",type=Path)
    ap.add_argument("--model")
    ap.add_argument("--out",type=Path,required=True)
    args = ap.parse_args()
    if args.native_dir:
        native_pdf(args.out,args.native_dir,args.model)
    else:
        data=json.loads(args.scores.read_bytes())
        if args.model:
            data["model"]=args.model
        export_pdf(args.out,data)
