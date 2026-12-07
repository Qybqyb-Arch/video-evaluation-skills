"""Build the AVGen-Bench PDF for a local summary or official Scheme-2 results."""
import argparse
import json
from pathlib import Path

from report_pdf import number, render_report


def export_pdf(path, data):
    rows={}
    for r in data["metrics"]:
        rows[r["metric"]]={"value":r.get("raw"),"status":r["status"],
                           "coverage":f"{r['n'] if r.get('n') is not None else '—'} {'条轨迹' if r['unit']=='tracks' else '个视频'}"}
    render_report(path,data.get("model"),f"计划 {data['planned_videos']} 个视频，{len(rows)} 项指标",
                  [{"name":data["run_tag"],"rows":rows,"summary":f"有效指标 {data['metrics_available']} 项；Scheme-2 权重覆盖 {data['weight_coverage']:.1%}。"}],
                  [f"{data.get('prompt_count','未记录')} 个提示词，每个生成 {data.get('videos_per_prompt','未记录')} 次。评分源码：{data.get('source_commit') or '未记录'}。",
                   "Lip 的计数单位为通过阈值的轨迹。AV 和 Lip 记录偏移误差，数值越小越好。"])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    modes=ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--scores",type=Path)
    modes.add_argument("--official-json",type=Path,nargs="+",help="official aggregate_score.py exports, one per round")
    ap.add_argument("--model")
    ap.add_argument("--plan",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    if a.scores:
        data=json.loads(a.scores.read_bytes())
        if a.model:
            data["model"]=a.model
        export_pdf(a.out,data)
        return
    groups=[]
    for i,p in enumerate(a.official_json):
        data=json.loads(p.read_bytes())
        if data.get("scheme")!="Scheme-2":
            ap.error(f"Unexpected score file: {p}")
        rows={}
        for rec in data["metrics"]:
            name=rec["name"]
            value=rec.get("raw_value")
            ok=bool(rec.get("available")) and number(value)
            rows["Aud (PQ)" if name=="Aud" else name]={"value":value,"status":"ok" if ok else "missing",
                        "coverage":"官方汇总未附计数","state":"官方输出" if ok else "未完成"}
        groups.append({"name":f"第 {i+1} 轮 · {p.name}","rows":rows,
                       "summary":f"权重覆盖 {data['coverage']:.1%}。"})
    plan=json.loads(a.plan.read_bytes()) if a.plan else {}
    scope=f"{len(plan['tasks'])} 个计划视频" if plan else "以对应官方评分运行的输入为准"
    render_report(a.out,a.model,scope,groups,["各轮采用官方 Scheme-2 原始文件。榜单逐项比较采用各项原始单位。"])


if __name__=="__main__":
    main()
