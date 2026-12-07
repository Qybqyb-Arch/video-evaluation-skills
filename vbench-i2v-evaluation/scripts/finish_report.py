"""Rebuild an I2V report from a verified per-dimension summary."""
import argparse
import json
from pathlib import Path

from report_pdf import render_report


def export_pdf(path,data,model=None):
    rows={}
    for dim,r in data["dimensions"].items():
        rows[dim]={"value":r.get("raw_score"),"status":"ok" if dim not in data["errors"] else "partial",
                   "coverage": f"{r['scored'] if r.get('scored') is not None else '—'} / {r['expected']} 视频"}
    totals=data.get("official_formula")
    summary=(f"官方九维综合分：{totals['total']:.4f}" if totals else "")
    scope="全量配对" if data["protocol"]=="full" else "抽样配对"
    render_report(path, model or data.get("model"),scope,[{"name":"图生视频","rows":rows,"summary":summary}],
                  [f"参考图比例 {data['ratio']}；计划 {data['unique_videos_planned']} 个不同视频，每对 {data['videos_per_prompt']} 次。",
                   "官方 I2V 榜有 9 个对应维度。时间闪烁单列本地结果。"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--model")
    a=ap.parse_args()
    export_pdf(a.out,json.loads(a.scores.read_bytes()),a.model)
