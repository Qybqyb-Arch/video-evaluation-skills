"""Finish a single VBench run or a multi-configuration export as one PDF."""
import argparse
from collections import Counter
import json
from pathlib import Path

from report_pdf import BENCHMARK, number, render_report


def read(path):
    return json.loads(Path(path).read_bytes())


def from_export(data):
    groups = []
    for cfg, rec in data["three_config"]["configs"].items():
        if not any(item.get("available") or item.get("status") == "error" for item in rec["dimensions"].values()):
            continue
        rows = {d: {"value": v.get("score"), "status": v.get("status"), "coverage": f"{v.get('n') or 0} / {v['expect']}",
                    "state": "汇总核验通过" if v.get("status") == "ok" else "未完成"} for d,v in rec["dimensions"].items()}
        groups.append({"name":cfg,"rows":rows})
    return groups


def from_directory(folder, meta, dims):
    counts = {}
    planned = {}
    if meta:
        data = read(meta)
        for item in data["items"] if isinstance(data,dict) else data:
            for dim in item.get("dimensions",item.get("dimension",[])):
                counts[dim] = counts.get(dim,0) + 1
                if "video_name" in item:
                    planned.setdefault(dim,[]).append(item["video_name"])
    def basename(value):
        return str(value).replace(chr(92),"/").rsplit("/",1)[-1]
    def matches(dim, observed):
        names = planned.get(dim)
        if not names:
            return False
        expected_set = set(names)
        translated = []
        for name in observed:
            if dim == "human_action" and name not in expected_set and "-" in name:
                name = name.split("-",1)[1]
            translated.append(name)
        return Counter(names) == Counter(translated) and len(set(translated)) == len(translated)
    rows = {dim: {"status":"missing","state":"无结果","coverage":f"— / {counts.get(dim,'—')}"} for dim in dims}
    for dim in dims:
        p = folder / (dim + "_result.json")
        if p.is_file():
            item = read(p)
            expected = counts.get(dim)
            raw, n = item.get("average_score"), item.get("n")
            observed = [basename(r["video_path"]) for r in item.get("video_scores",[])
                        if isinstance(r,dict) and "video_path" in r]
            ok = number(raw) and not item.get("error") and n and n == expected and matches(dim,observed)
            rows[dim] = {"value": raw,"status":"ok" if ok else "partial",
                         "state":"已核验" if ok else "覆盖待核验","coverage":f"{n or 0} / {expected or '—'}"}
    found = set()
    for p in sorted(folder.rglob("*_eval_results.json")):
        native = read(p)
        for dim, result in native.items():
            if dim not in rows:
                continue
            if dim in found or (folder/(dim+"_result.json")).is_file():
                raise ValueError(f"Multiple results for {dim}; select one configuration/run.")
            found.add(dim)
            raw, details = result
            sidecar = p.with_name(p.name.replace("_eval_results.json","_full_info.json"))
            listed = [basename(v) for r in read(sidecar) if dim in r.get("dimension",[]) for v in r["video_list"]] if sidecar.exists() else []
            observed = [basename(r["video_path"]) for r in details if isinstance(r,dict) and "video_path" in r]
            ok = bool(listed) and number(raw) and len(set(listed))==len(listed) and Counter(listed)==Counter(observed)
            if dim in counts:
                ok = ok and len(observed)==counts[dim] and matches(dim,observed)
            rows[dim] = {"value":raw,"status":"ok" if ok else "partial","state":"明细匹配" if ok else "覆盖待核验",
                         "coverage":f"{len(observed)} / {counts.get(dim,len(listed) or '—')}"}
    return rows


def export_pdf(path, data):
    summary=data["summary"]
    groups=from_export(data)
    if not groups:
        groups=[{"name":"配置均未完成","rows":{k:{"status":"missing"} for k in read(BENCHMARK)["metrics"]}}]
    render_report(path,data.get("model"),"官方提示词子集",groups,
                  [f"每维 {summary.get('per_dim','未记录')} 个提示词；每个提示词 {summary.get('videos_per_prompt','未记录')} 次。",
                   "数据来源：本次导出的逐配置评分清单。"])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    source=ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--scores",type=Path)
    source.add_argument("--results-dir",type=Path)
    ap.add_argument("--meta",type=Path,help="expanded per-video metadata for the chosen run")
    ap.add_argument("--dimensions",nargs="+",choices=list(read(BENCHMARK)["metrics"]))
    ap.add_argument("--model")
    ap.add_argument("--config")
    ap.add_argument("--scope",default="按本次运行清单")
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    if a.scores:
        data=read(a.scores)
        if a.model:
            data["model"]=a.model
        export_pdf(a.out,data)
    else:
        if not a.results_dir.is_dir():
            ap.error("Result directory is missing")
        rows=from_directory(a.results_dir,a.meta,a.dimensions or list(read(BENCHMARK)["metrics"]))
        render_report(a.out,a.model,a.scope,[{"name":a.config or a.results_dir.name,"rows":rows}],
                      ["评分来源："+a.results_dir.name, "样本覆盖列为实际计分条数 / 清单条数；未核验的分数不参与排名。"])


if __name__=="__main__":
    main()
