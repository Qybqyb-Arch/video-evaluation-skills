"""Render a self-contained HTML report from one Recorder JSON file."""

import argparse
from collections import defaultdict
from html import escape
import json
from pathlib import Path
from evidence import resolve
from pdf_report import STYLE, document, forward_document, write_pdf


def cell(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.3f}"
    return escape(str(value))


def table(headers, rows):
    head = "".join(f"<th>{cell(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in row) + "</tr>"
                   for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def trend(rows):
    """One line per pass; break the line at missing step indices."""
    samples = sorted((r["attrs"]["step_index"], r["wall_ms"]) for r in rows
                     if r["status"] == "measured" and isinstance(r["attrs"].get("step_index"), int))
    if not samples:
        return "<p>本次没有可绘制的逐步耗时。</p>"
    first, last = samples[0][0], samples[-1][0]
    peak = max(v for _, v in samples)
    marks = []
    previous = None
    for i, value in samples:
        x = 10 + 580 * (i - first) / max(1, last - first)
        y = 90 - 80 * value / max(peak, 0.000001)
        if previous and i == previous[0] + 1:
            marks.append(f'<line x1="{previous[1]}" y1="{previous[2]}" x2="{x}" y2="{y}" stroke="#16786a"/>')
        marks.append(f'<circle cx="{x}" cy="{y}" r="3" fill="#16786a"><title>Step {i}: {value:.3f} ms</title></circle>')
        previous = (i, x, y)
    return (f"<p>Step {first}–{last} · 纵轴 0–{peak:.3f} ms</p>"
            + '<svg viewBox="0 0 600 100" width="600" role="img" aria-label="逐步去噪耗时">'
            + "".join(marks) + "</svg>")


def render(data):
    plan, regen, spans = data["plan"], data["regeneration"], data["spans"]
    children = defaultdict(list)
    for span in spans:
        children[span["parent"]].append(span)

    def exclusive(row):
        start, end = row["start_ns"], row["end_ns"]
        intervals = sorted((max(start, r["start_ns"]), min(end, r["end_ns"]))
                           for r in children[row["id"]])
        covered, right = 0, start
        for left, stop in intervals:
            covered += max(0, stop - max(left, right))
            right = max(right, stop)
        return (end - start - covered) / 1e6

    html = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>H3 性能报告</title>',
            '<style>body{font:15px system-ui;margin:3vw;color:#173537}table{border-collapse:collapse}'
            'td,th{padding:.4em .7em;border-bottom:1px solid #ccc;text-align:left}pre{white-space:pre-wrap}'
            'svg{max-width:100%}</style><h1>MiniMax H3 推理性能报告</h1>',
            table(["任务", "判定依据", "粒度", "再生成计时策略", "分支执行", "计时结果"],
                  [[plan["task"], plan["evidence"], plan["detail"], plan["regen_policy"],
                    regen["execution"], regen["timing"]]]),
            "<p>" + cell(" ".join(plan["warnings"])) + "</p>"]
    def details(rows):
        return table(["Pass", "节点", "状态", "Wall ms", "扣除已测子区间 ms", "GPU ms", "属性"],
                     ([r["phase"], r["name"], r["status"], r.get("wall_ms"), exclusive(r), r.get("gpu_ms"),
                       json.dumps(r["attrs"], ensure_ascii=False) + (" · " + r["gpu_error"] if r.get("gpu_error") else "")] for r in rows))
    fine = {"denoise_step", "transformer_forward", "block", "attention", "mlp", "norm"}
    gpu_count = sum(r.get("gpu_ms") is not None for r in spans)
    if not gpu_count:
        html.append("<p><strong>GPU 区间计时缺测。</strong> 当前 Wall 列仅表示主机侧经过时间，含等待和 CPU 派发。</p>")
    elif gpu_count < len(spans):
        html.append(f"<p>GPU 区间计时仅覆盖 {gpu_count}/{len(spans)} 个记录节点；其余 GPU 值留空。</p>")
    metadata = data["metadata"]
    if metadata.get("unavailable"):
        html.append("<h2>缺测说明</h2><pre>" +
                    cell(json.dumps(metadata["unavailable"], ensure_ascii=False, indent=2)) + "</pre>")
    counts = [plan.get("sampling_steps") or metadata.get("sampling_steps"), plan.get("expected_forwards"),
              metadata.get("dit_forwards"), metadata.get("profiled_forwards")]
    if any(v is not None for v in counts):
        html.append("<h2>Base 采样与覆盖</h2>" + table(
            ["配置采样步数", "按调度规则预计 forward", "实际执行 forward", "trace 捕获的完整 forward"], [counts]))
    html.append("<h2>阶段明细</h2><p>Wall 为主机经过时间，GPU 为指定流的事件区间。父行含子行。</p>")
    html.append(details(r for r in spans if r["name"] not in fine))
    html.append("<h2>逐步去噪</h2>")
    for phase in ("base", "regen"):
        rows = [r for r in spans if r["name"] == "denoise_step" and r["phase"] == phase]
        if rows:
            html.extend([f"<h3>{phase}</h3>", trend(rows)])
    if not any(r["name"] == "denoise_step" for r in spans):
        html.append("<p>逐步去噪耗时缺测。需要带步骤身份的区间；阶段总耗时无法还原逐步耗时。</p>")
    steps = [r for r in spans if r["name"] in {"denoise_step", "transformer_forward"}]
    if steps:
        html.append(details(steps))
    blocks = [r for r in spans if r["name"] in {"block", "attention", "mlp", "norm"}]
    html.extend(["<h2>Transformer Block 明细</h2>",
                 details(blocks) if blocks else "<p>Block 与内部算子耗时缺测。需要模块埋点或可归属的 trace 区间。</p>",
                 "<h2>测量条件与补充指标</h2><pre>",
                 cell(json.dumps(data["metadata"], ensure_ascii=False, indent=2)), "</pre></html>"])
    return "".join(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--media-root", type=Path, help="原始输出视频所在目录，默认与输入 JSON 同目录")
    parser.add_argument("--stage-run", type=Path, help="深度报告第一节七项指标所属请求的 run.json")
    parser.add_argument("--peak-memory-unit", choices=("MB", "MiB"), help="部署源码确认的 peak_memory_mb 单位")
    parser.add_argument("--mode", choices=("simple", "full"), help="报告形式；默认沿用采集计划")
    args = parser.parse_args()
    if args.output.suffix.lower() not in {".html", ".pdf"}:
        parser.error("指定 .html 或 .pdf 输出路径")
    html_path, pdf_path = (args.output.with_suffix(s) for s in (".html", ".pdf"))
    if args.input.resolve() in (html_path.resolve(), pdf_path.resolve()):
        parser.error("输出不能覆盖输入文件")
    data = json.loads(args.input.read_text(encoding="utf-8-sig"))
    runs = data if isinstance(data, list) else [data]
    if not runs:
        parser.error("没有请求记录")
    forward_input = isinstance(data, dict) and "forwards" in data and "spans" not in data
    mode = args.mode or ("full" if forward_input else runs[0]["plan"].get("report_mode", "full"))
    if mode not in {"simple", "full"}:
        parser.error("未知的报告形式")
    if forward_input:
        if mode != "full":
            parser.error("独立的 forward 采样文件仅支持详细版；简版需提供请求记录")
        stage_run = None
        if args.stage_run is not None:
            stage_data = json.loads(args.stage_run.read_text(encoding="utf-8-sig"))
            if not isinstance(stage_data, dict) or not {"metadata", "plan", "regeneration", "spans"} <= stage_data.keys():
                parser.error("--stage-run 需要一条完整的请求记录")
            if not stage_data["metadata"].get("request_id"):
                parser.error("--stage-run 需要 metadata.request_id 以标明七项指标的归属")
            stage_run, = resolve([stage_data], args.media_root or args.stage_run.resolve().parent,
                                 args.peak_memory_unit)
        compact = forward_document(data, stage_run)
    else:
        if args.stage_run:
            parser.error("--stage-run 仅用于 forward 深度采样文件")
        runs = resolve(runs, args.media_root or args.input.resolve().parent, args.peak_memory_unit)
        compact = document(runs, mode)
    try:
        write_pdf(compact, pdf_path)
    except ModuleNotFoundError as exc:
        if exc.name != "pymupdf":
            raise
        parser.exit(2, "PDF 导出需要 PyMuPDF，请在报告环境安装 python -m pip install pymupdf 后使用同一份 JSON 重试。\n")
    if mode == "simple" or forward_input:
        html = compact.replace("<h1>", f"<style>{STYLE}</style><h1>", 1)
    else:
        html = render(runs[0])
    html_path.write_text(html, encoding="utf-8")
