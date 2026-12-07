"""Build the three-section delivery report. PyMuPDF is needed only for export."""

from collections import defaultdict
from html import escape
from io import BytesIO
from math import isfinite
from statistics import mean
from tempfile import TemporaryDirectory
from pathlib import Path
import re


METRICS = (
    ("端到端推理时延", "s", "请求开始至输出可用"),
    ("视频生成速度", "frames/s", "实际输出帧数 ÷ 端到端秒数"),
    ("峰值 GPU 显存", "GB", "API 单请求峰值，十进制 GB"),
    ("观测并发", "请求数", "观测窗口内同时在途请求峰值"),
    ("首帧生成时延", "s", "请求开始至首帧实际可用"),
    ("去噪计算时延", "s", "去噪阶段经过时间"),
    ("VAE 解码时延", "s", "音视频 VAE 解码区间并集"),
)

DIT_MODULES = (("attention_ms", "注意力"), ("mlp_ms", "MLP"),
               ("adaln_ms", "AdaLN"), ("norm_ms", "Norm"))
GPU_MODULES = (("attention_gpu_ms", "Attention GPU"),
               ("mlp_gpu_ms", "MLP 整体 GPU"),
               ("adaln_gpu_ms", "AdaLN 投影 GPU"),
               ("norm_gpu_ms", "RMSNorm（仅归一化）GPU"))


def module_total(blocks, field):
    values = [b[field] for b in blocks if valid(b.get(field))]
    if not values:
        return "缺测"
    result = format_value(sum(values))
    if len(values) < len(blocks):
        result += f"（{len(values)}/{len(blocks)}）"
    return result


def valid(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def stage_seconds(run, names):
    rows = [r for r in run["spans"] if r["name"] in names]
    if not rows or any(r["status"] != "measured" for r in rows):
        return None
    # A request-wide value needs evidence of all executed passes.
    execution = run["regeneration"]["execution"]
    phases = {r["phase"] for r in rows}
    if "request" not in phases and (execution not in {"executed", "skipped"} or
                                    "base" not in phases or (execution == "executed" and "regen" not in phases)):
        return None
    stop = total = 0
    for start, end in sorted((r["start_ns"], r["end_ns"]) for r in rows):
        total += max(0, end - max(start, stop))
        stop = max(stop, end)
    return total / 1e9


def request_metrics(run):
    m = run["metadata"]
    roots = [r for r in run["spans"] if r["name"] == "end_to_end"]
    if len(roots) != 1 or roots[0]["status"] != "measured":
        return [None] * len(METRICS)
    elapsed = roots[0]["wall_ms"] / 1000
    frames = m.get("output_frames")
    fps = frames / elapsed if valid(frames) and elapsed > 0 else None
    decoding_names = {"vae_decode", "decoding", "video_vae_decode", "audio_vae_decode"}
    decoding = stage_seconds(run, decoding_names)
    for phase in {r["phase"] for r in run["spans"] if r["name"] in decoding_names}:
        names = {r["name"] for r in run["spans"] if r["phase"] == phase}
        if not names & {"vae_decode", "decoding"} and not {"video_vae_decode", "audio_vae_decode"} <= names:
            decoding = None
    return [elapsed, fps, m.get("api_peak_gpu_gb"), m.get("observed_concurrency"),
            m.get("first_frame_latency_s"), stage_seconds(run, {"denoising"}), decoding]


def format_value(value):
    return f"{value:,.3f}".rstrip("0").rstrip(".") if valid(value) else "缺测"


def grid(headers, rows):
    head = "".join(f"<th>{escape(str(h))}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def request_context(run):
    m = run["metadata"]
    context = [m.get("request_id"), m.get("deployment", {}).get("parallelism")]
    controls = m.get("controls", {})
    context.extend([controls.get("backend"), controls.get("measurement_boundary")])
    if m.get("controls", {}).get("steps") is not None:
        context.append(f'配置 {m["controls"]["steps"]} 步')
    if run["regeneration"]["execution"] == "skipped":
        context.append("本次跳过高清再生成")
    return " · ".join(escape(str(v)) for v in context if v)


def metric_summary(runs):
    vectors = [request_metrics(r) for r in runs]
    rows = []
    for i, (name, unit, definition) in enumerate(METRICS):
        samples = [v[i] for v in vectors if valid(v[i])]
        reducer = max if name == "观测并发" else mean
        value = format_value(reducer(samples)) if samples else "缺测"
        notes = dict.fromkeys(r["metadata"].get("report_notes", {}).get(name) for r in runs)
        definition = "。".join([definition, *(n for n in notes if n)])
        rows.append([name, value, unit, f"{len(samples)}/{len(runs)}", definition])
    return (grid(["指标", "结果", "单位", "有效样本", "口径"], rows)
            + "<p>并发取观测峰值，其余指标取有效请求的算术均值。</p>")


def module_total_gpu(blocks, field):
    values = [b[field] for b in blocks if valid(b.get(field))]
    if not values:
        return "缺测"
    result = format_value(sum(values))
    if len(values) < len(blocks):
        result += f"（{len(values)}/{len(blocks)}）"
    return result


def forward_document(data, stage_run=None):
    """Render a forward sampling file as its own request-scoped report."""
    forwards = sorted(data["forwards"], key=lambda f: f["start_ts"])
    if not forwards:
        raise ValueError("深度记录中没有 forward")
    markers = data.get("markers", [])
    source = escape(str(data.get("source") or "来源未记录"))
    offline = data.get("verification") == "offline"
    html = ['<html lang="zh-CN"><meta charset="utf-8"><h1>MiniMax H3 深度性能报告</h1>']
    if offline:
        html.append("<p><b>离线验证</b>：以下深度数据为样例，非真实请求；第一节指标来自关联的请求记录。</p>")
    html.append("<h2>1. 阶段明细</h2>")
    if stage_run is None:
        html.append("<p>未关联请求级测量记录，七项指标暂无有效样本。</p>")
    else:
        html.append(f"<p><b>阶段指标所属请求</b> · {request_context(stage_run)}</p>")
    html.append(metric_summary([stage_run] if stage_run is not None else []))
    trace_id = re.search(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", Path(source).name, re.I)
    if trace_id and stage_run and trace_id.group().lower() != str(stage_run["metadata"].get("request_id", "")).lower():
        html.append("<p>上表为基准请求的测量结果。以下深度采样来自另一次请求。</p>")
    html.append(f"<p><b>深度采样来源</b> · {source}</p>")
    html.append("<p>以下窗口、逐步去噪和 Block 均取自上述深度采样。窗口时长包含窗口内全部工作。</p>")

    def phase(marker):
        return "、".join(name for key, name in (("has_dit", "DiT"), ("has_vae", "VAE"))
                        if marker.get(key)) or "未归属"

    if markers:
        html.append(grid(["采样窗口", "所含模块", "窗口时长 (ms)"],
                         [(m["name"], phase(m), format_value(m.get("dur_ms"))) for m in markers]))
    else:
        html.append("<p>源文件未提供采样窗口。</p>")

    html.extend(["<h2>2. 逐步去噪</h2>",
                 "<p>按捕获顺序列出完整 forward。采样步编号仅采用源记录中的 step_index。</p>"])
    overview, blocks = [], {}
    has_gpu = any(valid(b.get(field)) for f in forwards for b in f["blocks"] for field, _ in GPU_MODULES)
    has_modules = any(valid(b.get(field)) for f in forwards for b in f["blocks"] for field, _ in DIT_MODULES)
    if has_gpu:
        columns = ["捕获序号", "采样步编号", "DiT GPU (ms)", "Block 条数",
                   *(label for _, label in GPU_MODULES)]
        html.append("<p>每行对应一次前向计算。GPU 列为对应请求的 CUDA Event 读数之和，缺测不补位；"
                    "括号表示有效读数 / Block 数。</p>")
    else:
        columns = ["捕获序号", "采样步编号", "DiT CPU (ms)", "Block 条数"]
        if has_modules:
            columns.extend(label for _, label in DIT_MODULES)
            html.append("<p>每行对应一次前向计算。四个子模块列为各 Block 已归属的 CPU 时间之和（ms）。"
                        "AdaLN 为自适应归一化，Norm 为单列的归一化事件。区间可能嵌套，"
                        "各列不能相加还原 DiT 总耗时。括号表示有读数的 Block 数 / 捕获数。</p>")
    def is_final(b):
        return bool(b.get("is_final")) or str(b.get("block", "")).lower() in {"finallayer", "final_layer"}

    for i, f in enumerate(forwards, 1):
        observed = f["blocks"]
        if has_gpu:
            regular = [b for b in observed if not is_final(b)]
            overview.append([i, f.get("step_index", "未记录"),
                             format_value(f.get("gpu_ms")),
                             len(regular),
                             *(module_total_gpu(regular, field) for field, _ in GPU_MODULES)])
        else:
            overview.append([i, f.get("step_index", "未记录"), format_value(f.get("cpu_ms")),
                             len(observed)])
            if has_modules:
                overview[-1].extend(module_total(observed, field) for field, _ in DIT_MODULES)
        for b in observed:
            key = str(b["block"])
            measurements = blocks.setdefault(key, {})
            if i in measurements:
                raise ValueError(f"forward {i} 的 Block {key} 有多个记录，需先区分调用")
            measurements[i] = b.get("cpu_ms")
    html.append(grid(columns, overview))
    if has_gpu:
        html.append("<p>此处只覆盖捕获到的 DiT 前向。采样器更新、引导合并与 GPU kernel 耗时需要各自的计时事件。</p>")
    elif has_modules:
        html.append("<p>此处只覆盖捕获到的 DiT 前向。采样器更新、引导合并与 GPU kernel 耗时需要各自的计时事件。</p>")

    if len(blocks) >= 32:
        html.append('<div style="page-break-before:always"></div>')
    html.append("<h2>3. Transformer Block 明细</h2>")

    if has_gpu:
        for i, f in enumerate(forwards, 1):
            if i > 1:
                html.append('<div style="page-break-before:always"></div>')
            rows, finals = [], []
            for b in f["blocks"]:
                if is_final(b):
                    finals.append(b)
                    continue
                rows.append([b["block"], format_value(b.get("gpu_ms")),
                             *(format_value(b.get(key)) for key, _ in GPU_MODULES)])
            html.append(f"<p><b>前向 {i}</b> · GPU Event 实测（ms），缺测项不补位。</p>")
            html.append(grid(["Block", "Block 总计 GPU", *(label for _, label in GPU_MODULES)], rows))
            if finals:
                html.append(f"<p><b>前向 {i} · FinalLayer（单列）</b></p>")
                html.append(grid(["Block", "Block 总计 GPU", *(label for _, label in GPU_MODULES)],
                                 [[b["block"], format_value(b.get("gpu_ms")),
                                   *(format_value(b.get(key)) for key, _ in GPU_MODULES)]
                                  for b in finals]))
        return "".join(html) + "</html>"

    if has_modules:
        for i, f in enumerate(forwards, 1):
            if i > 1:
                html.append('<div style="page-break-before:always"></div>')
            html.append(f"<p><b>前向 {i}</b> · CPU 包含时间（ms）。各行按 Block 标识列出。</p>")
            rows = [[b["block"], format_value(b.get("cpu_ms")),
                     *(format_value(b.get(key)) for key, _ in DIT_MODULES)] for b in f["blocks"]]
            table = grid(["Block", "Block 总计", *(name for _, name in DIT_MODULES)], rows)
            html.append('<div class="block-detail">' + table + '</div>')
        return "".join(html) + "</html>"

    html.append("<p>每格是对应 forward 中该 Block 的 CPU 包含时间，单位为 ms。</p>")
    ids = sorted(blocks, key=lambda k: (not k.isdecimal(), int(k) if k.isdecimal() else k))
    for start in range(1, len(forwards) + 1, 2):
        indices = range(start, min(start + 2, len(forwards) + 1))
        header = ["Block", *(f"Forward {i}" for i in indices)]

        def block_row(k):
            return [k, *(format_value(blocks[k].get(i)) for i in indices)]

        half = (len(ids) + 1) // 2
        rows = []
        for j in range(half):
            right = block_row(ids[j + half]) if j + half < len(ids) else [""] * len(header)
            rows.append(block_row(ids[j]) + right)
        html.append(grid(header * 2, rows) if rows else "<p>源记录没有 Block 区间。</p>")
    return "".join(html) + "</html>"


def compact_spans(rows, attr):
    groups = defaultdict(list)
    fields = ["wall_ms"]
    headers = ["阶段", "编号", "节点", "状态", "次数", "Wall ms"]
    if any(valid(r.get("gpu_ms")) for r in rows):
        fields.append("gpu_ms")
        headers.append("GPU ms")
    for r in rows:
        groups[(r["phase"], r["attrs"].get(attr, "—"), r["name"], r["status"])].append(r)
    result = []
    for (phase, index, name, status), items in groups.items():
        values = []
        for field in fields:
            samples = [r[field] for r in items if valid(r.get(field))]
            values.append(format_value(mean(samples)) if samples else "缺测")
        result.append([phase, index, name, status, len(items), *values])
    return grid(headers, result)


def document(runs, mode):
    simple = mode == "simple"
    if not runs or (not simple and len(runs) != 1):
        raise ValueError("详细报告每份对应一条请求；简版支持一个或多个同条件请求。")
    title = "MiniMax H3 性能报告"
    run = runs[0]
    label = "简版" if simple else "详细版"
    tasks = " / ".join(sorted({r["plan"]["task"] for r in runs}))
    html = [f'<html lang="zh-CN"><meta charset="utf-8"><h1>{title}</h1>',
            f"<p>{label} · {escape(tasks)} · {len(runs)} 条请求</p><h2>1. 阶段明细</h2>"]
    if len(runs) == 1:
        html.append(f"<p>{request_context(run)}</p>")
    if simple or run["plan"].get("detail") == "deep":
        html.append(metric_summary(runs))
    step_names = {"denoise_step", "transformer_forward"}
    block_names = {"block", "attention", "mlp", "norm"}
    def section(rows, attr, missing):
        return compact_spans(rows, attr) if rows else f"<p>{missing}</p>"
    spans = run["spans"]
    block_rows = [r for r in spans if r["name"] in block_names or "block_id" in r["attrs"]]
    if not simple:
        block_ids = {r["id"] for r in block_rows}
        html.append("<p>同组多次调用取均值。Wall 为经过时间，父项包含子项。</p>")
        if not any(valid(r.get("gpu_ms")) for r in spans):
            html.append("<p>本请求没有 GPU 区间计时，表中仅展示 Wall。</p>")
        html.append(section([r for r in spans if r["name"] not in step_names and r["id"] not in block_ids],
                            "stage_index", "阶段区间缺测。"))
        html.append(f'<p>高清再生成 · {escape(run["regeneration"]["execution"])} / {escape(run["regeneration"]["timing"])}</p>')
    html.append("<h2>2. 逐步去噪</h2>")
    html.append("<p>简版不展开逐步明细。</p>" if simple else
                section([r for r in spans if r["name"] in step_names], "step_index", "本次仅有阶段级记录。下次在采样循环记录每步起止与 step_index，单独标记 forward。"))
    html.append("<h2>3. Transformer Block 明细</h2>")
    html.append("<p>简版不展开 Block 明细。</p>" if simple else
                section(block_rows, "block_id", "本次没有可归属的 Block 区间。下次在同一请求采集带 pass、forward 与 block_id 的模块区间。"))
    return "".join(html) + "</html>"


STYLE = """body{font-family:sans-serif;font-size:10pt;color:#183039}
 h1{font-size:22pt;color:#17343b}h2{font-size:14pt;color:#145d60;margin-top:18pt}
 p{margin:7pt 0;color:#465b60} table{width:100%;border-collapse:collapse}
 th,td{text-align:left;padding:4pt;border-bottom:0.5pt solid #d2dcde}
 th{background:#e5efee;color:#17494b}
 .block-detail table{font-size:8.6pt}.block-detail td,.block-detail th{padding:1.1pt 3pt}"""


def write_pdf(html, path):
    import pymupdf
    page = pymupdf.paper_rect("a4")
    content = pymupdf.Rect(38, 36, page.width - 38, page.height - 38)
    with TemporaryDirectory(dir=path.parent) as tmp:
        out = Path(tmp) / "report.pdf"
        buffer = BytesIO()
        writer = pymupdf.DocumentWriter(buffer)
        try:
            pymupdf.Story(html=html, user_css=STYLE).write(writer, lambda *_: (page, content, None))
        finally:
            writer.close()
        out.write_bytes(buffer.getvalue())
        out.replace(path)
