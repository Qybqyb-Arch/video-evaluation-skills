"""Portable PDF report, using the current skill's leaderboard snapshot."""
import html
import json
import math
import os
import statistics
import tempfile
import subprocess
import sys
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parents[1] / "assets" / "report_benchmark.json"
if not BENCHMARK.is_file():
    BENCHMARK = Path(__file__).resolve().parent / "assets" / "report_benchmark.json"
CSS = """
* {font-family:sans-serif;color:#203448}
body {margin:0;font-size:10pt}
h1 {font-size:24pt;margin:0 0 8pt;color:#16394b}
h2 {font-size:16pt;margin:0 0 5pt;color:#16394b}
h3 {font-size:12pt;margin:6pt 0 6pt;color:#0b6a70}
p {margin:3pt 0 6pt;line-height:1.35}
small {font-size:8pt;color:#516779}
table {width:100%;border-collapse:collapse;margin:4pt 0 9pt}
th {background:#dfeef0;color:#164650;text-align:left}
td,th {padding:4pt 3pt;border-bottom:0.55pt solid #cedbdf;font-size:8.6pt}
tr.alt td {background:#f5f8fa}
"""


def esc(x):
    return html.escape(str(x))


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def table(head, rows):
    title = "".join("<th>" + esc(v) + "</th>" for v in head)
    body = []
    for i, row in enumerate(rows):
        cells = "".join("<td>" + esc(v) + "</td>" for v in row)
        body.append(f"<tr class=\"{'alt' if i % 2 else ''}\">{cells}</tr>")
    return f"<table><tr>{title}</tr>{''.join(body)}</table>"


def measure(row, spec, board):
    raw = row.get("value")
    valid = row.get("status") == "ok" and number(raw)
    current = raw * spec["factor"] if valid else None
    if not board:
        return current, None, None, None, None
    best = (min if spec["lower"] else max)(v for _, v in board)
    leader = next(n for n, v in board if v == best)
    median = statistics.median(v for n, v in board)
    rank = None
    if current is not None:
        # Ignore binary floating-point noise when comparing equal scores.
        better = sum((v < current if spec["lower"] else v > current)
                     and not math.isclose(v, current, abs_tol=1e-9, rel_tol=0) for _, v in board)
        rank = f"{better + 1}/{len(board) + 1}"
    return current, rank, leader, best, median


def render_report(path, model, scope, groups, details=()):
    """groups: configurations with rows keyed by the skill's native dimension IDs."""
    interpreter = os.environ.get("BENCH_REPORT_PYTHON")
    if interpreter and not os.environ.get("_BENCH_PDF_RENDER_CHILD"):
        data = {"path":str(Path(path).resolve()), "model":model, "scope":scope, "groups":groups, "details":details}
        env = {**os.environ, "_BENCH_PDF_RENDER_CHILD":"1"}
        subprocess.run([interpreter,str(Path(__file__).resolve())], input=json.dumps(data).encode("utf-8"),
                       check=True,env=env)
        return
    try:
        import pymupdf as pdf
    except ImportError as exc:
        raise RuntimeError("PDF reporting requires PyMuPDF >= 1.24 in the reporting interpreter") from exc
    bench = json.loads(BENCHMARK.read_bytes())
    specs = bench["metrics"]
    models = bench["models"]
    board = {k: [(m["model"], m["scores"][k]) for m in models if number(m["scores"].get(k))] for k in specs}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pdf.open()

    def block(page, coords, markup):
        left, scale = page.insert_htmlbox(pdf.Rect(*coords), markup, css=CSS, scale_low=0.65)
        if left < 0:
            raise ValueError("Report content exceeds page area. Shorten descriptive fields or split the section.")

    def page():
        p = doc.new_page(width=595, height=842)
        p.draw_line((35, 47), (560, 47), color=(.08,.43,.45), width=1.2)
        block(p, (35,21,555,45), f"<small>{esc(bench['suite'])}　/　生成模型评测报告</small>")
        block(p, (35,804,555,836), f"<small>{esc(bench['suite'])}　 ·　 {len(doc):02d}</small>")
        return p

    def textp(s):
        return "<p>" + esc(s) + "</p>"

    context_path = Path(os.environ.get("BENCH_REPORT_CONTEXT") or path.parent / "report_context.json")
    context = json.loads(context_path.read_text(encoding="utf-8-sig")) if context_path.is_file() else {}
    model = model if model and model != "unspecified" else context.get("model") or "未记录"
    fields = [("version","模型版本"),("date","评测日期"),("generation_hardware","生成设备"),
              ("scoring_hardware","评分设备"),("generation_settings","生成规格"),("scorer_version","评分工具版本")]
    metadata = [(label, context[key]) for key,label in fields if context.get(key)]
    if not groups:
        raise ValueError("Report needs at least one requested configuration")
    first = page()
    block(first,(35,70,560,790),
          f"<h1>{esc(bench['suite'])} 评测报告</h1><h2>模块 1　评测对象与评测工具、指标</h2>"
          +table(["项目","本次评测"],[("评测对象",model),("评测工具",bench["suite"]),
                                      ("样本范围",scope),("配置","、".join(g["name"] for g in groups)), *metadata])
          +textp(bench["tool"])+ "".join(textp(v) for v in details if v)
          +"<h3>评测工具与指标</h3>"+table(["指标组","评价内容"],bench["metric_groups"])+textp("、".join(s["label"] for k,s in specs.items()
                                                   if any(k in g["rows"] for g in groups)))
          +"<h3>对比数据</h3>"+textp(f"官方榜单快照：{bench['snapshot']}。随包收录 {len(models)} 条模型记录。")
          +textp(bench["source"]))
    for part in ("results","compare","radar"):
        for group in groups:
            rows = group["rows"]
            keys = [k for k in specs if k in rows]
            if not keys:
                raise ValueError("No report dimension matches this benchmark")
            if part == "radar":
                chart(page(), block, bench, board, keys, rows, group["name"])
                continue
            entries = []
            for k in keys:
                r, s = rows[k], specs[k]
                if part == "results":
                    v = f"{r['value']:.4f}" if number(r.get("value")) else "—"
                    entries.append((s["label"], v, s["unit"], r.get("coverage","未记录"), r.get("state") or
                                    ("已核验" if r.get("status") == "ok" else "未完成")))
                else:
                    cur,rank,leader,best,median = measure(r,s,board[k])
                    fmt = lambda x: "—" if x is None else f"{x:.2f}"
                    entries.append((s["label"] + (" ↓" if s["lower"] else " ↑"),fmt(cur),rank or "—",
                                    leader or "无榜单列",fmt(best),fmt(median)))
            title = "2.1　各维度结果" if part == "results" else "2.2　" + bench["heading"]
            cols = (["指标","实测原始分","单位","样本覆盖","状态"] if part == "results" else
                    ["指标","本次","参考名次","该项榜首（并列列一）","榜首分","中位数"])
            for start in range(0,len(entries),18):
                p = page()
                intro = f"<h2>模块 2　测评结果</h2><h3>{esc(title)}</h3>"+textp(group["name"]+"　·　"+str(model))
                note = ("样本覆盖按评分记录列示。缺失或未通过核验的结果保留状态。" if part == "results" else
                        "参考名次按实测值插入该维有数值的榜单条目计算，同分并列。分母含本次插入的一项。抽样或自定义结果仅作同轴参考。"
                        + (" 分数为榜单原始单位，箭头表示优劣方向。" if bench["suite"]=="AVGen-Bench" else
                           " 分数按榜单百分制展示，原始分乘以 100。"))
                block(p,(35,63,560,788),intro + textp(note) + table(cols,entries[start:start+18])
                      + (textp(group.get("summary","")) if part=="results" else ""))
    doc.set_metadata({"title":f"{model} · {bench['suite']} 评测报告","subject":scope})
    fd, temp = tempfile.mkstemp(dir=path.parent,suffix=".pdf")
    os.close(fd)
    try:
        doc.subset_fonts()
        doc.save(temp, garbage=4, deflate=True)
        doc.close()
        os.replace(temp,path)
    finally:
        Path(temp).unlink(missing_ok=True)
    print(f"PDF: {path.resolve()}")


def chart(page, block, bench, board, keys, rows, config):
    """Number the axes and place full labels below the vector chart."""
    specs = bench["metrics"]
    av = bench["suite"] == "AVGen-Bench"
    block(page,(35,62,560,164),"<h2>模块 2　测评结果</h2><h3>2.3　维度雷达图</h3>"
          +f"<p>{esc(config)}　·　越向外表示表现越好</p>")
    if len(keys) < 3:
        block(page,(35,178,560,250),"<p>本次选择少于三个指标，雷达图无法构成多边形。实测与榜单数值见 2.1 和 2.2。</p>")
        return
    top = bench["top_total_model"]
    series = [[],[],[]]
    n = len(keys)
    for key in keys:
        spec = specs[key]
        val, _, _, _, mid = measure(rows[key],spec,board[key])
        bounds = [v for _,v in board[key]]
        for target,v in zip(series,(val,mid,dict(board[key]).get(top))):
            if v is None or (av and (not bounds or max(bounds)==min(bounds))):
                target.append(None)
            else:
                x = (v-min(bounds))/(max(bounds)-min(bounds)) if av else v/100
                target.append(max(0,min(1,1-x if spec["lower"] else x)))
    def point(i, scale):
        angle = 2*math.pi*i/n - math.pi/2
        return (297+159*scale*math.cos(angle),350+159*scale*math.sin(angle))
    for ring in (.25,.5,.75,1):
        pts=[point(i,ring) for i in range(n)]
        page.draw_polyline(pts+[pts[0]],color=(.78,.83,.85),width=.6)
    for i in range(n):
        page.draw_line((297,350),point(i,1),color=(.82,.86,.88),width=.5)
        x,y=point(i,1.105)
        page.insert_text((x-5,y+3),str(i+1),fontsize=9,color=(.15,.23,.30))
    colors=[(.02,.42,.48),(.75,.38,.13),(.42,.36,.62)]
    for values,color in zip(reversed(series),reversed(colors)):
        for i,v in enumerate(values):
            if v is None:
                continue
            j=(i+1)%n
            if values[j] is not None:
                page.draw_line(point(i,v),point(j,values[j]),color=color,width=1.6)
            page.draw_circle(point(i,v),2.1,color=color,fill=color)
    for i,(c,txt) in enumerate(zip(colors,("本次实测","官方中位数","总榜首模型"))):
        x=99+i*144
        page.draw_line((x,553),(x+16,553),color=c,width=2.2)
        block(page,(x+20,544,x+118,568),f"<small>{txt}</small>")
    labels=[f"{i+1:02d}　{specs[k]['label']}" for i,k in enumerate(keys)]
    cells=[labels[i:i+3]+[""]*((-len(labels[i:i+3]))%3) for i in range(0,n,3)]
    note=("各轴按该指标榜单最小值和最大值线性归一至 0–100，同步误差反向。超出区间的点显示在边界。" if av else
          "各轴统一为 0–100 分。由内向外网格依次为 25、50、75、100。")
    block(page,(35,582,560,798),table(["轴 / 指标"]*3,cells)+f"<small>{esc(note)} 无有效分数时该序列在相应轴留空。总榜首模型：{esc(top)}。</small>")


if __name__ == "__main__":
    render_report(**json.load(sys.stdin.buffer))
