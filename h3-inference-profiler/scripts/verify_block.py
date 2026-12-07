#!/usr/bin/env python3
"""Side-by-side check of one Block: raw probe gpu_ms vs PDF-rendered values."""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path


def flat_pdf(path: Path) -> str:
    import pymupdf
    with pymupdf.open(path) as pdf:
        return "".join(p.get_text() for p in pdf).replace("\n", " ")


def main(probe: Path, pdf: Path, fw_index: int, block_id: str) -> int:
    run = json.loads(probe.read_text(encoding="utf-8"))
    spans = run["spans"]
    children = defaultdict(list)
    for s in spans:
        children[s.get("parent")].append(s)
    forwards = sorted([s for s in spans if s["name"] == "dit_forward"], key=lambda s: s["start_ns"])
    fw = forwards[fw_index - 1]
    blocks = {str(b["attrs"].get("block_id")): b for b in children[fw["id"]] if b["name"] == "block"}
    b = blocks[block_id]
    sub = children[b["id"]]
    norms = sorted([x for x in sub if x["name"] == "norm"], key=lambda x: x["start_ns"])

    def total(name):
        vals = [x["gpu_ms"] for x in sub if x["name"] == name and x.get("gpu_ms") is not None]
        return sum(vals), len(vals)

    attn, attn_n = total("attention")
    mlp, mlp_n = total("mlp")
    adaln, adaln_n = total("adaln")
    norm_vals = [x["gpu_ms"] for x in norms if x.get("gpu_ms") is not None]
    raw = {
        "block_gpu": b.get("gpu_ms"),
        "attention": attn, "attention_n": attn_n,
        "mlp": mlp, "mlp_n": mlp_n,
        "adaln": adaln, "adaln_n": adaln_n,
        "norm1": norm_vals[0] if len(norm_vals) > 0 else None,
        "norm2": norm_vals[1] if len(norm_vals) > 1 else None,
        "norm_sum": sum(norm_vals), "norm_n": len(norm_vals),
    }

    text = flat_pdf(pdf)
    marker = f"前向 {fw_index} · GPU Event"
    idx = text.find(marker)
    if idx < 0:
        print(f"PDF 中未找到 {marker}")
        return 2
    seg = text[idx:idx + 6000]
    m = re.search(rf"(?<![\d.]){re.escape(block_id)}\s+([^\s]+)\s+([^\s]+)\s+([^\s]+)\s+([^\s]+)\s+([^\s]+)", seg)
    if not m:
        print(f"PDF 中未找到 Block {block_id} 行")
        return 2
    pdf_vals = [m.group(i) for i in range(1, 6)]

    def num(x):
        try:
            return float(x.replace(",", ""))
        except ValueError:
            return None

    print(f"request_id={run['metadata'].get('request_id')} forward={fw_index} block={block_id}")
    print(f"{'项':<14}{'原始 gpu_ms':>14}{'有效调用':>8}{'PDF':>12}{'差':>10}")
    rows = [("Attention", raw["attention"], f"{raw['attention_n']}/1", pdf_vals[1], 1),
            ("MLP 整体", raw["mlp"], f"{raw['mlp_n']}/1", pdf_vals[2], 2),
            ("AdaLN 投影", raw["adaln"], f"{raw['adaln_n']}/1", pdf_vals[3], 3),
            ("RMSNorm 合计", raw["norm_sum"], f"{raw['norm_n']}/2", pdf_vals[4], 4),
            ("Block 总计 GPU", raw["block_gpu"], "—", pdf_vals[0], 0)]
    bad = 0
    for name, rv, n, token, _ in rows:
        pv = num(token)
        if pv is None or rv is None:
            print(f"{name:<14}{(f'{rv:.3f}' if rv is not None else '缺测'):>14}{n:>8}{token:>12}  ← 缺测/无值")
            bad += 1
            continue
        diff = abs(pv - rv)
        print(f"{name:<14}{rv:>14.3f}{n:>8}{pv:>12.3f}{diff:>10.4f}")
        if diff > 0.02:
            bad += 1
    print(f"原始 Norm1={raw['norm1']}  Norm2={raw['norm2']}  合计={raw['norm_sum']:.3f}"
          f"（{raw['norm_n']}/2，{'部分覆盖' if raw['norm_n'] < 2 else '完整'}）")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]))
