#!/usr/bin/env python3
"""Convert a raw h3 probe run JSON into the forward-data schema the skill renders.

Raw spans: dit_forward / probe_noop / block / attention / mlp / adaln / norm
(with gpu_ms and parent ids).  Output: {"forwards": [...]} with per-block GPU
fields, FinalLayer separated, and unattributed spans recorded in metadata.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def convert(run: dict) -> dict:
    spans = run.get("spans", [])
    by_id = {s["id"]: s for s in spans}
    children = defaultdict(list)
    for s in spans:
        children[s.get("parent")].append(s)

    forwards = sorted([s for s in spans if s["name"] == "dit_forward"],
                      key=lambda s: s.get("start_ns", 0))
    out_forwards = []
    unattributed = []
    for fw in forwards:
        kids = children[fw["id"]]
        noop = [s for s in kids if s["name"] == "probe_noop"]
        blocks = sorted([s for s in kids if s["name"] == "block"],
                        key=lambda s: s["attrs"].get("block_id", 0))
        rows = []
        for b in blocks:
            sub = children[b["id"]]
            def total(name):
                vals = [x["gpu_ms"] for x in sub if x["name"] == name and x.get("gpu_ms") is not None]
                return round(sum(vals), 6) if vals else None
            norms = [x["gpu_ms"] for x in sub if x["name"] == "norm" and x.get("gpu_ms") is not None]
            rows.append({
                "block": str(b["attrs"].get("block_id")),
                "gpu_ms": b.get("gpu_ms"),
                "attention_gpu_ms": total("attention"),
                "mlp_gpu_ms": total("mlp"),
                "adaln_gpu_ms": total("adaln"),
                "norm_gpu_ms": round(sum(norms), 6) if norms else None,
                "norm_calls": len(norms),
                "attention_calls": sum(1 for x in sub if x["name"] == "attention"),
            })
        # FinalLayer: adaln/norm spans parented by dit_forward, not inside a block
        finals = [s for s in kids if s["name"] in ("adaln", "norm")]
        final_row = None
        if finals:
            def ftotal(name):
                vals = [x["gpu_ms"] for x in finals if x["name"] == name and x.get("gpu_ms") is not None]
                return round(sum(vals), 6) if vals else None
            final_row = {"block": "FinalLayer", "is_final": True,
                         "gpu_ms": round(sum(v["gpu_ms"] for v in finals if v.get("gpu_ms") is not None), 6) or None,
                         "attention_gpu_ms": None, "mlp_gpu_ms": None,
                         "adaln_gpu_ms": ftotal("adaln"), "norm_gpu_ms": ftotal("norm"),
                         "norm_calls": sum(1 for x in finals if x["name"] == "norm")}
        for s in kids:
            if s["name"] == "attention" and s["parent"] != fw["id"] and s["parent"] not in {b["id"] for b in blocks}:
                unattributed.append({"name": s["name"], "gpu_ms": s.get("gpu_ms")})
        out_forwards.append({
            "start_ts": fw.get("start_ns", 0),
            "gpu_ms": fw.get("gpu_ms"),
            "cpu_ms": fw.get("wall_ms"),
            "step_index": "未记录",
            "blocks": rows + ([final_row] if final_row else []),
            "noop_gpu_ms": round(noop[0]["gpu_ms"], 6) if noop and noop[0].get("gpu_ms") is not None else None,
        })

    block_ids = {b["id"] for f in forwards for b in children[f["id"]] if b["name"] == "block"}
    for s in spans:
        if s["name"] == "attention" and s.get("parent") not in block_ids:
            unattributed.append({"name": s["name"], "gpu_ms": s.get("gpu_ms")})
    meta = run.get("metadata", {})
    return {
        "source": f"probe {meta.get('request_id', 'unknown')}",
        "request_id": meta.get("request_id"),
        "forwards": out_forwards,
        "metadata": {"request_id": meta.get("request_id"),
                     "call_counts": meta.get("call_counts"),
                     "batch_size": meta.get("batch_size"),
                     "probe_events": meta.get("probe_events"),
                     "labels": meta.get("labels")},
        "unattributed": unattributed,
    }


if __name__ == "__main__":
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    data = convert(json.loads(src.read_text(encoding="utf-8")))
    dst.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"forwards": len(data["forwards"]),
                      "blocks": [len(f["blocks"]) for f in data["forwards"]],
                      "request_id": data["request_id"],
                      "unattributed": len(data["unattributed"])}, ensure_ascii=False))
