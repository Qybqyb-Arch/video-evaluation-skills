#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Report official -1 (invalid) samples in VBench-2.0 result JSONs.

The official scorer excludes video_results == -1 from the dimension mean.
This script lists how many and which samples were excluded, plus the official
invalidation rule for each dimension.
"""
import argparse, json, os, glob
from collections import Counter, defaultdict

DIMS = [
    "Human_Anatomy", "Human_Identity", "Human_Clothes", "Diversity", "Composition",
    "Dynamic_Spatial_Relationship", "Dynamic_Attribute", "Motion_Order_Understanding",
    "Human_Interaction", "Complex_Landscape", "Complex_Plot", "Camera_Motion",
    "Motion_Rationality", "Instance_Preservation", "Mechanics", "Thermotics",
    "Material", "Multi-View_Consistency",
]
RULE = {
    "Human_Identity": "frame_num < 20: retinaface must find exactly one face and the tracker must keep ≥20 valid frames.",
    "Human_Clothes": "first question 'Is there only one person in the video throughout?' answered no -> valid=False.",
    "Mechanics": "first auxiliary validity question (e.g. 'Is the background a space station?') answered no -> valid=False.",
    "Thermotics": "first auxiliary validity question (e.g. 'Initially, is the sulfuric acid liquid?') answered no -> valid=False.",
    "Multi-View_Consistency": "CoTracker orbit classifier judge=False, or RAFT dynamic score <5, or patch matching failed -> score=-1.",
    "Diversity": "no official -1 gate; official benchmark uses 20; pairwise scoring requires at least two.",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    out = {}
    for dim in DIMS:
        fs = sorted(glob.glob(os.path.join(args.results_root, dim, "*_eval_results.json")), key=lambda p: (os.stat(p).st_mtime_ns, p))
        if not fs:
            print(f"{dim}: NO_RESULT")
            continue
        raw = json.load(open(fs[-1], encoding="utf-8"))
        payload = raw.get(dim)
        items = payload[1] if isinstance(payload, list) and len(payload) >= 2 else []
        inv = []
        for x in items:
            if isinstance(x, dict) and x.get("video_results") == -1:
                inv.append(os.path.basename(x.get("video_path", "")))
        by_prompt = defaultdict(lambda: {"n": 0, "inv": 0})
        for x in items:
            name = os.path.basename(x.get("video_path", ""))
            stem = name.rsplit("-", 1)[0]
            by_prompt[stem]["n"] += 1
            if x.get("video_results") == -1:
                by_prompt[stem]["inv"] += 1
        all_invalid_prompts = [k for k, v in by_prompt.items() if v["inv"] == v["n"]]
        if dim == "Diversity":
            print(f"{dim}: prompts={len(items)} (see run plan for sample count); no -1 validity gate")
            out[dim] = {"prompts": len(items), "rule": RULE.get(dim)}
            continue
        print(f"{dim}: total={len(items)} invalid={len(inv)}")
        print(f"  rule: {RULE.get(dim, 'see official implementation')}")
        if all_invalid_prompts:
            print(f"  prompts with all videos invalid ({len(all_invalid_prompts)}):")
            for p in all_invalid_prompts[:5]:
                print(f"    - {p[:110]}")
        if inv:
            print(f"  invalid examples: {inv[:5]}")
        out[dim] = {"total": len(items), "invalid": len(inv), "invalid_examples": inv[:20],
                    "all_invalid_prompts": all_invalid_prompts, "rule": RULE.get(dim)}
    if args.json_out:
        open(args.json_out, "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=2))
        print("wrote", args.json_out)


if __name__ == "__main__":
    main()
