#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build VBench-2.0 generation tasks + filtered evaluation metadata.

Default scope: first 8 official prompts per dimension (Diversity has 10 prompts
total; use --per-dim 8 or 10).  Default samples per prompt: 20 for Diversity, 3 for all other dimensions.
Outputs, all under --out-dir:
  tasks_subset{N}.json               generation tasks for gen_worker.py
  VBench2_subset{N}_full_info.json   filtered official metadata for evaluate.py
  scope.json                         scope + paths, consumed by auto_eval.py
"""
from __future__ import annotations
import argparse, json, os
from pathlib import PureWindowsPath
from collections import OrderedDict, Counter
from pathlib import Path

DIM_ORDER = [
    "Human_Anatomy", "Human_Identity", "Human_Clothes", "Diversity",
    "Composition", "Dynamic_Spatial_Relationship", "Dynamic_Attribute",
    "Motion_Order_Understanding", "Human_Interaction", "Complex_Landscape",
    "Complex_Plot", "Camera_Motion", "Motion_Rationality",
    "Instance_Preservation", "Mechanics", "Thermotics", "Material",
    "Multi-View_Consistency",
]


def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def atomic_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.write("\n")
    os.replace(tmp, p)


def _auto_root():
    env = os.environ.get("VBENCH2_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path.cwd().resolve()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(_auto_root()), help="工作区根；默认 VBENCH2_ROOT / 自动发现")
    ap.add_argument("--meta", default=None, help="official VBench2_full_info.json；默认 <root>/assets/...")
    ap.add_argument("--template", default=None, help="H3 tasks_template.json；默认 <root>/assets/...")
    ap.add_argument("--out-dir", default=None, help="output work dir；默认 <root>/vbench2_eval")
    ap.add_argument("--per-dim", type=int, default=None, help="prompts per dimension (Diversity capped at 10)")
    ap.add_argument("--config", default="model-default", help="task config name; gen_worker writes to videos_<config>/")
    ap.add_argument("--steps", type=int, help="optional generator step override")
    counts = ap.add_mutually_exclusive_group()
    counts.add_argument("--videos-per-prompt", type=int, help="explicit custom sample count for all selected dimensions")
    counts.add_argument("--official-counts", action="store_true", help="explicitly reproduce upstream 3/20 allocation")
    ap.add_argument("--base-seed", type=int, default=1101)
    ap.add_argument("--full", action="store_true", help="use all prompts in each selected dimension")
    ap.add_argument("--dimensions", nargs="+", choices=DIM_ORDER, help="default: all 18")
    args = ap.parse_args()
    if args.per_dim is not None and (args.full or args.per_dim < 1):
        ap.error("choose --full or a positive --per-dim")
    if args.videos_per_prompt is not None and args.videos_per_prompt < 1:
        ap.error("--videos-per-prompt must be positive")
    if args.steps is not None and args.steps < 1:
        ap.error("--steps must be positive")
    if not args.config or not all(c.isalnum() or c in "_-" for c in args.config):
        ap.error("--config must be a single name using letters, digits, hyphens or underscores")
    if not args.full and args.per_dim is None:
        args.per_dim = 8
    label = "full" if args.full else f"subset{args.per_dim}"
    dims = list(dict.fromkeys(args.dimensions or DIM_ORDER))

    root = Path(args.root).expanduser().resolve()
    assets = root / "assets"
    if not (assets / "VBench2_full_info.json").is_file():
        assets = Path(__file__).resolve().parent.parent / "assets"
    if args.meta is None:
        args.meta = str(assets / "VBench2_full_info.json")
    if args.template is None:
        args.template = str(assets / "tasks_template.json")
    if args.out_dir is None:
        args.out_dir = str(root / "vbench2_eval")
    out = Path(args.out_dir)
    meta = load_json(args.meta)
    template = load_json(args.template)
    by_dim = OrderedDict()
    for it in meta:
        dim, = it["dimension"]
        by_dim.setdefault(dim, []).append(it)
    missing = [d for d in dims if d not in by_dim]
    if missing:
        raise SystemExit(f"missing dimensions in meta: {missing}")

    payload_template = dict(template["payload_template"])
    endpoint = template.get("endpoint")
    endpoints = template.get("endpoints")
    tasks, subset_meta = [], []
    pid = 0
    regular_count = 3 if args.videos_per_prompt is None else args.videos_per_prompt
    diversity_count = 20 if args.videos_per_prompt is None else args.videos_per_prompt
    for dim in dims:
        items = by_dim[dim][: args.per_dim]
        per_prompt = diversity_count if dim == "Diversity" else regular_count
        if args.per_dim and len(items) < args.per_dim:
            print(f"{dim}: requested {args.per_dim} prompts, available {len(items)}")
        for pi, it in enumerate(items):
            subset_meta.append({**it, "samples_per_prompt": per_prompt})
            for k in range(per_prompt):
                name = f"{it['prompt_en'][:180]}-{k}.mp4"
                if PureWindowsPath(name).name != name or "/" in name or any(c in name for c in '<>:"|?*'):
                    raise SystemExit(f"Unusable official file name on the target: {name!r}. Check metadata.")
                tasks.append({
                    "config": args.config,
                    "num_inference_steps": args.steps,
                    "video_name": f"{dim}/{name}",
                    "prompt": it["prompt_en"],
                    "dimensions": [dim],
                    "dimension": dim,
                    "aux_info": it.get("auxiliary_info", {}),
                    "seed": args.base_seed + pid * 1009 + k,
                    "prompt_index": pi,
                    "video_index": k,
                })
                pid += 1

    doc = {
        "name": f"vbench2-{label}",
        "arm": "vbench2",
        "seed": args.base_seed,
        "payload_template": payload_template,
        "note": (f"VBench-2.0 {label}; "
                 f"See samples_per_prompt in the selected metadata. "
                 "endpoint/endpoints are optional overrides; use the selected generation service."),
        "tasks": tasks,
    }
    if endpoint:
        doc["endpoint"] = endpoint          # optional override/hint
    if endpoints:
        doc["endpoints"] = endpoints        # optional override/hint
    scope = {
        "per_dim": args.per_dim,
        "config": args.config,
        "mode": label,
        "steps": args.steps,
        "dimensions": dims,
        "diversity_videos_per_prompt": diversity_count,
        "videos_per_prompt": regular_count,
        "task_file": f"tasks_{label}.json",
        "meta_file": f"VBench2_{label}_full_info.json",
        "videos_dir": f"videos_{args.config}",
        "out_subdir": f"official_vbench2_{label}",
        "total_videos": len(tasks),
    }
    if len({task["video_name"] for task in tasks}) != len(tasks):
        raise SystemExit("Duplicate official video names; check the selected metadata.")
    for filename, value in ((scope["task_file"], doc), (scope["meta_file"], subset_meta), ("scope.json", scope)):
        target = out / filename
        if target.exists() and load_json(target) != value:
            ap.error(f"Existing plan differs at {target}. Choose a separate work directory.")
    atomic_json(out / f"tasks_{label}.json", doc)
    atomic_json(out / f"VBench2_{label}_full_info.json", subset_meta)
    atomic_json(out / "scope.json", scope)
    print(f"out-dir={out}")
    print(f"per_dim={args.per_dim} total_videos={len(tasks)}")
    print(f"per-dim videos={dict(Counter(t['dimension'] for t in tasks))}")
    print(f"wrote: {out}/tasks_{label}.json")
    print(f"wrote: {out}/VBench2_{label}_full_info.json")
    print(f"wrote: {out}/scope.json")


if __name__ == "__main__":
    main()
