#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建按提示词取样、再按独立种子展开的生成任务文件。

输入
----
- meta:     <root>/subset_${N}perdim/full_meta_${N}.json
            结构为 {"items": [...]}（也兼容裸 list）；每维恰好 N 条。
- template: <root>/subset_${N}perdim/tasks_template.json
            提供 name / arm / seed / payload_template / note；endpoint/endpoints 可选。

输出
----
- <root>/subset_${N}perdim/tasks.json，结构：
  每条生成任务记录配置、源提示词、样本编号、seed、文件名和维度。
  默认单配置、每个 prompt 五次；--videos-per-prompt K 可覆盖，--all-configs 开启三配置对比。
  samples_meta.json 用于逐条评分。`--full` 使用全部官方提示词。

用法
----
  python3 make_tasks_20perdim.py                 # 默认 N=20
  python3 make_tasks_20perdim.py --per-dim 12
  python3 make_tasks_20perdim.py --out /tmp/tasks.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import Counter, OrderedDict
from pathlib import Path

def _default_root():
    """推断工作区根——**全项目统一这一种约定**。

    规则：从脚本目录开始，向上取第一个含 `subset_*perdim/` 的目录；都没有就用脚本目录。
    不要用写死的 '/workspace'（host 上不存在），也不要直接拿脚本目录当 root（脚本可能在子目录）。
    """
    env = os.environ.get("VBENCH_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve().parent
    for cand in (here, here.parent):
        if any(p.is_dir() for p in cand.glob("subset_*perdim")):
            return cand
    return here


def _env_int(name: str, default: int) -> int:
    """读取整数环境变量；空值走默认，非法值明确报错。"""
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"[ERROR] 环境变量 {name} 必须是整数: {raw!r}")


def _resolve_per_dim(cli_value):
    """CLI --per-dim 优先；否则 VBENCH_PER_DIM；最后默认 20。"""
    if cli_value is not None:
        return int(cli_value)
    return _env_int("VBENCH_PER_DIM", 20)



HERE = Path(__file__).resolve().parent          # 仅用于打印/兜底

# 任务要求的三配置：配置名 -> num_inference_steps
CONFIGS = OrderedDict([("steps20", 20), ("steps35", 35), ("steps50", 50)])
EXPECTED_DIMS = 16

REQUIRED_META_FIELDS = ("video_name", "prompt", "dimensions", "aux_info")
REQUIRED_TEMPLATE_FIELDS = ("name", "arm", "seed", "payload_template")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="生成 <root>/subset_${N}perdim/tasks.json（三配置 × 每维 N 条）"
    )
    ap.add_argument("--root", default=_default_root(),
                    help="工作区根目录，默认脚本所在目录 %(default)s")
    ap.add_argument("--per-dim", type=int, default=None,
                    help="每维条数 N，默认 20；也可用环境变量 VBENCH_PER_DIM（CLI 优先）")
    ap.add_argument("--videos-per-prompt", type=int, default=5, help="independent generations per selected prompt")
    configs = ap.add_mutually_exclusive_group()
    configs.add_argument("--config", choices=list(CONFIGS), help="one configuration (default steps20)")
    configs.add_argument("--all-configs", action="store_true", help="explicit steps20/35/50 comparison")
    ap.add_argument("--full", action="store_true", help="all official prompts at the selected repetition count")
    ap.add_argument("--meta", default=None,
                    help="输入 meta，默认 <root>/subset_${N}perdim/full_meta_${N}.json")
    ap.add_argument("--template", default=None,
                    help="输入模板，默认 <root>/subset_${N}perdim/tasks_template.json")
    ap.add_argument("--out", default=None,
                    help="输出文件，默认 <root>/subset_${N}perdim/tasks.json")
    return ap.parse_args()


def load_json(path: Path):
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise SystemExit(f"[ERROR] 缺少输入文件: {path}")
    except json.JSONDecodeError as e:
        raise SystemExit(f"[ERROR] JSON 解析失败: {path}: {e}")


def get_items(meta_doc) -> list:
    """兼容 {"items":[...]} 与裸 list。"""
    if isinstance(meta_doc, dict):
        items = meta_doc.get("items")
        if items is None:
            # 有些旧 meta 可能直接以 video_name 为 key；这里不做猜测，明确报错。
            raise SystemExit(
                f"[ERROR] meta 是 dict 但没有 'items' 字段，实际 keys={list(meta_doc)[:10]}"
            )
    elif isinstance(meta_doc, list):
        items = meta_doc
    else:
        raise SystemExit(f"[ERROR] meta 顶层必须是 dict 或 list，实际 {type(meta_doc).__name__}")
    if not isinstance(items, list) or not items:
        raise SystemExit("[ERROR] meta items 必须是非空 list")
    return items


def validate_meta(items: list, per_dim: int) -> None:
    """校验 16 维每维恰好 per_dim 条、video_name 唯一；item 总数由输入决定。"""
    names = Counter()
    dim_counter = Counter()
    problems = []
    for idx, it in enumerate(items):
        if not isinstance(it, dict):
            problems.append(f"第 {idx} 条不是 dict: {type(it).__name__}")
            continue
        missing = [k for k in REQUIRED_META_FIELDS if k not in it]
        if missing:
            problems.append(f"第 {idx} 条缺少字段 {missing}")
            continue
        name = it["video_name"]
        if not isinstance(name, str) or not name.strip():
            problems.append(f"第 {idx} 条 video_name 非法: {name!r}")
            continue
        if not isinstance(it["prompt"], str) or not it["prompt"].strip():
            problems.append(f"第 {idx} 条 prompt 为空")
            continue
        dims = it["dimensions"]
        if not isinstance(dims, list) or not dims:
            problems.append(f"第 {idx} 条 dimensions 非法: {dims!r}")
            continue
        if not isinstance(it["aux_info"], dict):
            problems.append(f"第 {idx} 条 aux_info 不是 dict: {type(it['aux_info']).__name__}")
            continue
        names[name] += 1
        for d in dims:
            if not isinstance(d, str) or not d:
                problems.append(f"第 {idx} 条 dimension 非法: {d!r}")
            else:
                dim_counter[d] += 1

    if problems:
        raise SystemExit("[ERROR] meta 校验失败:\n  - " + "\n  - ".join(problems[:20]))

    dup = {n: c for n, c in names.items() if c > 1}
    if dup:
        raise SystemExit(f"[ERROR] meta video_name 不唯一: {list(dup.items())[:5]}")

    if len(dim_counter) != EXPECTED_DIMS:
        raise SystemExit(
            f"[ERROR] 维度数应为 {EXPECTED_DIMS}，实际 {len(dim_counter)}: "
            f"{sorted(dim_counter)}"
        )
    bad = {d: c for d, c in dim_counter.items() if per_dim is not None and c != per_dim}
    if bad:
        raise SystemExit(
            f"[ERROR] 每个维度应恰好 {per_dim} 条，异常: {bad}"
        )


def full_prompts(rows):
    prompts = {}
    for row in rows:
        prompt = row["prompt_en"]
        item = prompts.setdefault(prompt, {"prompt": prompt, "video_name": f"{len(prompts):05d}.mp4",
                                           "dimensions": [], "aux_info": {}})
        for dim in row["dimension"]:
            if dim not in item["dimensions"]:
                item["dimensions"].append(dim)
        item["aux_info"].update(row.get("auxiliary_info", {}))
    return list(prompts.values())


def expand_samples(items, copies, base_seed):
    expanded = []
    if copies < 1:
        raise SystemExit("--videos-per-prompt must be positive")
    for i, row in enumerate(items):
        name = Path(row["video_name"])
        for k in range(copies):
            filename = name.name if k == 0 else f"{name.stem}-sample{k}{name.suffix}"
            expanded.append({**row, "video_name": filename, "sample_index": k,
                             "seed": base_seed + i * copies + k})
    return expanded


def build_doc(items: list, template: dict, configs=CONFIGS) -> dict:
    missing = [k for k in REQUIRED_TEMPLATE_FIELDS if k not in template]
    if missing:
        raise SystemExit(f"[ERROR] 模板缺少字段: {missing}")
    if not isinstance(template["payload_template"], dict):
        raise SystemExit("[ERROR] 模板 payload_template 必须是 dict")
    # endpoint / endpoints 现在是**可选覆盖**；留空则由驱动运行时发现。
    ep = template.get("endpoint")
    if ep is not None and (not isinstance(ep, str) or not ep.strip()):
        raise SystemExit("[ERROR] 模板 endpoint 若提供必须是非空字符串（或留空/省略）")
    eps = template.get("endpoints")
    if eps is not None and not (isinstance(eps, list) and all(isinstance(x, str) and x.strip() for x in eps)):
        raise SystemExit("[ERROR] 模板 endpoints 若提供必须是非空字符串 list（或留空/省略）")
    if not isinstance(template["seed"], int):
        raise SystemExit(f"[ERROR] 模板 seed 必须是 int，实际 {type(template['seed']).__name__}")

    tasks = []
    for config, steps in configs.items():
        for it in items:
            tasks.append({
                "config": config,
                "num_inference_steps": steps,
                "video_name": it["video_name"],
                "prompt": it["prompt"],
                "sample_index": it["sample_index"],
                "seed": it["seed"],
                "dimensions": list(it["dimensions"]),
                "aux_info": it["aux_info"],
            })

    doc = {
        "name": template["name"],
        "arm": template["arm"],
        "seed": template["seed"],
        "payload_template": template["payload_template"],
        "tasks": tasks,
        "note": template.get("note", ""),
    }
    # 可选覆盖：仅当模板显式给了非空端点时才写进 tasks.json
    if template.get("endpoint"):
        doc["endpoint"] = template["endpoint"]
    if template.get("endpoints"):
        doc["endpoints"] = list(template["endpoints"])
    doc["_endpoint_note"] = template.get("_endpoint_note") or (
        "endpoint/endpoints 可选；留空则由 gen_worker_20perdim.py 运行时发现"
    )
    return doc


def validate_doc(doc: dict, per_dim: int, expected_items: int, config_steps=CONFIGS) -> None:
    tasks = doc.get("tasks")
    if not isinstance(tasks, list):
        raise SystemExit("[ERROR] 输出 tasks 必须是 list")
    expected_tasks = len(config_steps) * expected_items
    if len(tasks) != expected_tasks:
        raise SystemExit(f"[ERROR] 任务数应为 {expected_tasks}，实际 {len(tasks)}")

    configs = list(config_steps)
    names_by_cfg = {c: Counter() for c in configs}
    dims_by_cfg = {c: Counter() for c in configs}
    steps_by_cfg = {c: set() for c in configs}

    for idx, t in enumerate(tasks):
        if not isinstance(t, dict):
            raise SystemExit(f"[ERROR] 第 {idx} 条 task 不是 dict")
        c = t.get("config")
        if c not in config_steps:
            raise SystemExit(f"[ERROR] 第 {idx} 条 config 非法: {c!r}")
        if t.get("num_inference_steps") != config_steps[c]:
            raise SystemExit(
                f"[ERROR] {c} 第 {idx} 条 num_inference_steps 应为 {config_steps[c]}，"
                f"实际 {t.get('num_inference_steps')!r}"
            )
        for k in ("video_name", "prompt", "dimensions", "aux_info"):
            if k not in t:
                raise SystemExit(f"[ERROR] {c} 第 {idx} 条缺少字段 {k}")
        names_by_cfg[c][t["video_name"]] += 1
        dims = t["dimensions"]
        if not isinstance(dims, list) or not dims:
            raise SystemExit(f"[ERROR] {c} {t['video_name']} dimensions 非法: {dims!r}")
        for d in dims:
            dims_by_cfg[c][d] += 1
        steps_by_cfg[c].add(t["num_inference_steps"])

    # 每 config 每维恰好 per_dim 条
    for c in configs:
        if len(dims_by_cfg[c]) != EXPECTED_DIMS:
            raise SystemExit(
                f"[ERROR] {c} 维度数应为 {EXPECTED_DIMS}，实际 {len(dims_by_cfg[c])}"
            )
        bad = {d: n for d, n in dims_by_cfg[c].items() if per_dim is not None and n != per_dim}
        if bad:
            raise SystemExit(f"[ERROR] {c} 每维应恰好 {per_dim} 条，异常: {bad}")
        if len(names_by_cfg[c]) != expected_items:
            raise SystemExit(
                f"[ERROR] {c} 唯一 video_name 应为 {expected_items}，"
                f"实际 {len(names_by_cfg[c])}"
            )
        if len(steps_by_cfg[c]) != 1:
            raise SystemExit(f"[ERROR] {c} num_inference_steps 不唯一: {steps_by_cfg[c]}")

    # 三个 config 的 video_name 集合完全相同
    base_cfg = configs[0]
    base = set(names_by_cfg[base_cfg])
    for c in configs[1:]:
        got = set(names_by_cfg[c])
        if got != base:
            only_a = list(base - got)[:5]
            only_b = list(got - base)[:5]
            raise SystemExit(
                f"[ERROR] {base_cfg} 与 {c} 的 video_name 集合不同: "
                f"仅在 {base_cfg}: {only_a}; 仅在 {c}: {only_b}"
            )
    # 每个 config 内部名次唯一
    for c in configs:
        dup = {n: k for n, k in names_by_cfg[c].items() if k > 1}
        if dup:
            raise SystemExit(f"[ERROR] {c} video_name 重复: {list(dup.items())[:5]}")


def atomic_write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def print_stats(doc: dict, meta_path: Path, tpl_path: Path, out_path: Path,
                per_dim: int, meta_items: int, config_steps=CONFIGS) -> None:
    tasks = doc["tasks"]
    configs = list(config_steps)
    print(f"meta      : {meta_path}  ({meta_items} items, per_dim={per_dim})")
    print(f"template  : {tpl_path}")
    print(f"output    : {out_path}  ({len(tasks)} tasks)")
    ep_desc = doc.get("endpoint") or (",".join(doc.get("endpoints") or []) or "<auto-discover at run time>")
    print(f"seed      : {doc['seed']}    endpoint: {ep_desc}")
    print("per-config:")
    for c in configs:
        ct = [t for t in tasks if t["config"] == c]
        names = {t["video_name"] for t in ct}
        dims = Counter(d for t in ct for d in t["dimensions"])
        print(f"  {c:7s} steps={config_steps[c]:>2d} tasks={len(ct):3d} unique_video={len(names):3d} "
              f"dims={len(dims):2d} min/max per dim={min(dims.values())}/{max(dims.values())}")
    all_names = {t["video_name"] for t in tasks}
    print(f"unique video_name (all configs): {len(all_names)}")
    print(f"validation: OK — expected per dimension: {per_dim if per_dim is not None else 'full metadata'}; "
          "selected configs share the same video_name set")


def main() -> int:
    args = parse_args()
    per_dim = _resolve_per_dim(args.per_dim)
    if per_dim < 1:
        raise SystemExit(f"[ERROR] --per-dim 必须 >= 1，实际 {per_dim}")
    root = Path(args.root).resolve()
    subset_dir = root / f"subset_{per_dim}perdim"
    meta_path = Path(args.meta) if args.meta else subset_dir / f"full_meta_{per_dim}.json"
    tpl_path = Path(args.template) if args.template else subset_dir / "tasks_template.json"
    out_path = Path(args.out) if args.out else subset_dir / "tasks.json"

    if args.full:
        if args.per_dim is not None:
            raise SystemExit("Choose --full or --per-dim")
        subset_dir = root / "full"
        out_path = Path(args.out) if args.out else subset_dir / "tasks.json"
        source = Path("VBench-official-pkg/vbench/VBench_full_info.json")
        meta_path = Path(args.meta) if args.meta else next((p for p in
            [root / source, HERE.parent / "assets" / source] if p.is_file()), root / source)
    if not args.template and not tpl_path.is_file():
        tpl_path = HERE.parent / "assets" / "tasks_template.json"
    if not args.full and not args.meta and not meta_path.exists():
        bundled = HERE.parent / "assets" / meta_path.name
        if bundled.is_file():
            meta_path = bundled
    meta_doc = load_json(meta_path)
    template = load_json(tpl_path)
    items = full_prompts(meta_doc) if args.full else get_items(meta_doc)
    per_dim = None if args.full else per_dim
    validate_meta(items, per_dim)
    config = args.config or "steps20"
    config_steps = CONFIGS if args.all_configs else {config: CONFIGS[config]}
    copies = args.videos_per_prompt
    items = expand_samples(items, copies, template["seed"])
    expected = per_dim * copies if per_dim is not None else None
    validate_meta(items, expected)
    doc = build_doc(items, template, config_steps)
    doc["prompts_per_dimension"] = per_dim
    doc["videos_per_prompt"] = copies
    validate_doc(doc, expected, len(items), config_steps)
    sample_path = out_path.parent / "samples_meta.json"
    expanded_meta = {"items": items, "prompts_per_dimension": per_dim, "videos_per_prompt": copies}
    for target, data in ((out_path, doc), (sample_path, expanded_meta)):
        if target.exists() and load_json(target) != data:
            raise SystemExit(f"Existing plan differs at {target}. Choose a fresh run directory.")
    atomic_write_json(sample_path, expanded_meta)
    atomic_write_json(out_path, doc)
    print_stats(doc, meta_path, tpl_path, out_path, expected, len(items), config_steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
