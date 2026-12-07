#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从全集 meta 构建「每维 N 条」的公共 prompt 子集。

做法：按 **维度组合** 分组（源 meta 里维度是成组出现的），每组取前 N 条。
因为各组按维度组合天然互斥，最终每个维度恰好被 N 条覆盖 —— 这正是
「三配置公共 prompt 集」需要的性质：同一批 prompt 在不同步数下对比。

这是 N≠20 时唯一的 meta 来源；N=20 可直接使用 skill 自带的同名 asset。

参数：
  --per-dim N   每维条数，默认 20；也可用环境变量 VBENCH_PER_DIM（CLI 优先）
  --src PATH    全集 meta，默认 <root>/full_meta.json
  --out PATH    输出子集 meta，默认 <root>/subset_${N}perdim/full_meta_${N}.json

用法：
  python make_subset_meta.py --per-dim 12 --src full_meta.json
  python make_subset_meta.py --per-dim 12 --out subset_12perdim/full_meta_12.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

DIMS = ['subject_consistency', 'background_consistency', 'temporal_flickering',
        'motion_smoothness', 'dynamic_degree', 'aesthetic_quality', 'imaging_quality',
        'temporal_style', 'overall_consistency', 'object_class', 'multiple_objects',
        'color', 'spatial_relationship', 'appearance_style', 'human_action', 'scene']


def _default_root() -> Path:
    """推断工作区根：优先含 subset_*perdim 的目录，否则脚本目录。"""
    env = os.environ.get("VBENCH_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve().parent
    for cand in (here, here.parent):
        if any(p.is_dir() for p in cand.glob("subset_*perdim")):
            return cand
    return here


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"[ERROR] 环境变量 {name} 必须是整数: {raw!r}")


def _resolve_per_dim(cli_value):
    if cli_value is not None:
        return int(cli_value)
    return _env_int("VBENCH_PER_DIM", 20)


def load_items(path: Path) -> list:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SystemExit(f"[ERROR] 缺少源 meta: {path}")
    except json.JSONDecodeError as exc:
        raise SystemExit(f"[ERROR] 源 meta JSON 解析失败: {path}: {exc}")
    if isinstance(doc, dict):
        items = doc.get("items")
    elif isinstance(doc, list):
        items = doc
    else:
        items = None
    if not isinstance(items, list) or not items:
        raise SystemExit(f"[ERROR] {path} 中没有可用的 items 列表")
    for idx, it in enumerate(items):
        if not isinstance(it, dict) or not isinstance(it.get("dimensions"), list):
            raise SystemExit(f"[ERROR] {path} 第 {idx} 条缺少 dimensions list")
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=str(_default_root()),
                    help='工作区根，默认脚本所在目录或含 subset_*perdim 的目录')
    ap.add_argument('--per-dim', type=int, default=None,
                    help='每个维度取多少条 prompt，默认 20；也可用 VBENCH_PER_DIM')
    ap.add_argument('--src', default=None,
                    help='全集 meta（默认 <root>/full_meta.json）')
    ap.add_argument('--out', default=None,
                    help='输出子集 meta（默认 <root>/subset_${N}perdim/full_meta_${N}.json）')
    args = ap.parse_args()

    per_dim = _resolve_per_dim(args.per_dim)
    if per_dim < 1:
        raise SystemExit(f"[ERROR] --per-dim 必须 >= 1，实际 {per_dim}")
    root = Path(args.root).resolve()
    src = Path(args.src) if args.src else root / "full_meta.json"
    out = (Path(args.out) if args.out
           else root / f"subset_{per_dim}perdim" / f"full_meta_{per_dim}.json")

    items = load_items(src)
    groups = defaultdict(list)
    for it in items:
        groups[tuple(sorted(it['dimensions']))].append(it)

    picked, short = [], {}
    for dims, members in sorted(groups.items(), key=lambda kv: (-len(kv[0]), kv[0])):
        if len(members) < per_dim:
            short[dims] = (len(members), per_dim)
            continue
        picked.extend(members[:per_dim])

    if short:
        raise SystemExit(f"[ERROR] 以下维度组合的候选不足（候选数/需要数）：{short}")

    # 校验：16 维每维恰好 per_dim 条
    cnt = Counter(d for it in picked for d in it['dimensions'])
    missing = [d for d in DIMS if d not in cnt]
    wrong = {d: cnt[d] for d in DIMS if cnt.get(d) != per_dim}
    extra = sorted(set(cnt) - set(DIMS))
    if missing or wrong or extra:
        raise SystemExit(
            f"[ERROR] 覆盖不满足每维 {per_dim}：缺失={missing} 异常={wrong} 额外维度={extra}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'items': picked}, ensure_ascii=False, indent=2),
                   encoding='utf-8')
    try:
        os.chmod(out, 0o644)
    except OSError:
        pass

    print(f"源    : {src}  ({len(items)} items, {len(groups)} 种维度组合)")
    print(f"输出  : {out}  ({len(picked)} items)")
    print(f"per-dim: {per_dim}")
    print(f"校验  : 16 维每维恰好 {per_dim} 条 OK")
    print()
    print(f"{'维度组合':<62} 取用/候选")
    for dims, members in sorted(groups.items(), key=lambda kv: (-len(kv[0]), kv[0])):
        print(f"  {str(list(dims)):<60} {min(per_dim, len(members))}/{len(members)}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
