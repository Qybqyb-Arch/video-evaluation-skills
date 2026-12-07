#!/usr/bin/env python3
"""官方 VBench 0.1.5 三配置（20 / 35 / 50 步）每维 N 条结果汇总。

读取：
  <root>/subset_${N}perdim/official_vbench/{steps20,steps35,steps50}/<dim>_result.json
写出：
  <root>/subset_${N}perdim/official_vbench/<cfg>/scoring_status.json
  <root>/subset_${N}perdim/official_vbench/official_three_config_comparison.json
  <root>/subset_${N}perdim/official_vbench/official_three_config_comparison.md

每维期望 n=N：n==N -> ok，结果存在但 n!=N -> partial，
结果文件缺失 -> missing，结果文件内含 error -> error（均不抛异常）。

N 默认 20，可用 --per-dim N 或环境变量 VBENCH_PER_DIM 指定（CLI 优先）。
expect 优先从 <subset_dir>/full_meta_${N}.json 的 dimensions 计数自动推断；
meta 读不到时退回 --per-dim，并打印告警。
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

def _default_root():
    """推断工作区根——**全项目统一这一种约定**。

    规则：从脚本目录开始，向上取第一个含 `subset_*perdim/` 的目录；都没有就用脚本目录。
    不要写死任何固定挂载点，也不要直接拿脚本目录当 root（脚本可能在子目录）。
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


def infer_expect(root, per_dim: int) -> int:
    """从 meta 的 dimensions 计数推断每维应有条数；读不到/不一致时告警并退回 per_dim。"""
    subset_dir = Path(root) / f"subset_{per_dim}perdim"
    meta = subset_dir / "samples_meta.json"
    if not meta.exists():
        meta = subset_dir / f"full_meta_{per_dim}.json"
    try:
        doc = json.loads(meta.read_text(encoding="utf-8"))
        items = doc.get("items") if isinstance(doc, dict) else doc
        if not isinstance(items, list) or not items:
            raise ValueError("meta items 为空或不是 list")
        cnt = Counter()
        for it in items:
            dims = it.get("dimensions") if isinstance(it, dict) else None
            if isinstance(dims, list):
                for d in dims:
                    cnt[d] += 1
        if not cnt:
            raise ValueError("meta 中没有 dimensions")
        values = list(cnt.values())
        uniq = sorted(set(values))
        if len(uniq) != 1:
            print(f"[warn] meta 每维条数不一致 {uniq}（{meta}）；取最常见值 "
                  f"{Counter(values).most_common(1)[0][0]}", file=sys.stderr)
            expect = Counter(values).most_common(1)[0][0]
        else:
            expect = uniq[0]
        print(f"[info] per_dim={per_dim} expect_per_dim={expect} (auto from {meta})")
        return int(expect)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] 无法从 meta 推断 expect_per_dim: {meta}: {exc!r}; "
              f"退回 --per-dim={per_dim}", file=sys.stderr)
        return int(per_dim)



# 维度顺序与中文名必须与 export_scores_json.py 保持一致（16 维的规范顺序只有一处权威定义）。
DIMS = [
    ('subject_consistency', '主体一致性'),
    ('background_consistency', '背景一致性'),
    ('temporal_flickering', '时间闪烁'),
    ('motion_smoothness', '运动平滑度'),
    ('dynamic_degree', '动态程度'),
    ('aesthetic_quality', '美学质量'),
    ('imaging_quality', '成像质量'),
    ('temporal_style', '时间风格'),
    ('overall_consistency', '整体一致性'),
    ('object_class', '物体类别'),
    ('multiple_objects', '多物体'),
    ('color', '颜色'),
    ('spatial_relationship', '空间关系'),
    ('appearance_style', '外观风格'),
    ('human_action', '人类动作'),
    ('scene', '场景'),
]

CONFIGS = [
    ('steps20', '20步'),
    ('steps35', '35步'),
    ('steps50', '50步'),
]
TOOL = 'VBench official 0.1.5 (PyPI)'
GEN_DEVICE_LABEL = os.environ.get('VBENCH_DEVICE_NAME') or '生成设备'

COMPAT_NOTES = [
    'color: official matching logic unchanged; zero-division guard counts no-match videos as 0',
    'human_action: filenames carry Kinetics label via ha_view symlinks; timm cache_dir shim added',
    'motion_smoothness: trusted AMT checkpoint loaded with weights_only=False',
    'scene: local BERT directory used for tag2text because HF cache safetensors migration was corrupt',
]


def _read_result(path):
    """读单个维度结果。

    返回 (payload, exists, read_error)：
      - 文件不存在: (None, False, None)
      - 读取/解析失败: (None, True, '<err>')
      - 成功: (dict|list, True, None)
    """
    p = Path(path)
    if not p.exists():
        return None, False, None
    try:
        return json.loads(p.read_text(encoding='utf-8')), True, None
    except Exception as exc:  # noqa: BLE001
        return None, True, repr(exc)


def _classify(payload, exists, read_error, expect: int):
    """返回 (status, n_videos|None, mean|None, seconds|None, reason|None)。"""
    if not exists:
        return 'missing', None, None, None, None
    if read_error is not None:
        return 'error', None, None, None, read_error
    if not isinstance(payload, dict):
        return 'error', None, None, None, 'result json is not an object'
    if payload.get('error'):
        last = str(payload['error']).strip().splitlines()
        return 'error', None, None, None, (last[-1][:300] if last else 'error')

    n = payload.get('n')
    mean = payload.get('average_score')
    seconds = payload.get('elapsed_s')
    if isinstance(n, bool) or not isinstance(n, (int, float)):
        return 'partial', n, mean, seconds, 'missing/invalid n field'
    return ('ok' if n == expect else 'partial'), n, mean, seconds, None


def build(root, per_dim: int, expect: int):
    subset_name = f"subset_{per_dim}perdim"
    prompt_set = f"{subset_name}/full_meta_{per_dim}.json"
    base = Path(root) / subset_name / 'official_vbench'
    comparison = {
        'meta': {
            'tool': TOOL,
            'n_expected': expect,
            'prompts_per_dimension': per_dim, 'videos_per_prompt': expect // per_dim,
            'n_expected_default': expect,
            'prompt_set': prompt_set,
            'configs': [{'key': k, 'label': label} for k, label in CONFIGS],
            'generated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        },
        'dims': {},
    }
    per_config = {}          # cfg -> {dim: (dim, cn, status_entry)}
    unfinished = []          # (cfg, label, dim, cn, status)

    for cfg, label in CONFIGS:
        out_dir = base / cfg
        out_dir.mkdir(parents=True, exist_ok=True)
        status_obj = {
            '_meta': {
                'tool': TOOL,
                'config': cfg,
                'n_expected': expect,
            'prompts_per_dimension': per_dim, 'videos_per_prompt': expect // per_dim,
                'prompt_set': prompt_set,
                'results_dir': f'{subset_name}/official_vbench/{cfg}',
                'compat_notes': list(COMPAT_NOTES),
            }
        }
        per_config[cfg] = {}
        for dim, cn in DIMS:
            dim_expect = expect
            payload, exists, read_error = _read_result(out_dir / f'{dim}_result.json')
            status, n_videos, mean, seconds, reason = _classify(
                payload, exists, read_error, dim_expect)
            entry = {
                'status': status,
                'seconds': seconds,
                'n_videos': n_videos,
                'expect': dim_expect,
                'mean': mean,
            }
            if reason:
                entry['reason'] = reason
            status_obj[f'{dim}@{cfg}'] = entry
            per_config[cfg][dim] = entry
            if entry['status'] not in ('ok', 'n/a'):
                unfinished.append((cfg, label, dim, cn, entry['status']))

        (out_dir / 'scoring_status.json').write_text(
            json.dumps(status_obj, ensure_ascii=False, indent=2), encoding='utf-8')

    # 16 维 × 3 配置对比
    for dim, cn in DIMS:
        entry = {
            'name_cn': cn,
            'means': {},
            'n': {},
            'status': {},
            'expect': expect,
        }
        for cfg, label in CONFIGS:
            e = per_config[cfg][dim]
            entry['means'][cfg] = e['mean']
            entry['n'][cfg] = e['n_videos']
            entry['status'][cfg] = e['status']
            entry[label] = e['mean']          # 兼容参考脚本的 '20步' / '35步' / '50步' 键
        comparison['dims'][dim] = entry


    base.mkdir(parents=True, exist_ok=True)
    (base / 'official_three_config_comparison.json').write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding='utf-8')

    def fmt(v):
        return f'{v:.4f}' if isinstance(v, (int, float)) else '—'

    lines = [
        f'# VBench 1.0 文生视频三配置对比（20 / 35 / 50 步；VBench 每维 expect n={expect}）',
        '',
        '| 维度 | 20 步 | 35 步 | 50 步 | 状态(20/35/50) |',
        '|---|---:|---:|---:|---|',
    ]
    for dim, cn in DIMS:
        e = comparison['dims'][dim]
        st = '/'.join(('n-a' if e['status'][k] == 'n/a' else e['status'][k])
                      for k, _ in CONFIGS)
        lines.append(
            f"| {cn}（{dim}） | {fmt(e['means']['steps20'])} | "
            f"{fmt(e['means']['steps35'])} | {fmt(e['means']['steps50'])} | {st} |")
    lines.append('')

    if unfinished:
        lines.append('## 未跑完 / 异常维度')
        lines.append('')
        for cfg, label, dim, cn, status in unfinished:
            lines.append(f'- `{cfg}` / {cn}（{dim}）: **{status}**')
        lines.append('')
    else:
        lines.append(f'全部 16 个 VBench 维度 × 3 配置均为 n={expect}（ok）。')
        lines.append('')

    md = '\n'.join(lines)
    (base / 'official_three_config_comparison.md').write_text(md, encoding='utf-8')
    return comparison, unfinished, md


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=_default_root(),
                    help='工作区根；默认自动发现，也可用 VBENCH_ROOT')
    ap.add_argument('--per-dim', type=int, default=None,
                    help='每维条数 N，默认 20；也可用环境变量 VBENCH_PER_DIM（CLI 优先）')
    args = ap.parse_args()

    per_dim = _resolve_per_dim(args.per_dim)
    if per_dim < 1:
        raise SystemExit(f'[ERROR] --per-dim 必须 >= 1，实际 {per_dim}')
    expect = infer_expect(args.root, per_dim)
    comparison, unfinished, md = build(args.root, per_dim, expect)
    print(md)
    if unfinished:
        print(f'[warn] {len(unfinished)} 个 维度@配置 未达到 n={expect} 或缺失/报错：')
        for cfg, label, dim, cn, status in unfinished:
            print(f'  - {cfg} {dim} ({cn}): {status}')
    else:
        print(f'[ok] 全部 16 维 × {len(CONFIGS)} 配置 n={expect}')
    subset_name = f'subset_{per_dim}perdim'
    print('written', Path(args.root) / subset_name / 'official_vbench' / 'official_three_config_comparison.json')
    print('written', Path(args.root) / subset_name / 'official_vbench' / 'official_three_config_comparison.md')


if __name__ == '__main__':
    main()
