#!/usr/bin/env python3
"""把三配置（steps20 / steps35 / steps50，每维 N 条）VBench 评测分数汇总成一份 JSON。

读取（存在即纳入；缺失来源标 available=false，不抛异常）：
  - <root>/subset_${N}perdim/official_vbench/<cfg>/<dim>_result.json
  - <root>/subset_${N}perdim/official_vbench/<cfg>/scoring_status.json

写出：
  <root>/subset_${N}perdim/VBENCH_ALL_SCORES.json

N 默认 20，可用 --per-dim N 或环境变量 VBENCH_PER_DIM 指定（CLI 优先）。
expect 优先从 <subset_dir>/full_meta_${N}.json 的 dimensions 计数自动推断；
meta 读不到时退回 --per-dim，并打印告警。

用法（任意工作区均可）：
  python export_scores_json.py                                  # 默认 N=20
  python export_scores_json.py --root /data/vbench-work --per-dim 12
  python export_scores_json.py --include-per-video              # 附带每条视频分数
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



# 16 维中文名与顺序必须与 aggregate_official_vbench_20perdim.py 保持一致。
DIMS_CN = {
    'subject_consistency': '主体一致性', 'background_consistency': '背景一致性',
    'temporal_flickering': '时间闪烁', 'motion_smoothness': '运动平滑度',
    'dynamic_degree': '动态程度', 'aesthetic_quality': '美学质量',
    'imaging_quality': '成像质量', 'temporal_style': '时间风格',
    'overall_consistency': '整体一致性', 'object_class': '物体类别',
    'multiple_objects': '多物体', 'color': '颜色',
    'spatial_relationship': '空间关系', 'appearance_style': '外观风格',
    'human_action': '人类动作', 'scene': '场景',
}
DIMS = list(DIMS_CN)

CONFIGS = [
    ('steps20', '20步'),
    ('steps35', '35步'),
    ('steps50', '50步'),
]

TOOL = 'VBench official 0.1.5 (PyPI)'
MODEL = os.environ.get('VBENCH_MODEL_NAME') or 'unspecified'


def load(path):
    """读 JSON；不存在返回 (None, False)；解析失败返回 ({'__error__':...}, True)。"""
    p = Path(path)
    if not p.exists():
        return None, False
    try:
        return json.loads(p.read_text(encoding='utf-8')), True
    except Exception as exc:  # noqa: BLE001
        return {'__error__': repr(exc)}, True


def as_pct(score):
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    return round(score * 100, 6)


def find_status(status_data, dim, cfg):
    """兼容 `<dim>@<cfg>` / `vbench_<dim>` / `<dim>` 三种键名。"""
    if not isinstance(status_data, dict):
        return None
    for key in (f'{dim}@{cfg}', f'vbench_{dim}', dim):
        val = status_data.get(key)
        if isinstance(val, dict):
            return val
    return None


def build_config(root, cfg, include_per_video, per_dim: int, expect: int):
    """返回该 config 的 dimensions 字典及来源可用性。"""
    subset_name = f"subset_{per_dim}perdim"
    base = Path(root) / subset_name / 'official_vbench' / cfg
    status_data, status_exists = load(base / 'scoring_status.json')
    dimensions = {}
    source_available = False

    for dim in DIMS:
        cn = DIMS_CN[dim]
        payload, result_exists = load(base / f'{dim}_result.json')
        st = find_status(status_data, dim, cfg)

        dim_expect = expect
        entry = {
            'name_cn': cn,
            'available': False,
            'score': None,
            'score_pct': None,
            'n': None,
            'expect': dim_expect,
            'status': 'missing',
        }

        result_ok = (result_exists and isinstance(payload, dict)
                     and not payload.get('__error__') and not payload.get('error'))
        if result_ok:
            n = payload.get('n')
            score = payload.get('average_score')
            entry['available'] = True
            entry['score'] = score
            entry['score_pct'] = as_pct(score)
            entry['n'] = n
            entry['seconds'] = payload.get('elapsed_s')
            if isinstance(n, bool) or not isinstance(n, (int, float)):
                entry['status'] = 'partial'
            else:
                entry['status'] = 'ok' if n == dim_expect else 'partial'
            if include_per_video:
                entry['video_scores'] = payload.get('video_scores')
        elif result_exists and isinstance(payload, dict) and payload.get('error'):
            entry['status'] = 'error'
            entry['available'] = False
            err = str(payload.get('error')).strip().splitlines()
            entry['error'] = err[-1][:500] if err else 'error'
        elif result_exists and isinstance(payload, dict) and payload.get('__error__'):
            entry['status'] = 'error'
            entry['error'] = payload.get('__error__')

        # 仅当 result 缺失或无法解析时，才允许 scoring_status.json 作为兜底来源；
        # 明确带 error 的 result 保持 error，不被可能过期的 status mean 覆盖。
        result_readable = result_exists and isinstance(payload, dict) and not payload.get('__error__')
        if not entry['available'] and isinstance(st, dict) and (not result_readable):
            if not result_exists or payload.get('__error__'):
                mean = st.get('mean')
                if isinstance(mean, (int, float)) and not isinstance(mean, bool):
                    entry['available'] = True
                    entry['score'] = mean
                    entry['score_pct'] = as_pct(mean)
                    entry['n'] = st.get('n_videos')
                    entry['status'] = st.get('status', 'partial')
                elif entry['status'] == 'missing':
                    entry['status'] = st.get('status', 'missing')
        if isinstance(st, dict):
            entry['expect'] = dim_expect
            if entry.get('seconds') is None:
                entry['seconds'] = st.get('seconds')
            if entry.get('n') is None:
                entry['n'] = st.get('n_videos')

        if entry['available']:
            source_available = True
        dimensions[dim] = entry

    return dimensions, bool(status_exists), source_available


def build_doc(root, include_per_video, per_dim: int, expect: int):
    subset_name = f"subset_{per_dim}perdim"
    configs = {}
    summary_configs = {}
    validation_configs = {}
    issues = []

    for cfg, label in CONFIGS:
        dims, status_exists, source_available = build_config(
            root, cfg, include_per_video, per_dim, expect)
        configs[cfg] = {
            'label': label,
            'source_dir': f'{subset_name}/official_vbench/{cfg}',
            'scoring_status_available': status_exists,
            'dimensions': dims,
        }

        ok_dims = [d for d in DIMS if dims[d].get('status') == 'ok']
        available_dims = [d for d in DIMS if dims[d].get('available')]
        missing_dims = [d for d in DIMS if dims[d].get('status') == 'missing']
        partial_dims = [d for d in DIMS if dims[d].get('status') == 'partial']
        error_dims = [d for d in DIMS if dims[d].get('status') == 'error']
        na_dims = [d for d in DIMS if dims[d].get('status') == 'n/a']
        # ⚠️ 以下两个均值语义不同，字段名必须如实反映，否则会被误读成"16 维均值"：
        #   mean_available_dims —— 所有「有分数」的维度（**可能含 partial**，维度数也可能 <16）
        #   mean_ok_only        —— 只统计 status == 'ok' 的维度（更严格、更适合对外报）
        def _num(x):
            return isinstance(x, (int, float)) and not isinstance(x, bool)

        scores = [dims[d]['score'] for d in DIMS if _num(dims[d].get('score'))]
        ok_scores = [dims[d]['score'] for d in DIMS
                     if dims[d].get('status') == 'ok' and _num(dims[d].get('score'))]
        mean_avail = round(sum(scores) / len(scores), 6) if scores else None
        mean_ok = round(sum(ok_scores) / len(ok_scores), 6) if ok_scores else None

        summary_configs[cfg] = {
            'label': label,
            'dimension_count': len(DIMS),
            'vbench_dimension_count': len(DIMS),
            'dimensions_available': len(available_dims),
            'dimensions_ok': len(ok_dims),
            'dimensions_na': len(na_dims),
            'all_ok': len(ok_dims) + len(na_dims) == len(DIMS),
            'all_vbench_ok': all(dims[d].get('status') == 'ok' for d in DIMS),
            'not_ok_dimensions': [d for d in DIMS if dims[d].get('status') not in ('ok', 'n/a')],
            # 准确名（推荐使用）
            'mean_available_dims': mean_avail,
            'mean_available_dims_pct': as_pct(mean_avail),
            'mean_ok_only': mean_ok,
            'mean_ok_only_pct': as_pct(mean_ok),
            'mean_dims_used': len(scores),
            'mean_ok_dims_used': len(ok_scores),
            'mean_semantics': ('mean_available_dims / mean_ok_only 仅统计 VBench 16 维。'),
            'missing_dimensions': missing_dims,
            'partial_dimensions': partial_dims,
            'error_dimensions': error_dims,
        }
        validation_configs[cfg] = {
            'available': source_available,
            'missing_dimensions': missing_dims,
            'partial_dimensions': partial_dims,
            'error_dimensions': error_dims,
            'ok_dimensions': ok_dims,
            'na_dimensions': na_dims,
        }
        if not source_available:
            issues.append(f'{cfg}: 未找到任何结果（{subset_name}/official_vbench/{cfg}/）')
        if missing_dims:
            issues.append(f"{cfg}: {len(missing_dims)} 维缺失 -> {', '.join(missing_dims)}")
        if partial_dims:
            issues.append(f"{cfg}: {len(partial_dims)} 维 n != {expect} -> {', '.join(partial_dims)}")
        if error_dims:
            issues.append(f"{cfg}: {len(error_dims)} 维报错 -> {', '.join(error_dims)}")

    all_ok = all(s['all_ok'] for s in summary_configs.values()) if summary_configs else False
    any_available = any(c['available'] for c in validation_configs.values())

    doc = {
        'schema_version': '2.0',
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'model': MODEL,
        'tool': TOOL,
        'root': str(root),
        'notes': [
            f'三配置 steps20/steps35/steps50；16 个 VBench 维度 expect={expect}（status=ok 仅当 n=={expect}）。',
            '所有分数直接来自各 <dim>_result.json / scoring_status.json，未做二次加工。',
            '缺失来源以 available=false 表示，不抛异常；partial/error/missing 维度不得作为有效结论。',
            'score 为维度原始均分（0-1），score_pct 为百分数。',
        ],
        'summary': {
            'model': MODEL,
            'tool': TOOL,
            'expect_per_dim': expect,
            'prompts_per_dimension': per_dim, 'videos_per_prompt': expect // per_dim,
            'per_dim': per_dim,
            'expected_dimension_count': len(DIMS),
            'vbench_dimension_count': len(DIMS),
            'three_config_available': any_available,
            'three_config_all_ok': all_ok,
            'configs': summary_configs,
        },
        'three_config': {
            'available': any_available,
            'meta': {
                'tool': TOOL,
                'n_expected': expect,
                'prompt_set': f'{subset_name}/full_meta_{per_dim}.json',
                'configs': [{'key': k, 'label': label} for k, label in CONFIGS],
            },
            'configs': configs,
        },
        'validation': {
            'expect_per_dim': expect,
            'prompts_per_dimension': per_dim, 'videos_per_prompt': expect // per_dim,
            'per_dim': per_dim,
            'expected_dimension_count': len(DIMS),
            'all_configs_all_ok': all_ok,
            'issues': issues,
            'configs': validation_configs,
        },
    }
    return doc


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=_default_root(),
                    help='本批次工作区根目录')
    ap.add_argument('--per-dim', type=int, default=None,
                    help='每维条数 N，默认 20；也可用环境变量 VBENCH_PER_DIM（CLI 优先）')
    ap.add_argument('--out', default=None,
                    help='输出路径，默认 <root>/subset_${N}perdim/VBENCH_ALL_SCORES.json')
    ap.add_argument('--include-per-video', action='store_true',
                    help='附带每条视频的分数（文件会显著变大）')
    args = ap.parse_args()

    per_dim = _resolve_per_dim(args.per_dim)
    if per_dim < 1:
        raise SystemExit(f'[ERROR] --per-dim 必须 >= 1，实际 {per_dim}')
    expect = infer_expect(args.root, per_dim)

    root = Path(args.root)
    out_path = (Path(args.out) if args.out
                else root / f'subset_{per_dim}perdim' / 'VBENCH_ALL_SCORES.json')

    doc = build_doc(root, args.include_per_video, per_dim, expect)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
    from finish_report import export_pdf
    export_pdf(out_path.with_suffix('.pdf'), doc)
    print(json.dumps(doc['summary'], ensure_ascii=False, indent=2))
    print(json.dumps(doc['validation'], ensure_ascii=False, indent=2))
    print('written', out_path, 'size', out_path.stat().st_size)


if __name__ == '__main__':
    main()
