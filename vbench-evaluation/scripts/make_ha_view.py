#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""通用 human_action 软链接生成器。

human_action 评测靠文件名解析 Kinetics 标签：必须为每条 human_action 视频建立
``<label>-<video_name>.mp4`` 形式的文件名。标签规则与既有实现保持一致::

    label = prompt.lower().split('person is ')[-1].strip()

本脚本从 meta 文件读取 ``video_name / prompt / dimensions``，只处理
``dimensions`` 含 ``human_action`` 的条目；链接目标写成::

    os.path.join(target_prefix, video_dir, video_name)

其中 ``target_prefix`` 可用 ``--target-prefix`` 或环境变量 ``VBENCH_TARGET_PREFIX``
指定；默认不写死任何路径：``--video-dir`` 是相对路径时会先转成绝对路径。
因此推荐让生成链接的命名空间与评测命名空间一致，或者显式用
``--target-prefix`` 做 host ↔ 容器的路径映射。

若 prompt 不含 ``'person is '``，默认**明确报错**并列出所有问题条目；
也可用 ``--missing-label raw`` 降级为完整 prompt，或 ``--missing-label skip``
显式跳过。不会静默生成坏标签。

默认尝试软链接，主机无法创建软链接时复制原视频。也可显式选择 copy。

用法示例::

    python3 make_ha_view.py \
        --meta subset_20perdim/full_meta_20.json \
        --video-dir subset_20perdim/videos_steps20 \
        --out-dir subset_20perdim/ha_view/steps20 \
        --config steps20 --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="为 meta 里的 human_action 条目创建 <label>-<video_name>.mp4 软链接",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--meta", required=True, help="meta json（含 video_name/prompt/dimensions）")
    ap.add_argument("--video-dir", required=True,
                    help="视频目录；相对路径时通常为容器内路径（如 subset_20perdim/videos_steps20）")
    ap.add_argument("--out-dir", required=True, help="软链接输出目录")
    ap.add_argument("--config", default="default", help="config 名，仅用于日志/预演标识，默认 default")
    ap.add_argument("--target-prefix", default=os.environ.get("VBENCH_TARGET_PREFIX", ""),
                    help="目标路径前缀；默认取 VBENCH_TARGET_PREFIX，未设置则由 video-dir 绝对化。")
    ap.add_argument("--materialize", choices=("auto", "symlink", "copy"), default="auto",
                    help="auto 优先使用软链接，受限时复制原始视频")
    ap.add_argument("--dry-run", action="store_true", help="只打印将要创建的链接，不建目录/不建链")
    ap.add_argument("--missing-label", choices=("error", "raw", "skip"), default="error",
                    help="prompt 不含 'person is ' 时：error=报错退出（默认）；"
                         "raw=用完整 prompt.lower() 当标签并警告；skip=警告并跳过")
    ap.add_argument("--strict", action="store_true",
                    help="只要有链接目标不存在（真缺视频）就非零退出；默认只告警")
    return ap.parse_args(argv)


def load_items(meta_path: Path) -> List[Dict[str, Any]]:
    try:
        doc = json.loads(meta_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SystemExit(f"[ERROR] 缺少 meta 文件: {meta_path}")
    except json.JSONDecodeError as e:
        raise SystemExit(f"[ERROR] meta JSON 解析失败: {meta_path}: {e}")
    if isinstance(doc, dict):
        items = doc.get("items")
    elif isinstance(doc, list):
        items = doc
    else:
        items = None
    if not isinstance(items, list) or not items:
        raise SystemExit(f"[ERROR] meta 里没有可用的 items 列表: {meta_path}")
    return items


def _require_str(item: Dict[str, Any], key: str, idx: int) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SystemExit(f"[ERROR] meta 第 {idx} 条缺少非空字符串字段 {key!r}: {item!r:.160}")
    return value.strip()


def _validate_name_component(value: str, what: str, idx: int) -> None:
    """标签/video_name 里不允许路径分隔符/NUL，避免软链接写到目录外。"""
    if "\x00" in value:
        raise SystemExit(f"[ERROR] meta 第 {idx} 条 {what} 含 NUL: {value!r}")
    if os.sep in value or (os.altsep and os.altsep in value):
        raise SystemExit(f"[ERROR] meta 第 {idx} 条 {what} 含路径分隔符，拒绝生成: {value!r}")


def label_for_prompt(prompt: str) -> str | None:
    """既有规则：prompt.lower().split('person is ')[-1].strip()。

    返回 None 表示 prompt 不含 marker，由调用方按 --missing-label 策略处理。
    """
    lowered = prompt.lower()
    marker = "person is "
    if marker not in lowered:
        return None
    return lowered.split(marker)[-1].strip()


def build_entries(items: List[Dict[str, Any]], args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], int]:
    """校验并返回待建链接条目；missing_label=skip 的条目计数单独返回。"""
    entries: List[Dict[str, Any]] = []
    skipped_missing = 0
    problems: List[str] = []

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            problems.append(f"第 {idx} 条不是 dict: {type(item).__name__}")
            continue
        dims = item.get("dimensions")
        if not isinstance(dims, list) or "human_action" not in dims:
            continue
        video_name = _require_str(item, "video_name", idx)
        prompt = _require_str(item, "prompt", idx)
        _validate_name_component(video_name, "video_name", idx)

        label = label_for_prompt(prompt)
        if label is None:
            if args.missing_label == "error":
                problems.append(
                    f"{video_name}: prompt 不含 'person is '，无法按既有规则解析 human_action 标签: {prompt!r}"
                )
                continue
            if args.missing_label == "skip":
                print(f"[WARN] config={args.config} skip {video_name}: prompt 不含 'person is '，按 --missing-label skip 跳过", file=sys.stderr)
                skipped_missing += 1
                continue
            # raw
            label = prompt.lower().strip()
            print(f"[WARN] config={args.config} {video_name}: prompt 不含 'person is '，按 --missing-label raw 使用完整 prompt 作为标签", file=sys.stderr)
        if not label:
            problems.append(f"{video_name}: 解析出的 label 为空: {prompt!r}")
            continue
        _validate_name_component(label, "label", idx)

        if args.target_prefix:
            target = os.path.join(args.target_prefix, args.video_dir, video_name)
        else:
            video_dir = args.video_dir
            if not os.path.isabs(video_dir):
                video_dir = os.path.abspath(video_dir)
            target = os.path.join(video_dir, video_name)
        link_path = Path(args.out_dir) / f"{label}-{video_name}"
        entries.append({
            "video_name": video_name,
            "label": label,
            "link_path": link_path,
            "target": target,
        })

    if problems:
        msg = "[ERROR] human_action 标签校验失败（未创建任何链接）:\n  - " + "\n  - ".join(problems[:30])
        if len(problems) > 30:
            msg += f"\n  ... 共 {len(problems)} 条问题"
        raise SystemExit(msg)
    return entries, skipped_missing


def check_targets(entries: List[Dict[str, Any]], target_prefix: str) -> Tuple[List, List, bool]:
    """检查软链目标是否真实存在。

    分三类，因为「不存在」有两种完全不同的含义：
      * ok        : 目标存在；
      * prefix_unresolvable : target_prefix 在本机不存在 ——
                     这是显式映射到另一个命名空间（如容器内路径）时的预期情形，
                     不该逐条刷屏，只需一条汇总提示；
      * missing_video : prefix 存在、但具体视频文件不在 —— **真缺视频**，
                     这类必须逐条列出并告警（否则会静默产出解不开的 dangling 链接）。

    返回 (ok, missing_video, prefix_ok)。
    """
    ok, missing = [], []
    for e in entries:
        t = e["target"]
        if os.path.exists(t):
            ok.append(e)
        else:
            missing.append(e)
    pref = os.path.abspath(target_prefix) if target_prefix else ""
    prefix_ok = os.path.exists(pref) if pref else True
    return ok, missing, prefix_ok


def create_link(entry: Dict[str, Any], dry_run: bool, config: str, mode: str = "auto") -> None:
    link_path: Path = entry["link_path"]
    target: str = entry["target"]
    if dry_run:
        print(f"[DRY-RUN] config={config} LINK {link_path} -> {target}")
        return
    link_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=link_path.parent) as staging:
            staged = Path(staging) / link_path.name
            if mode == "copy":
                shutil.copyfile(target, staged)
            else:
                try:
                    os.symlink(target, staged)
                except OSError:
                    if mode == "symlink" or not Path(target).is_file():
                        raise
                    shutil.copyfile(target, staged)
            os.replace(staged, link_path)
    except OSError as e:
        raise SystemExit(f"[ERROR] 准备动作视频失败 {link_path} -> {target}: {e}")
    print(f"LINK {link_path} -> {target}")


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    meta_path = Path(args.meta)
    items = load_items(meta_path)

    entries, skipped_missing = build_entries(items, args)

    ha_total = sum(
        1 for item in items
        if isinstance(item, dict) and isinstance(item.get("dimensions"), list)
        and "human_action" in item["dimensions"]
    )
    print(f"[INFO] meta={meta_path} config={args.config} "
          f"human_action={ha_total} links={len(entries)} skipped_missing={skipped_missing}")
    if not entries:
        print("[INFO] no human_action entries to link")
        return 0

    # 目标存在性检查（dry-run 也检查：能提前发现"有链接但没视频"）
    _ok, _missing, _prefix_ok = check_targets(entries, args.target_prefix)
    if _missing and not _prefix_ok:
        print(f"[WARN] {len(_missing)}/{len(entries)} 条链接目标在本机不存在：target_prefix="
              f"{args.target_prefix!r} 在本机不存在。这通常是**在 host 上实建**的情形——"
              f"链接只在容器内有效，host 上解不开属预期。若要在容器内生效，请在容器里跑本脚本。",
              file=sys.stderr)
    elif _missing:
        detail = ", ".join(e["video_name"] for e in _missing[:12])
        more = f" …共 {len(_missing)} 条" if len(_missing) > 12 else ""
        print(f"[WARN] {len(_missing)}/{len(entries)} 条链接目标不存在（真缺视频）：{detail}{more}",
              file=sys.stderr)
        print(f"[WARN] 这些链接会是 dangling，human_action 仍会因找不到带标签的文件而失败/得 0 分；"
              f"请先补齐视频再建链，或用 --strict 让它直接失败。", file=sys.stderr)
        if args.strict:
            raise SystemExit(f"[ERROR] --strict: {len(_missing)} 条链接目标不存在，已中止")

    for entry in entries:
        create_link(entry, args.dry_run, args.config, args.materialize)

    if args.dry_run:
        print(f"[DRY-RUN] complete: {len(entries)} links (nothing written)")
    else:
        print(f"[DONE] created {len(entries)} links in {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
