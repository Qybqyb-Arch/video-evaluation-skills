#!/usr/bin/env python3
"""Official VBench 0.1.5 逐维评测（单个 config × 单个维度）。

这个版本不绑定任何固定本机路径：工作区根、官方包、依赖层、权重缓存、HF/Torch
缓存都可以通过 CLI 或环境变量指定；未指定时会围绕脚本/当前工作目录自动发现。

prompt 集与视频目录**由参数决定**，没有绑定任何固定子集：
  --meta        prompt 集（默认 <root>/subset_<N>perdim/full_meta_<N>.json）
  --video-root  视频目录（默认按内置 config 映射，指向 <root>/subset_<N>perdim/）
调用时必须显式传
  --meta <workspace>/subset_20perdim/full_meta_20.json
  --video-root <workspace>/subset_20perdim/videos_<cfg>
  --ha-root <workspace>/subset_20perdim/ha_view/<cfg>
否则会落到内置的 N=20 映射（N 可用 --per-dim 改）。

运行时路径可通过以下方式配置（按优先级）：
  CLI 参数  >  环境变量  >  自动发现。
主要环境变量：
  VBENCH_ROOT             工作区根（已部署脚本/数据所在目录）
  VBENCH_PKG_DIR          官方 VBench 包路径（含 vbench/__init__.py）
  VBENCH_PYLIB            vendored 依赖层路径（可选，有就加入 sys.path）
  VBENCH_CACHE_DIR        权重缓存根，默认 <root>/vbench_cache
  VBENCH_HF_HOME          HuggingFace 缓存，默认 <root>/hf_cache
  VBENCH_TORCH_HOME       torch.hub 缓存，默认 <cache>/torch_home
  VBENCH_BERT_LOCAL       scene 维 BERT 本地目录；默认 <cache>/bert-base-uncased-local
  VBENCH_MPLCONFIGDIR     matplotlib 配置目录
"""

import argparse
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path

# ---------------------------------------------------------------------------
# 运行时路径发现
# ---------------------------------------------------------------------------

def _as_dir(value):
    if not value:
        return None
    p = Path(str(value)).expanduser()
    return p.resolve() if p.is_dir() else None


def _script_dir():
    return Path(__file__).resolve().parent


def _first_dir(*candidates):
    for value in candidates:
        p = _as_dir(value)
        if p is not None:
            return p
    return None


def _auto_root():
    """自动推断工作区根：优先 VBENCH_ROOT，其次脚本/上级/cwd 中含 subset_*perdim 的目录。"""
    env = os.environ.get("VBENCH_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    here = _script_dir()
    cands = [here, here.parent, Path.cwd()]
    for cand in cands:
        try:
            if any(cand.glob("subset_*perdim")):
                return cand.resolve()
        except OSError:
            pass
    for cand in cands:
        if (cand / "VBench-official-pkg").is_dir() or (cand / "vbench_cache").is_dir():
            return cand.resolve()
    return Path.cwd().resolve()


def _default_pkg_candidates(root):
    here = _script_dir()
    return [
        os.environ.get("VBENCH_PKG_DIR"),
        os.environ.get("VBENCH_OFFICIAL_PKG"),
        root / "VBench-official-pkg",
        here / "VBench-official-pkg",
        here.parent / "VBench-official-pkg",
        here.parent / "assets" / "VBench-official-pkg",
    ]


def _resolve_pkg(root, cli_value):
    pkg = _first_dir(*([cli_value] + _default_pkg_candidates(root)))
    if pkg is None or not (pkg / "vbench" / "__init__.py").is_file():
        # 允许只依赖 pip 安装的 vbench；调用方稍后 import 时会给出明确错误。
        return None
    return pkg


def _resolve_pylib(root, cli_value):
    here = _script_dir()
    return _first_dir(
        cli_value,
        os.environ.get("VBENCH_PYLIB"),
        root / "vbench_pylib",
        here.parent / "vbench_pylib",
    )


def _resolve_cache(root, cli_value):
    env = os.environ.get("VBENCH_CACHE_DIR")
    p = cli_value or env
    if p:
        return Path(str(p)).expanduser().resolve()
    return (root / "vbench_cache").resolve()


def _resolve_hf_home(root, cli_value):
    env = os.environ.get("VBENCH_HF_HOME") or os.environ.get("HF_HOME")
    p = cli_value or env
    if p:
        return Path(str(p)).expanduser().resolve()
    return (root / "hf_cache").resolve()


def _resolve_torch_home(cache, cli_value):
    env = os.environ.get("VBENCH_TORCH_HOME") or os.environ.get("TORCH_HOME")
    p = cli_value or env
    if p:
        return Path(str(p)).expanduser().resolve()
    return (cache / "torch_home").resolve()


def _check_weights(cache, dims):
    """只做轻量存在性提示，不阻塞 --check-env。"""
    expected = {
        "background_consistency": ["clip_model/ViT-B-32.pt"],
        "aesthetic_quality": ["clip_model/ViT-L-14.pt", "aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth"],
        "human_action": ["umt_model/l16_ptk710_ftk710_ftk400_f16_res224.pth"],
        "motion_smoothness": ["amt_model/amt-s.pth"],
        "dynamic_degree": ["raft_model/models/raft-things.pth"],
        "imaging_quality": ["pyiqa_model/musiq_spaq_ckpt-358bb6af.pth"],
        "object_class": ["grit_model/grit_b_densecap_objectdet.pth"],
        "multiple_objects": ["grit_model/grit_b_densecap_objectdet.pth"],
        "color": ["grit_model/grit_b_densecap_objectdet.pth"],
        "spatial_relationship": ["grit_model/grit_b_densecap_objectdet.pth"],
        "scene": ["caption_model/tag2text_swin_14m.pth", "bert-base-uncased-local"],
        "temporal_style": ["ViCLIP/ViClip-InternVid-10M-FLT.pth", "ViCLIP/bpe_simple_vocab_16e6.txt.gz"],
        "overall_consistency": ["ViCLIP/ViClip-InternVid-10M-FLT.pth", "ViCLIP/bpe_simple_vocab_16e6.txt.gz"],
        "appearance_style": ["clip_model/ViT-B-32.pt"],
        "subject_consistency": ["dino_model/dino_vitbase16_pretrain.pth"],
    }
    missing = []
    for dim in dims:
        for rel in expected.get(dim, []):
            if not (cache / rel).exists():
                missing.append((dim, rel))
    return missing


def _print_check_env(root, pkg, pylib, cache, hf_home, torch_home, dims):
    errors = 0
    print("[check-env] 路径配置")
    print("  root       :", root)
    print("  vbench pkg :", pkg or "<pip installed / import path>")
    print("  pylib      :", pylib or "<none>")
    print("  cache      :", cache)
    print("  hf home    :", hf_home)
    print("  torch home :", torch_home)
    print("  bert local :", os.environ.get("VBENCH_BERT_LOCAL", "<unset>"))
    print("[check-env] 权重存在性（仅提示，不下载）")
    missing = _check_weights(cache, dims)
    if missing:
        errors += len(missing)
        for dim, rel in missing:
            print(f"  MISSING {dim:24s} {rel}")
    else:
        print("  all requested dims have their primary weights")
    try:
        import torch
        print("[check-env] torch", torch.__version__, "cuda_available", torch.cuda.is_available())
    except Exception as exc:  # noqa: BLE001
        errors += 1
        print("[check-env] torch import FAILED:", repr(exc))
    try:
        import vbench  # noqa: F401
        print("[check-env] vbench ->", getattr(vbench, "__file__", "?"))
    except Exception as exc:  # noqa: BLE001
        errors += 1
        print("[check-env] vbench import FAILED:", repr(exc))
    if errors:
        print(f"[check-env] FAILED: {errors} 项需要处理")
    else:
        print("[check-env] OK")
    return errors


# ---------------------------------------------------------------------------
# 评测主体
# ---------------------------------------------------------------------------

def _broken_link_note(p):
    """给出「目标不存在」的诊断串；若是软链则附上它的指向。"""
    try:
        if os.path.islink(p):
            return "-> %s (断链/dangling)" % (os.readlink(p),)
    except OSError:
        pass
    return "(目标不存在)"


ALL_DIMS = [
    "subject_consistency", "background_consistency", "temporal_flickering",
    "motion_smoothness", "dynamic_degree", "aesthetic_quality", "imaging_quality",
    "temporal_style", "overall_consistency", "object_class", "multiple_objects",
    "color", "spatial_relationship", "appearance_style", "human_action", "scene",
]


def build_records(meta, dim, config, out_dir, video_root=None, ha_root=None):
    video_root = Path(video_root) if video_root else None
    ha_root = Path(ha_root) if ha_root else None
    ha_map = {}
    if dim == "human_action" and ha_root is not None:
        for p in ha_root.glob("*.mp4"):
            try:
                target = Path(os.path.realpath(p)).name
            except Exception:  # noqa: BLE001
                continue
            ha_map[target] = p
    records = []
    for it in meta["items"]:
        if dim not in it["dimensions"]:
            continue
        if dim == "human_action":
            vp = ha_map.get(it["video_name"])
            if vp is None and ha_root is not None:
                label = it["prompt"].lower().partition("person is ")[2].strip()
                name = f"{label}-{it['video_name']}"
                if label and Path(name).name == name:
                    candidate = ha_root / name
                    if candidate.is_file():
                        vp = candidate
            if vp is None:
                print("WARNING missing HA video for", it["video_name"], flush=True)
                continue
            # ha_map 由 glob('*.mp4') 建立，**会包含断链的软链接**；
            # 不检查目标是否存在的话，断链会被当成有效样本计入 n。
            if not os.path.exists(vp):
                print("WARNING broken HA link for", it["video_name"], vp,
                      _broken_link_note(vp), flush=True)
                continue
            rec = {"prompt_en": it["prompt"], "dimension": [dim], "video_list": [str(vp)]}
        else:
            if video_root is None:
                print("WARNING no video_root for", it["video_name"], flush=True)
                continue
            vp = video_root / it["video_name"]
            if not vp.exists():
                print("WARNING missing video", vp, _broken_link_note(vp), flush=True)
                continue
            rec = {"prompt_en": it["prompt"], "dimension": [dim], "video_list": [str(vp)]}
        aux_all = it.get("aux_info") or {}
        if dim in aux_all:
            rec["auxiliary_info"] = aux_all
        records.append(rec)
    pdir = out_dir / "prompts"
    pdir.mkdir(parents=True, exist_ok=True)
    jp = pdir / f"{config}_{dim}.json"
    jp.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(jp), len(records)


def main():
    ap = argparse.ArgumentParser(
        description="官方 VBench 0.1.5 逐维评测（可迁移路径配置版）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--root", default=str(_auto_root()),
                    help="工作区根；默认自动发现，也可用 VBENCH_ROOT")
    ap.add_argument("--per-dim", type=int,
                    default=int(os.environ.get("VBENCH_PER_DIM", "20")),
                    help="每维条数 N，用于默认 meta / subset 目录，默认 20")
    ap.add_argument("--config", required=True, help="本次配置的目录标识，例如 model-default")
    ap.add_argument("--meta", default=None,
                    help="prompt 集 JSON；默认 <root>/subset_<N>perdim/full_meta_<N>.json")
    ap.add_argument("--dim", required=True, choices=ALL_DIMS)
    ap.add_argument("--out-dir", default=None,
                    help="输出根目录；默认 <root>/subset_<N>perdim/official_vbench")
    ap.add_argument("--device", default=os.environ.get("VBENCH_DEVICE", "cuda:0"))
    ap.add_argument("--video-root", default=None,
                    help="覆盖该 config 的视频目录")
    ap.add_argument("--ha-root", default=None,
                    help="覆盖 human_action 的 ha_view 目录")
    ap.add_argument("--vbench-pkg", default=None,
                    help="含 vbench/__init__.py 的官方包目录；默认自动发现")
    ap.add_argument("--pylib", default=None,
                    help="vendored 依赖层目录；默认 <root>/vbench_pylib（可选）")
    ap.add_argument("--cache-dir", default=None,
                    help="权重缓存根；默认 <root>/vbench_cache，也可用 VBENCH_CACHE_DIR")
    ap.add_argument("--hf-home", default=None,
                    help="HuggingFace 缓存；默认 <root>/hf_cache，也可用 VBENCH_HF_HOME")
    ap.add_argument("--torch-home", default=None,
                    help="torch.hub 缓存；默认 <cache>/torch_home")
    ap.add_argument("--check-env", action="store_true",
                    help="只检查路径/依赖/权重是否存在，不执行评测")
    ap.add_argument("--dry-run", action="store_true",
                    help="只构建 prompt JSON 并报告匹配条数，不加载模型")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-empty", action="store_true",
                    help="匹配到 0 条视频时也继续（默认报错退出）")
    args = ap.parse_args()
    if not re.fullmatch(r"[\w-][\w.-]*", args.config) or args.config.endswith("."):
        ap.error("--config 应为单个目录名，可使用文字、数字、点、下划线或连字符")

    root = Path(args.root).expanduser().resolve()
    per_dim = int(args.per_dim)
    if per_dim < 1:
        raise SystemExit("[ERROR] --per-dim 必须 >= 1")

    pkg = _resolve_pkg(root, args.vbench_pkg)
    pylib = _resolve_pylib(root, args.pylib)
    cache = _resolve_cache(root, args.cache_dir)
    hf_home = _resolve_hf_home(root, args.hf_home)
    torch_home = _resolve_torch_home(cache, args.torch_home)

    # 所有运行期路径都通过环境变量交给官方包；调用方无需改官方源码。
    os.environ["VBENCH_CACHE_DIR"] = str(cache)
    os.environ.setdefault("TORCH_HOME", str(torch_home))
    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(hf_home))
    os.environ.setdefault("HF_HUB_CACHE", str(hf_home / "hub"))
    os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
    os.environ.setdefault("MPLCONFIGDIR",
                          os.environ.get("VBENCH_MPLCONFIGDIR")
                          or str(Path(tempfile.gettempdir()) / "vbench_mplconfig"))
    bert_local = Path(
        os.environ.get("VBENCH_BERT_LOCAL")
        or cache / "bert-base-uncased-local"
    ).expanduser()
    if bert_local.is_dir():
        os.environ.setdefault("VBENCH_BERT_LOCAL", str(bert_local.resolve()))

    # 先放依赖层，再放官方包；官方包必须优先于任何 pip 安装的 vbench。
    if pylib is not None:
        sys.path.insert(0, str(pylib))
    if pkg is not None:
        sys.path.insert(0, str(pkg))

    if pkg is None and importlib.util.find_spec("vbench") is None:
        raise SystemExit(
            "[ERROR] 找不到 vbench 包。\n"
            "  请先运行 scripts/setup_env.sh 安装依赖，或把官方包放到 "
            "<root>/VBench-official-pkg，\n"
            "  也可以用 --vbench-pkg / VBENCH_PKG_DIR 指定路径。"
        )

    subset_name = f"subset_{per_dim}perdim"
    subset_default = root / subset_name
    default_meta = subset_default / "samples_meta.json"
    if not default_meta.exists():
        default_meta = subset_default / f"full_meta_{per_dim}.json"
    meta_path = Path(args.meta).expanduser().resolve() if args.meta else default_meta.resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (subset_default / "official_vbench").resolve()

    # config -> 默认目录映射。steps* 跟着 --per-dim 走；cfg20/full944 保留旧布局兼容。
    video_roots = {
        "cfg20": root / "round3_full_vbench" / "videos" / "full_generated",
        "steps20": subset_default / "videos_steps20",
        "full944": root / "round3_full_vbench" / "videos" / "full_generated",
        "steps35": subset_default / "videos_steps35",
        "steps50": subset_default / "videos_steps50",
    }
    ha_roots = {
        "cfg20": subset_default / "ha_view" / "cfg20",
        "steps20": subset_default / "ha_view" / "steps20",
        "full944": root / "round3_full_vbench" / "ha_view_full",
        "steps35": subset_default / "ha_view" / "steps35",
        "steps50": subset_default / "ha_view" / "steps50",
    }
    video_root = Path(args.video_root).expanduser().resolve() if args.video_root else video_roots.get(args.config, subset_default / f"videos_{args.config}")
    ha_root = Path(args.ha_root).expanduser().resolve() if args.ha_root else ha_roots.get(args.config, subset_default / "ha_view" / args.config)

    if args.check_env:
        return 1 if _print_check_env(root, pkg, pylib, cache, hf_home, torch_home, [args.dim]) else 0

    if not meta_path.is_file():
        raise SystemExit(
            f"[ERROR] 找不到 prompt 集: {meta_path}\n"
            f"  第一次使用可运行: bash {root}/deploy.sh {root} {per_dim}"
        )

    if not args.dry_run:
        # 只有真正评测才需要 torch / vbench；dry-run 保持可在裸环境做路径检查。
        try:
            import torch  # noqa: F401
            from vbench.utils import init_submodules  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(
                f"[ERROR] 无法加载评测依赖: {exc!r}\n"
                f"  请先运行: bash {root}/setup_env.sh --root {root}\n"
                f"  并确认 VBENCH_PYTHON / --pylib / --vbench-pkg 指向正确。"
            )
    else:
        torch = None
        init_submodules = None

    (out_dir / args.config).mkdir(parents=True, exist_ok=True)
    result_path = out_dir / args.config / f"{args.dim}_result.json"
    if result_path.exists() and not args.force:
        print("[skip]", result_path, flush=True)
        return 0

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    jp, n = build_records(meta, args.dim, args.config, out_dir / args.config,
                          video_root=video_root, ha_root=ha_root)
    print(f"[{args.config}] {args.dim}: {n} videos "
          f"(meta={meta_path}, video_root={video_root}, ha_root={ha_root})", flush=True)
    if n == 0 and not args.allow_empty:
        raise SystemExit("[ERROR] 匹配到 0 条视频；检查 --meta / --video-root / --ha-root 是否正确。"
                         "确实要允许空集请加 --allow-empty。")
    if args.dry_run:
        print("[dry-run] prompt JSON:", jp, flush=True)
        return 0

    t0 = time.time()
    try:
        submodules = init_submodules([args.dim], local=True, read_frame=False)
        mod = __import__(f"vbench.{args.dim}", fromlist=[f"compute_{args.dim}"])
        fn = getattr(mod, f"compute_{args.dim}")
        device = torch.device(args.device)
        score, vres = fn(jp, device, submodules[args.dim])
        vis = []
        for r in vres:
            s = r.get("video_results")
            if isinstance(s, bool):
                s = 1.0 if s else 0.0
            vis.append({"video_path": r.get("video_path"), "score": s})
        result = {
            "metric": args.dim,
            "dimension": args.dim,
            "config": args.config,
            "average_score": float(score),
            "n": len(vis),
            "video_scores": vis,
            "elapsed_s": round(time.time() - t0, 2),
            "device": args.device,
            "meta_file": str(meta_path),
            "video_root": str(video_root),
            "prompt_json": jp,
            "runtime_paths": {
                "root": str(root),
                "vbench_pkg": str(pkg) if pkg else "pip-installed",
                "pylib": str(pylib) if pylib else None,
                "cache_dir": str(cache),
                "hf_home": str(hf_home),
                "torch_home": str(torch_home),
            },
        }
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"config": args.config, "dim": args.dim,
                          "score": result["average_score"], "n": result["n"],
                          "elapsed_s": result["elapsed_s"]}, ensure_ascii=False), flush=True)
        print("saved", result_path, flush=True)
    except Exception:
        traceback.print_exc()
        err = {"dimension": args.dim, "config": args.config, "error": traceback.format_exc()}
        result_path.write_text(json.dumps(err, ensure_ascii=False, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    sys.exit(main())
