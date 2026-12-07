#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Portable thin launcher for VBench-2.0 dimension evaluation.

Paths may be supplied explicitly or through the environment:
  VBENCH2_ROOT       work root (contains vbench2_repo/, vbench2_env/, vbench2_cache/)
  VBENCH2_REPO       VBench-2.0 source dir
  VBENCH2_VENV       venv dir
  VBENCH2_PYTHON     python executable
  VBENCH2_CACHE_DIR  weight cache
  VBENCH2_GPUS       CUDA_VISIBLE_DEVICES
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _auto_root():
    env = os.environ.get("VBENCH2_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    for cand in (HERE, HERE.parent, Path.cwd()):
        try:
            if (cand / "vbench2_repo").is_dir() or (cand / "vbench2_env").is_dir() or (cand / "vbench2_eval").is_dir():
                return cand.resolve()
        except OSError:
            pass
    return Path.cwd().resolve()


ROOT = _auto_root()
REPO = Path(os.environ.get("VBENCH2_REPO") or (ROOT / "vbench2_repo" / "VBench-2.0"))
VENV = Path(os.environ.get("VBENCH2_VENV") or (ROOT / "vbench2_env"))
CACHE = Path(os.environ.get("VBENCH2_CACHE_DIR") or (ROOT / "vbench2_cache"))
FULL_META = REPO / "vbench2" / "VBench2_full_info.json"

ALL_DIMS = [
    "Human_Anatomy", "Human_Identity", "Human_Clothes", "Diversity", "Composition",
    "Dynamic_Spatial_Relationship", "Dynamic_Attribute", "Motion_Order_Understanding",
    "Human_Interaction", "Complex_Landscape", "Complex_Plot", "Camera_Motion",
    "Motion_Rationality", "Instance_Preservation", "Mechanics", "Thermotics",
    "Material", "Multi-View_Consistency",
]
DUAL_MODEL_DIMS = {"Complex_Landscape", "Complex_Plot", "Human_Interaction", "Motion_Order_Understanding"}
LLAVA_DIMS = {
    "Human_Clothes", "Composition", "Dynamic_Spatial_Relationship", "Dynamic_Attribute",
    "Motion_Rationality", "Mechanics", "Thermotics", "Material",
} | DUAL_MODEL_DIMS

CANON = {
    "human_anatomy": "Human_Anatomy", "human_identity": "Human_Identity",
    "human_clothes": "Human_Clothes", "diversity": "Diversity", "composition": "Composition",
    "dynamic_spatial_relationship": "Dynamic_Spatial_Relationship",
    "dynamic_attribute": "Dynamic_Attribute",
    "motion_order_understanding": "Motion_Order_Understanding",
    "human_interaction": "Human_Interaction", "complex_landscape": "Complex_Landscape",
    "complex_plot": "Complex_Plot", "camera_motion": "Camera_Motion",
    "motion_rationality": "Motion_Rationality", "instance_preservation": "Instance_Preservation",
    "mechanics": "Mechanics", "thermotics": "Thermotics", "material": "Material",
    "multi_view_consistency": "Multi-View_Consistency",
}


def canonical(name):
    n = name.strip()
    if n.lower() == "all":
        return list(ALL_DIMS)
    if n in ALL_DIMS:
        return [n]
    key = n.lower().replace("-", "_")
    if key in CANON:
        return [CANON[key]]
    raise SystemExit(f"[run_vbench2_dim] unknown dimension: {name!r}. Known: {sorted(CANON)} or 'all'")


def main():
    ap = argparse.ArgumentParser(
        description="VBench-2.0 thin launcher（可迁移路径配置版）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--root", default=str(ROOT), help="工作区根；默认 VBENCH2_ROOT / 自动发现")
    ap.add_argument("--repo", default=None, help="VBench-2.0 源码目录；默认 <root>/vbench2_repo/VBench-2.0")
    ap.add_argument("--venv", default=None, help="venv 目录；默认 <root>/vbench2_env")
    ap.add_argument("--python", default=None, help="评测解释器；默认 <venv>/bin/python 或 VBENCH2_PYTHON")
    ap.add_argument("--cache-dir", default=None, help="权重缓存；默认 <root>/vbench2_cache")
    ap.add_argument("--dim", "--dimension", dest="dim", action="append", required=True,
                    help="dimension name; repeatable, or 'all'")
    ap.add_argument("--videos-path", required=True)
    ap.add_argument("--output-path", required=True)
    ap.add_argument("--meta", default=None,
                    help="filtered full_info json; 默认使用该评分源码的全量元数据")
    ap.add_argument("--mode", default="vbench_standard",
                    choices=["custom_input", "vbench_standard"])
    ap.add_argument("--gpus", default=os.environ.get("VBENCH2_GPUS"),
                    help="CUDA_VISIBLE_DEVICES, e.g. '0' or '0,1'")
    ap.add_argument("--model", help="generation model name for the custom-input PDF")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--category", default="")
    ap.add_argument("--imaging-quality-preprocessing-mode", default="longer")
    ap.add_argument("--read-frame", default=None)
    ap.add_argument("--no-local-ckpt", action="store_true")
    ap.add_argument("--check-env", action="store_true", help="只打印解析路径并检查关键文件")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    repo = Path(args.repo).expanduser().resolve() if args.repo else Path(os.environ.get("VBENCH2_REPO") or (root / "vbench2_repo" / "VBench-2.0"))
    venv = Path(args.venv).expanduser().resolve() if args.venv else Path(os.environ.get("VBENCH2_VENV") or (root / "vbench2_env"))
    cache = Path(args.cache_dir).expanduser().resolve() if args.cache_dir else Path(os.environ.get("VBENCH2_CACHE_DIR") or (root / "vbench2_cache"))
    python_arg = args.python or os.environ.get("VBENCH2_PYTHON") or next((str(exe) for exe in (venv / "Scripts" / "python.exe", venv / "bin" / "python") if exe.is_file()), sys.executable)
    python = shutil.which(str(Path(python_arg).expanduser())) or str(Path(python_arg).expanduser())

    repo, venv, cache = (p.expanduser().resolve() for p in (repo, venv, cache))
    python = os.path.abspath(python) if os.path.isfile(python) else python
    dims = []
    for d in args.dim:
        dims.extend(canonical(d))
    seen = set()
    dims = [d for d in dims if not (d in seen or seen.add(d))]

    meta = Path(args.meta).expanduser() if args.meta else repo / "vbench2" / "VBench2_full_info.json"


    if args.mode == "custom_input":
        supported = {"Human_Anatomy", "Human_Identity", "Human_Clothes", "Diversity", "Multi-View_Consistency"}
        if len(dims) != 1 or dims[0] not in supported:
            ap.error("custom_input requires one supported custom dimension")
    if args.check_env:
        ok = True
        print("[check-env] root :", root)
        print("[check-env] repo :", repo, "exists", (repo / "evaluate.py").is_file())
        if not (repo / "evaluate.py").is_file():
            ok = False
        py_ok = bool(shutil.which(str(python)) or os.path.isfile(str(python)))
        print("[check-env] venv :", venv, "python", python, "resolved", py_ok)
        if not py_ok:
            ok = False
        print("[check-env] cache:", cache, "exists", cache.is_dir())
        print("[check-env] meta :", meta, "exists", meta.is_file())
        if not meta.is_file():
            ok = False
        paths = [repo / "vbench2"]
        if LLAVA_DIMS.intersection(dims):
            paths.append(cache / "lmms-lab" / "LLaVA-Video-7B-Qwen2")
        if DUAL_MODEL_DIMS.intersection(dims):
            paths.append(cache / "Qwen" / "Qwen2.5-7B-Instruct")
        for p in paths:
            exists = p.exists()
            print("[check-env]", "OK" if exists else "MISSING", p)
            if not exists:
                ok = False
        print("[check-env]", "OK" if ok else "FAILED")
        return 0 if ok else 1

    if not (repo / "evaluate.py").is_file():
        raise SystemExit(f"[run_vbench2_dim] 找不到源码 {repo}/evaluate.py，请设置 --repo")
    if not (shutil.which(str(python)) or os.path.isfile(str(python))):
        raise SystemExit(f"[run_vbench2_dim] 找不到解释器 {python}，请设置 --python")

    env = dict(os.environ)
    path_parts = [
        str(repo),
        str(venv / "pylibs"),
        str(repo / "vbench2" / "third_party"),
        str(repo / "vbench2" / "third_party" / "LLaVA_NeXT"),
        str(repo / "vbench2" / "third_party" / "Instance_detector"),
        str(repo / "vbench2" / "third_party" / "YOLO-World"),
    ]
    old = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(path_parts + ([old] if old else []))
    env["VBENCH2_ROOT"] = str(root)
    env["VBENCH2_REPO"] = str(repo)
    env["VBENCH2_CACHE_DIR"] = str(cache)
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env.setdefault("MPLCONFIGDIR", str(root / "vbench2_env_logs" / "mplconfig"))
    env.setdefault("MODELSCOPE_CACHE", str(cache / "modelscope"))
    env.setdefault("HF_HUB_CACHE", str(cache / "hub"))
    env.setdefault("HF_HOME", str(cache))
    env.setdefault("TORCH_HOME", str(cache / "torch_hub"))
    env.setdefault("VBENCH2_SIGLIP_PATH", str(venv / "siglip_so400m_patch14_384"))
    env.setdefault("VBENCH2_CLIP_PATH", str(cache / "openai" / "clip-vit-base-patch32"))
    if args.gpus:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpus)

    cmd = [
        str(python), str(HERE / "score_windows.py"),
        "--videos_path", os.path.abspath(args.videos_path),
        "--output_path", os.path.abspath(args.output_path),
        "--dimension", *dims,
        "--full_json_dir", str(meta.resolve()),
        "--mode", args.mode,
        "--imaging_quality_preprocessing_mode", args.imaging_quality_preprocessing_mode,
    ]
    if not args.no_local_ckpt:
        cmd += ["--load_ckpt_from_local", "True"]
    if args.read_frame is not None:
        cmd += ["--read_frame", str(args.read_frame)]
    if args.prompt is not None:
        cmd += ["--prompt", args.prompt]
    if args.prompt_file is not None:
        cmd += ["--prompt_file", str(Path(args.prompt_file).resolve())]
    if args.category:
        cmd += ["--category", args.category]

    print(f"[run_vbench2_dim] root={root}")
    print(f"[run_vbench2_dim] repo={repo}")
    print(f"[run_vbench2_dim] python={python}")
    print(f"[run_vbench2_dim] dims={dims}")
    print(f"[run_vbench2_dim] meta={meta}")
    print(f"[run_vbench2_dim] VBENCH2_CACHE_DIR={cache}")
    print(f"[run_vbench2_dim] CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '<all>')}")
    print("[run_vbench2_dim] cmd=" + " ".join(cmd))
    if args.dry_run:
        return 0
    if not meta.is_file() or not Path(args.videos_path).is_dir():
        raise SystemExit("Missing metadata or input video directory")
    os.makedirs(args.output_path, exist_ok=True)
    output_folder = Path(args.output_path).resolve()
    status = subprocess.call(cmd, env=env, cwd=repo)
    if status == 0 and args.mode == "custom_input":
        from finish_report import native_pdf
        native_pdf(output_folder / "VBench2_report.pdf",output_folder,args.model)
    return status


if __name__ == "__main__":
    sys.exit(main())
