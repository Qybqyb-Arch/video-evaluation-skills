"""Run an official VBench-I2V dimension using explicit image/video pairs."""
import argparse
import importlib
import math
import os
from pathlib import Path
import sys

from check_inputs import verify_images, videos_for
from make_tasks import DIMS, FAMILIES, digest, load, save


def clean(value):
    if isinstance(value, dict):
        return {key: clean(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def leaf(path):
    return str(path).replace("\\", "/").rsplit("/", 1)[-1]


def audit(dim, raw, tasks):
    if not isinstance(raw, list) or len(raw) != (3 if dim == "camera_motion" else 2):
        raise ValueError(f"{dim}: unexpected upstream result schema")
    if not isinstance(raw[0], (int, float)) or not math.isfinite(raw[0]):
        raise ValueError(f"{dim}: invalid overall score")
    expected = {t["output_name"]: t["image_name"] for t in tasks}
    seen = set()
    for row in raw[-1]:
        name = leaf(row["video_path"])
        if name not in expected or name in seen:
            raise ValueError(f"{dim}: unexpected or duplicate video: {name}")
        if dim in ("i2v_subject", "i2v_background") and leaf(row["image_path"]) != expected[name]:
            raise ValueError(f"{dim}: reference image mismatch for {name}")
        score = row["video_results"]
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError(f"{dim}: invalid score for {name}")
        seen.add(name)
    if set(expected) != seen:
        raise ValueError(f"{dim}: received {len(seen)} of {len(expected)} planned results")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "tasks", "videos-path", "results-root", "reference"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--image-root", type=Path, help="existing reference images; defaults to the official cache")
    ap.add_argument("--dimension", choices=DIMS, required=True)
    ap.add_argument("--device", default="cuda", help="device accepted by the official scorer")
    ap.add_argument("--cache-dir", type=Path)
    ap.add_argument("--local", action="store_true", help="request the upstream local-weights mode")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    repo = a.repo.resolve()
    if not (repo / "vbench2_beta_i2v" / "utils.py").is_file():
        ap.error(f"VBench-I2V source missing in {repo}")
    plan, dim = load(a.tasks), a.dimension
    tasks = [t for t in plan["tasks"] if dim in t["dimensions"]]
    if not tasks:
        ap.error(f"No planned videos for {dim}")
    images, _ = verify_images(tasks, a.image_root, load(a.reference), plan)
    videos = videos_for(tasks, a.videos_path)
    groups = {}
    for t in tasks:
        key = (t["prompt"], t["image_name"])
        row = groups.setdefault(key, {"prompt_en": t["prompt"], "dimension": [dim],
                                      "custom_image_path": str(images[t["image_name"]]), "video_list": []})
        row["video_list"].append(str(videos[t["output_name"]]))
    result_dir = a.results_root.resolve() / dim
    info = result_dir / "inputs.json"
    print(f"{dim}: {len(groups)} pairs, {len(tasks)} videos, device {a.device}")
    if a.dry_run:
        return
    if a.cache_dir:
        os.environ["VBENCH_CACHE_DIR"] = str(a.cache_dir.resolve())
    if (result_dir / "results.json").exists():
        ap.error(f"Result already exists: {result_dir}. Aggregate it or use a fresh results root.")
    save(info, list(groups.values()))
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    import torch
    from vbench2_beta_i2v.utils import init_submodules
    modules = init_submodules([dim], local=a.local, read_frame=False, resolution=plan["ratio"])
    package = "vbench2_beta_i2v" if dim in FAMILIES else "vbench"
    compute = getattr(importlib.import_module(f"{package}.{dim}"), f"compute_{dim}")
    raw = clean(compute(str(info), torch.device(a.device), modules[dim], imaging_quality_preprocessing_mode="longer"))
    audit(dim, raw, tasks)
    if dim == "camera_motion":
        raw[1] = {k: v if math.isfinite(v) else None for k, v in raw[1].items()}
    save(result_dir / "results.json", {"plan_digest": digest(plan), dim: raw})


if __name__ == "__main__":
    main()
