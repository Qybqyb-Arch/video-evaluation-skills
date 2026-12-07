"""Plan unique image-prompt-index samples for VBench-I2V."""
import argparse
from itertools import islice
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

FAMILIES = ("i2v_subject", "i2v_background", "camera_motion")
DIMS = (*FAMILIES, "subject_consistency", "background_consistency", "aesthetic_quality",
        "imaging_quality", "temporal_flickering", "motion_smoothness", "dynamic_degree")
ASSET = Path(__file__).resolve().parents[1] / "assets" / "VBench-I2V_full_info.json"


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def load(path):
    return json.loads(read(path))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as f:
        tmp = Path(f.name)
        f.write(content + "\n")
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def round_robin(groups):
    for i in range(max(map(len, groups), default=0)):
        for group in groups:
            if i < len(group):
                yield group[i]


def build(meta, dims, mode, number, copies, ratio, seed):
    groups = [[(i, r) for i, r in enumerate(meta) if family in r["dimension"]] for family in FAMILIES]
    picked = {}
    def add(i, index, dim):
        picked.setdefault((i, index), []).append(dim)
    for dim in dims:
        pools = [[(i, r) for i, r in group if dim in r["dimension"]] for group in groups]
        if mode == "family":
            for group in pools:
                if group and len(group) < number:
                    raise ValueError(f"{dim}: requested {number} pairs from a family containing {len(group)}")
            pools = [p[:number] for p in pools]
        pairs = round_robin(pools)
        if mode == "prompts":
            chosen = list(islice(pairs, number))
            if len(chosen) < number:
                print(f"{dim}: requested {number} pairs, available {len(chosen)}")
            pairs = chosen
        n = 0
        for i, _ in pairs:
            for k in range(copies):
                if mode == "exact" and n >= number:
                    break
                add(i, k, dim)
                n += 1
            if mode == "exact" and n == number:
                break
        if not n or (mode == "exact" and n != number):
            raise ValueError(f"{dim}: insufficient metadata for requested samples")
    tasks = []
    names = set()
    for (i, k), selected in sorted(picked.items()):
        r = meta[i]
        name = f"{r['prompt_en']}-{k}.mp4"
        for part in (name, r["image_name"]):
            if not part or part in (".", "..") or re.search(r'[<>:"/\\|?*\x00-\x1f]', part):
                raise ValueError(f"Unsupported file name in metadata: {part!r}")
        if name.casefold() in names:
            raise ValueError(f"Ambiguous official video name: {name}")
        names.add(name.casefold())
        tasks.append({"prompt": r["prompt_en"], "image_name": r["image_name"], "output_name": name,
                      "index": k, "seed": seed + i * copies + k, "dimensions": selected})
    return {"benchmark":"VBench-I2V", "mode":mode, "sample_limit":number, "ratio":ratio,
            "videos_per_pair":copies, "dimensions":dims, "metadata_digest":digest(meta), "tasks":tasks}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", "--work", type=Path, default=Path(os.getenv("VBENCH_I2V_ROOT", ".")))
    ap.add_argument("--meta", type=Path, default=ASSET)
    select = ap.add_mutually_exclusive_group()
    select.add_argument("--full", action="store_true")
    select.add_argument("--per-dim", "--prompts-per-dimension", type=int, help="distinct pairs per dimension (default 8)")
    select.add_argument("--pairs-per-family", type=int, help="pairs per contributing family (default 8)")
    select.add_argument("--videos-per-dimension", type=int, help="exact number of videos scored for each dimension")
    ap.add_argument("--videos-per-pair", "--videos-per-prompt", type=int, default=5)
    ap.add_argument("--dimensions", choices=DIMS, nargs="+")
    ap.add_argument("--ratio", default="1-1")
    ap.add_argument("--seed-base", type=int, default=1101)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    mode = ("full" if a.full else "exact" if a.videos_per_dimension is not None
            else "family" if a.pairs_per_family is not None else "prompts")
    number = {"exact": a.videos_per_dimension, "family": a.pairs_per_family,
              "prompts": 8 if a.per_dim is None else a.per_dim, "full": None}[mode]
    if (number is not None and number < 1) or a.videos_per_pair < 1 or not re.fullmatch(r"[1-9]\d*-[1-9]\d*", a.ratio):
        ap.error("Use positive sample counts and a width-height ratio")
    try:
        plan = build(load(a.meta), list(dict.fromkeys(a.dimensions or DIMS)), mode, number, a.videos_per_pair, a.ratio, a.seed_base)
    except ValueError as exc:
        ap.error(str(exc))
    tasks = plan["tasks"]
    print(f"{len(set(t['prompt'] for t in tasks))} pairs, {len(tasks)} unique videos, ratio {a.ratio}")
    for dim in plan["dimensions"]:
        rows = [t for t in tasks if dim in t["dimensions"]]
        print(f"{dim}: {len({t['prompt'] for t in rows})} pairs, {len(rows)} videos")
    if not a.dry_run:
        path = a.out or a.root / "tasks_i2v.json"
        if path.exists() and load(path) != plan:
            ap.error(f"Different plan already exists: {path}. Choose a new run directory.")
        save(path, plan)
        print(path.resolve())


if __name__ == "__main__":
    main()
