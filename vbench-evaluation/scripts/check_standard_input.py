"""Check the five named samples per prompt that evaluate.py will look up."""
import argparse
import json
from pathlib import Path


def check(metadata, dimension, directory):
    rows = json.loads(metadata.read_text(encoding="utf-8"))
    prompts = {row["prompt_en"] for row in rows if dimension in row["dimension"]}
    if not prompts:
        raise ValueError(f"unknown or empty dimension: {dimension}")
    entries = list(directory.iterdir())
    suffixes = {p.suffix for p in entries}
    if len(suffixes) != 1 or not suffixes <= {".mp4", ".gif"}:
        raise ValueError("standard input must contain only MP4s or only GIFs")
    suffix = suffixes.pop()
    expected = {f"{prompt}-{i}{suffix}" for prompt in prompts for i in range(5)}
    available = {p.name for p in entries if p.is_file() and p.stat().st_size}
    missing = sorted(expected - available)
    print(f"{dimension}: {len(expected) - len(missing)}/{len(expected)} samples")
    if missing:
        raise ValueError(f"{len(missing)} missing or empty; first: {missing[:3]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--dimension", required=True)
    parser.add_argument("--videos", type=Path, required=True)
    args = parser.parse_args()
    try:
        check(args.meta, args.dimension, args.videos)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
