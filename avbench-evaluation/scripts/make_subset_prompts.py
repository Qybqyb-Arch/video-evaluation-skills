"""Prepare a portable AVGen-Bench prompt set and generation manifest."""
import argparse
import json
import os
import re
import tempfile
from itertools import zip_longest, islice
from pathlib import Path


ASSETS = Path(__file__).resolve().parents[1] / "assets" / "prompts"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        except Exception:
            f.close()
            temp.unlink()
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def safe_filename(content):
    name = re.sub(r'[/\\:*?"<>|\n\r\t]', "_", content.strip())
    return (re.sub(r"\s+", " ", name).strip() or "untitled")[:180].rstrip()


def rounds(plan):
    """Yield scoring roots preserving the original category/title layout."""
    grouped = {}
    for task in plan["tasks"]:
        folder, rel = task["video"].split("/", 1)
        grouped.setdefault(folder, []).append({**task, "video": rel})
    return [(folder, {**plan, "tasks": rows, "count": len(rows), "round_layout": False})
            for folder, rows in grouped.items()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default=os.getenv("AVBENCH_WORK", "."))
    ap.add_argument("--src-dir", type=Path, default=ASSETS)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--per-category", type=int, default=os.getenv("AVBENCH_PER_CATEGORY", "0"))
    ap.add_argument("--videos-per-prompt", type=int, default=5)
    ap.add_argument("--base-seed", type=int, default=1101)
    ap.add_argument("--prompts-per-metric", "--per-dim", type=int, help="distinct prompts shared by each scoring metric")
    ap.add_argument("--categories", nargs="+")
    args = ap.parse_args()
    if args.videos_per_prompt < 1 or (args.prompts_per_metric is not None and args.prompts_per_metric < 1):
        ap.error("Prompt and repetition counts must be positive")
    if args.per_category and args.prompts_per_metric:
        ap.error("Choose per-category or per-metric prompt selection")
    if args.per_category < 0:
        ap.error("--per-category must be nonnegative")
    work = Path(args.work).resolve()
    name = f"prompts_subset{args.per_category}" if args.per_category else "prompts"
    out = (args.out_dir or work / name).resolve()
    manifest = work / "plan.json"
    source = {p.stem: p for p in args.src_dir.glob("*.json")}
    categories = sorted(set(args.categories or source))
    if not categories or set(categories) - source.keys():
        ap.error("Missing source prompt categories")
    docs, tasks, seen = {}, [], set()
    pools = {}
    for cat in categories:
        rows = read(source[cat])
        if isinstance(rows, dict):
            rows = rows["items"]
        if not isinstance(rows, list) or not rows:
            ap.error(f"Empty or malformed prompt set: {cat}")
        rows = rows[:args.per_category or None]
        pools[cat] = rows
    if args.prompts_per_metric:
        ordered = (pair for group in zip_longest(*([(cat, row) for row in rows] for cat, rows in pools.items()))
                   for pair in group if pair is not None)
        selected = list(islice(ordered, args.prompts_per_metric))
        pools = {cat: [r for c, r in selected if c == cat] for cat in categories}
    for cat, rows in pools.items():
        if not rows:
            continue
        docs[out / f"{cat}.json"] = rows
        for row in rows:
            content, prompt = row["content"], row["prompt"]
            if not content.strip() or not prompt.strip():
                ap.error(f"Missing content or prompt in {cat}")
            path = f"{cat}/{safe_filename(content)}.mp4"
            if path.casefold() in seen:
                ap.error(f"Filename collision: {path}")
            seen.add(path.casefold())
            for k in range(args.videos_per_prompt):
                dest = f"sample-{k}/{path}" if args.videos_per_prompt > 1 else path
                tasks.append({"category": cat, "content": content, "prompt": prompt, "video": dest,
                              "sample_index": k, "seed": args.base_seed + len(tasks)})
    if out == work or set(out.glob("*.json")) - docs.keys():
        ap.error("Choose a separate prompt directory without unrelated JSON")
    if args.src_dir.resolve() == out and (args.per_category or args.categories):
        ap.error("Select a separate destination for the subset")
    plan = {"benchmark": "AVGen-Bench", "per_category": args.per_category, "categories": categories,
            "count": len(tasks), "tasks": tasks, "videos_per_prompt": args.videos_per_prompt,
            "prompts_per_metric": args.prompts_per_metric, "prompt_count": len(seen),
            "round_layout": args.videos_per_prompt > 1}
    if plan["round_layout"]:
        for folder, subplan in rounds(plan):
            docs[work / folder / "plan.json"] = subplan
    docs[manifest] = plan
    for path, data in docs.items():
        if path.exists() and read(path) != data:
            ap.error(f"Existing data differs at {path}. Choose a fresh run directory.")
    for path, data in docs.items():
        if not path.exists():
            write_json(path, data)
    print(f"{len(tasks)} videos, {len(categories)} categories; {out}; {manifest}")
    for cat in categories:
        print(cat, len(pools[cat]), "prompts")


if __name__ == "__main__":
    main()
