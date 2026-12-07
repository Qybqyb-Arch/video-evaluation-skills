"""Audit official VBench-2.0 standard results against the selected prompt metadata."""
import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

from make_tasks import atomic_json, load_json

GROUPS = {
    "Creativity": ["Composition", "Diversity"],
    "Commonsense": ["Instance_Preservation", "Motion_Rationality"],
    "Controllability": ["Camera_Motion", "Complex_Landscape", "Complex_Plot", "Dynamic_Attribute",
                        "Dynamic_Spatial_Relationship", "Human_Interaction", "Motion_Order_Understanding"],
    "Human Fidelity": ["Human_Anatomy", "Human_Clothes", "Human_Identity"],
    "Physics": ["Material", "Mechanics", "Multi-View_Consistency", "Thermotics"],
}


def planned_groups(meta):
    groups = {}
    for row in meta:
        dim, = row["dimension"]
        prompt = row["prompt_en"]
        names = [f"{prompt[:180]}-{i}.mp4" for i in range(row.get("samples_per_prompt", 20 if dim == "Diversity" else 3))]
        prompts = groups.setdefault(dim, {})
        if prompt in prompts:
            raise ValueError(f"Duplicate prompt in {dim}: {prompt}")
        prompts[prompt] = names
    if not groups:
        raise ValueError("Empty metadata")
    return groups


def basename(path):
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def audit(directory, dim, prompts):
    expected = [n for names in prompts.values() for n in names]
    result = {"status": "missing", "expect": len(expected), "n_videos": 0, "n_valid": 0,
              "n_invalid": 0, "unit": "prompt" if dim == "Diversity" else "video",
              "score": None, "raw_result_path": None, "error": None}
    if dim == "Diversity" and any(len(names) < 2 for names in prompts.values()):
        result.update(status="incomplete", error="Diversity needs at least 2 samples for each prompt")
        return result
    files = list(directory.glob("*_eval_results.json"))
    if not files:
        result["error"] = "No official result file"
        return result
    path = max(files, key=lambda p: (p.stat().st_mtime_ns, p.name))
    result["raw_result_path"] = str(path.resolve())
    try:
        score, rows = load_json(path)[dim]
        if not isinstance(rows, list):
            raise ValueError("Expected official per-sample rows")
        names = [basename(r["video_path"]) for r in rows]
        values = [r["video_results"] for r in rows]
        if any(not isinstance(n, (int, float)) or not math.isfinite(n) for n in values):
            raise ValueError("Invalid numeric sample result")
        result["n_invalid"] = values.count(-1)
        result["n_valid"] = len(values) - result["n_invalid"]
        if dim == "Diversity":
            sidecar = path.with_name(path.name.replace("_eval_results.json", "_full_info.json"))
            observed = {}
            for row in load_json(sidecar):
                prompt = row["prompt_en"]
                if prompt in observed or row["dimension"] != [dim]:
                    raise ValueError("Repeated prompt or wrong dimension in Diversity inputs")
                observed[prompt] = [basename(n) for n in row["video_list"]]
            result["n_videos"] = sum(map(len, observed.values()))
            if observed != prompts:
                raise ValueError("Diversity input groups differ from planned videos")
            expected = [ns[0] for ns in prompts.values()]
        else:
            result["n_videos"] = len(names)
        if Counter(names) != Counter(expected):
            raise ValueError("Returned samples differ from the planned file names or counts")
        if not isinstance(score, (int, float)) or not math.isfinite(score) or score == -1:
            raise ValueError("Missing or invalid official dimension score")
        result["score"] = score
        if not result["n_valid"]:
            raise ValueError("All returned samples are invalid")
        result["status"] = "ok"
    except (ValueError, KeyError, OSError, TypeError, AttributeError) as exc:
        result.update(status="incomplete", error=str(exc))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.environ.get("VBENCH2_ROOT", "."))
    ap.add_argument("--scope")
    ap.add_argument("--per-dim", type=int)
    ap.add_argument("--results-root")
    ap.add_argument("--meta")
    ap.add_argument("--out")
    ap.add_argument("--status-out")
    ap.add_argument("--source-commit")
    ap.add_argument("--unavailable", nargs="+", default=[], help="dimensions rejected by the batch preflight or scorer")
    ap.add_argument("--model")
    a = ap.parse_args()
    scope_path = Path(a.scope or Path(a.root) / "vbench2_eval" / "scope.json").resolve()
    work = scope_path.parent
    scope = load_json(scope_path) if scope_path.is_file() else {}
    label = scope.get("mode", f"subset{a.per_dim or 8}")
    meta_path = Path(a.meta or work / scope.get("meta_file", f"VBench2_{label}_full_info.json"))
    meta = load_json(meta_path)
    root = Path(a.results_root or work / scope.get("out_subdir", f"official_vbench2_{label}"))
    dims = {dim: audit(root / dim, dim, prompts) for dim, prompts in planned_groups(meta).items()}
    for dim in a.unavailable:
        dims[dim].update(status="incomplete", score=None, error=dims[dim].get("error") or "Input, run identity or scorer failure; see batch log")
    assets = Path(__file__).resolve().parent.parent / "assets" / "VBench2_full_info.json"
    if not assets.exists():
        assets = Path(__file__).resolve().parent / "assets" / assets.name
    def canonical(rows):
        return Counter(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows)
    full = canonical([{k: v for k, v in row.items() if k != "samples_per_prompt"} for row in meta]) == canonical(load_json(assets))
    standard_counts = all(row.get("samples_per_prompt", 20 if row["dimension"] == ["Diversity"] else 3)
                          == (20 if row["dimension"] == ["Diversity"] else 3) for row in meta)
    for dim, groups in planned_groups(meta).items():
        dims[dim]["prompt_count"] = len(groups)
        dims[dim]["videos_per_prompt"] = len(next(iter(groups.values())))
    missing = [dim for dim, rec in dims.items() if rec["status"] != "ok"]
    out = {"benchmark": "VBench-2.0", "scope": "full" if full else "subset",
           "standard_sample_counts": standard_counts, "model": a.model, "config": scope.get("config"), "source_commit": a.source_commit,
           "meta": str(meta_path.resolve()), "dimensions": dims,
           "summary": {"total": len(dims), "ok": len(dims) - len(missing), "incomplete": missing}}
    if full and standard_counts and not missing:
        groups = {g: sum(dims[d]["score"] for d in ds) / len(ds) for g, ds in GROUPS.items()}
        out.update(group_scores=groups, total_score=sum(groups.values()) / len(groups))
    dest = Path(a.out or work / f"vbench2_{label}_scores.json")
    atomic_json(dest, out)
    from finish_report import export_pdf
    export_pdf(dest.with_suffix(".pdf"), out)
    if a.status_out:
        atomic_json(Path(a.status_out), out)
    print(f"{dest} ({len(dims)-len(missing)}/{len(dims)} dimensions verified)")
    return int(bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
