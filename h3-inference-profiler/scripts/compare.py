"""Compare matched runs; each input is one completed request on the reporting rank."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median, pstdev


def stats(values):
    if not values:
        return None
    ordered = sorted(values)
    return {"n": len(values), "mean": mean(values), "median": median(values),
            "p95_nearest_rank": ordered[math.ceil(.95 * len(values)) - 1],
            "population_std": pstdev(values)}


def run_metrics(run):
    spans = run["spans"]
    def values(name, field, phase=None):
        return [r[field] for r in spans if r["name"] == name and r["status"] == "measured"
                and (phase is None or r["phase"] == phase) and r.get(field) is not None]
    total = values("end_to_end", "wall_ms")
    if len(total) != 1:
        raise ValueError("Need one completed end_to_end per input")
    metrics = {"end_to_end_ms": total[0], "peak_allocated_mb": run["metadata"].get("peak_allocated_mb")}
    for phase in ("base", "regen"):
        forward = values("transformer_forward", "gpu_ms", phase)
        metrics[f"{phase}_mean_forward_gpu_ms"] = mean(forward) if forward else None
        for name in ("video_vae_decode", "audio_vae_decode"):
            calls = values(name, "wall_ms", phase)
            metrics[f"{phase}_{name}_wall_ms"] = calls[0] if len(calls) == 1 else None
    regen = values("high_resolution_regeneration", "wall_ms", "regen")
    metrics["regeneration_wall_ms"] = regen[0] if len(regen) == 1 else None
    return metrics


def compare(groups, vary):
    signatures = set()
    variants = []
    summaries = []
    for group in groups:
        observed = set()
        metrics = []
        for run in group:
            control = dict(run["metadata"]["controls"])
            steps = run["plan"].get("sampling_steps")
            if steps is not None:
                if control.get("sampling_steps", steps) != steps:
                    raise ValueError("Conflicting sampling_steps in controls and plan")
                control["sampling_steps"] = steps
            control.update(task=run["plan"]["task"], detail=run["plan"]["detail"], focus=run["plan"]["focus"],
                           media_roles=run["plan"]["roles"], regen_policy=run["plan"]["regen_policy"],
                           regeneration=run["regeneration"]["execution"])
            if control["task"] == "unknown" or control["regeneration"] not in {"executed", "skipped"}:
                raise ValueError("Resolve task and regeneration execution before comparing")
            if vary not in control:
                raise ValueError(f"Missing comparison factor: {vary}")
            observed.add(json.dumps(control.pop(vary), sort_keys=True))
            signatures.add(json.dumps(control, sort_keys=True))
            metrics.append(run_metrics(run))
        if len(observed) != 1:
            raise ValueError("Each group must have one value for the comparison factor")
        variants.append(json.loads(observed.pop()))
        summaries.append({k: stats([m[k] for m in metrics if m[k] is not None]) for k in metrics[0]})
    if len(signatures) != 1 or variants[0] == variants[1]:
        raise ValueError("Unmatched controls or identical variants")
    a, b = summaries
    delta = {k: b[k]["median"] - a[k]["median"] if a[k] and b[k] else None for k in a}
    return {"factor": vary, "variants": variants, "runs_per_group": list(map(len, groups)),
            "baseline": a, "candidate": b, "candidate_minus_baseline_median": delta}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", nargs="+", required=True, type=Path)
    parser.add_argument("--candidate", nargs="+", required=True, type=Path)
    parser.add_argument("--vary", required=True)
    args = parser.parse_args()
    try:
        groups = [[json.loads(p.read_text(encoding="utf-8-sig")) for p in paths]
                  for paths in (args.baseline, args.candidate)]
        print(json.dumps(compare(groups, args.vary), indent=2, ensure_ascii=False, allow_nan=False))
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")
