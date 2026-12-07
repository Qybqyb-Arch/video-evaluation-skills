"""Summarize measured generation performance, optionally joining H3 timing logs by request ID."""
import argparse
import json
import math
import statistics
from pathlib import Path
from make_subset_prompts import read, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--requests", required=True, type=Path)
    ap.add_argument("--h3-logs", nargs="*", type=Path, default=[])
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    rows = read(a.requests)
    by_id = {str(r["request_id"]): r for r in rows}
    if not rows or len(by_id) != len(rows):
        ap.error("Expected unique request IDs")
    phases = {"post_te.worker.request_total": "latency_s", "post_te.denoise.loop": "denoise_s",
              "post_te.decode.total": "vae_s", "post_te.decode.video_vae": "video_vae_s"}
    for path in a.h3_logs:
        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if "H3_TIMING" not in line or "{" not in line:
                    continue
                try:
                    item = json.loads(line[line.index("{"):])
                except ValueError:
                    continue
                row = by_id.get(str(item.get("request_id")))
                key = phases.get(item.get("phase"))
                if row is not None and key and item.get("duration_ms") is not None:
                    row.setdefault(key, float(item["duration_ms"])/1000)
    events = []
    fields = ("latency_s", "frames_per_second", "peak_memory_gb", "first_frame_s", "denoise_s", "vae_s")
    values = {key: [] for key in fields}
    for row in rows:
        if row.get("vae_s") is None:
            row["vae_s"] = row.get("video_vae_s")
        if row.get("frames") and row.get("latency_s") and row["latency_s"] > 0:
            row["frames_per_second"] = row["frames"] / row["latency_s"]
        for key in fields:
            v = row.get(key)
            if v is not None and math.isfinite(v) and v >= 0:
                values[key].append(v)
        start, stop = row.get("start_s"), row.get("end_s")
        if start is not None and stop is not None and math.isfinite(start) and math.isfinite(stop) and start < stop:
            events.extend([(start, 1), (stop, -1)])
    concurrent = peak = 0
    for _, delta in sorted(events):
        concurrent += delta
        peak = max(peak, concurrent)
    summary = {k: {"n": len(v), "mean": statistics.mean(v) if v else None, "max": max(v) if v else None} for k,v in values.items()}
    summary["observed_concurrency"] = {"n": len(events)//2, "max": peak if events else None}
    write_json(a.out, summary)


if __name__ == "__main__":
    main()
