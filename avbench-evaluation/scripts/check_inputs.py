"""Validate the exact planned MP4 set and count decodable frames in both streams."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

from make_subset_prompts import read, write_json


def inspect(plan, videos, ffprobe):
    expected = {t["video"] for t in plan["tasks"]}
    if not expected or len(expected) != len(plan["tasks"]):
        raise ValueError("Empty or duplicate plan")
    present = {p.relative_to(videos).as_posix() for p in videos.rglob("*")
               if p.is_file() and p.suffix.lower() == ".mp4"}
    invalid, verified = {}, 0
    for name in sorted(expected & present):
        cmd = [ffprobe, "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(videos / name)]
        proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
        try:
            if proc.returncode or proc.stderr.strip():
                raise ValueError(proc.stderr.strip() or f"ffprobe exit {proc.returncode}")
            info = json.loads(proc.stdout)
            if "mp4" not in info["format"]["format_name"].split(","):
                raise ValueError("Expected an MP4 container")
            tracks = {s["codec_type"] for s in info["streams"] if str(s.get("nb_read_frames", "")).isdigit()
                      and int(s["nb_read_frames"]) > 0 and not s.get("disposition", {}).get("attached_pic")}
            if not {"video", "audio"} <= tracks:
                raise ValueError("Expected decodable video frames and audio frames")
            verified += 1
        except (KeyError, ValueError) as exc:
            invalid[name] = str(exc)
    return {"expected": len(expected), "verified": verified, "missing": sorted(expected - present),
            "unexpected": sorted(present - expected), "invalid": invalid}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--videos-dir", required=True, type=Path)
    ap.add_argument("--ffprobe", default="ffprobe")
    ap.add_argument("--save-json", type=Path)
    a = ap.parse_args()
    if not shutil.which(a.ffprobe):
        ap.error("ffprobe not found; supply --ffprobe with the path to the executable")
    result = inspect(read(a.plan), a.videos_dir.resolve(), a.ffprobe)
    if a.save_json:
        write_json(a.save_json, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(any(result[k] for k in ("missing", "unexpected", "invalid")))


if __name__ == "__main__":
    raise SystemExit(main())
