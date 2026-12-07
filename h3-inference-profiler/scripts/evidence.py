"""Read request-bound evidence produced by the Harness client."""

import json
from pathlib import Path, PureWindowsPath
import subprocess
from math import isfinite


def positive(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def mp4_boxes(file, begin, end):
    pos = begin
    while pos < end:
        file.seek(pos)
        if end - pos < 8:
            raise ValueError("incomplete MP4 box header")
        size = int.from_bytes(file.read(4), "big")
        kind = file.read(4)
        if size == 1:
            if end - pos < 16:
                raise ValueError("incomplete MP4 extended size")
            size = int.from_bytes(file.read(8), "big")
        elif size == 0:
            size = end - pos
        payload = file.tell()
        if pos + size < payload or pos + size > end:
            raise ValueError("invalid MP4 box size")
        yield kind, payload, pos + size
        pos += size


def mp4_frames(video):
    """Count samples of the first video track in a regular, unfragmented MP4."""

    def children(file, parent, name):
        return [(a, b) for kind, a, b in mp4_boxes(file, *parent) if kind == name]

    with video.open("rb") as file:
        top = (0, video.stat().st_size)
        for moov in children(file, top, b"moov"):
            if children(file, moov, b"mvex"):
                return None
            for trak in children(file, moov, b"trak"):
                for mdia in children(file, trak, b"mdia"):
                    handlers = children(file, mdia, b"hdlr")
                    if not handlers or handlers[0][1] - handlers[0][0] < 12:
                        continue
                    file.seek(handlers[0][0] + 8)
                    if file.read(4) != b"vide":
                        continue
                    for minf in children(file, mdia, b"minf"):
                        for stbl in children(file, minf, b"stbl"):
                            for begin, end in children(file, stbl, b"stsz"):
                                if end - begin < 12:
                                    continue
                                file.seek(begin + 4)
                                fixed = int.from_bytes(file.read(4), "big")
                                count = int.from_bytes(file.read(4), "big")
                                if count > 0 and (fixed or end - begin == 12 + 4 * count):
                                    return count
                    return None
    return None


def artifact_frames(output, root):
    path = output.get("path")
    if not isinstance(path, str) or not path:
        return None, "未记录输出视频路径"
    name = PureWindowsPath(path).name
    candidates = [Path(path)] if Path(path).is_absolute() else [root / path]
    candidates.append(root / name)
    for video in candidates:
        if not video.is_file():
            continue
        if output.get("bytes") is not None and video.stat().st_size != output["bytes"]:
            continue
        for field, flags in [("nb_frames", []), ("nb_read_frames", ["-count_frames"])]:
            try:
                proc = subprocess.run(
                    ["ffprobe", "-v", "error", "-protocol_whitelist", "file",
                     "-select_streams", "v:0", *flags, "-show_entries", f"stream={field}",
                     "-of", "json", str(video.resolve())],
                    capture_output=True, text=True, timeout=120, check=True)
                streams = json.loads(proc.stdout).get("streams", [])
                value = streams[0].get(field) if streams else None
                if str(value).isdigit() and int(value) > 0:
                    return int(value), f"输出视频实测 {value} 帧"
            except FileNotFoundError:
                break
            except (OSError, subprocess.SubprocessError, ValueError):
                break
        try:
            count = mp4_frames(video)
            if count:
                return count, f"MP4 视频轨样本表实测 {count} 帧"
        except (OSError, ValueError):
            continue
    return None, "需要本请求可读取的原始视频或已采集的输出帧数"


def client_peak(runs):
    # Across requests, require an explicitly shared batch and clock domain.
    events, ids, groups = [], set(), set()
    for run in runs:
        m = run["metadata"]
        clock = m.get("clock", {})
        origin = clock.get("t0_wall_ns")
        if not m.get("timing_boundaries", {}).get("client_end_to_end"):
            return None
        roots = [r for r in run["spans"] if r["name"] == "end_to_end"]
        rid = m.get("request_id")
        if not rid or rid in ids or type(origin) is not int or len(roots) != 1:
            return None
        ids.add(rid)
        r = roots[0]
        start, end = r.get("start_ns"), r.get("end_ns")
        if r["status"] != "measured" or type(start) is not int or type(end) is not int or end <= start:
            return None
        if len(runs) > 1:
            if not m.get("batch_id") or not clock.get("domain"):
                return None
            groups.add((m["batch_id"], clock["domain"]))
        events.extend([(origin + start, 1), (origin + end, -1)])
    if len(groups) > 1:
        return None
    peak = active = 0
    for _, change in sorted(events):
        active += change
        peak = max(peak, active)
    return peak


def resolve(runs, root, peak_unit=None):
    """Return enriched copies. The original run JSON remains reproducible."""
    result = []
    derive_peak = all(r["metadata"].get("observed_concurrency") is None for r in runs)
    peak = client_peak(runs) if derive_peak else None
    for run in runs:
        m = dict(run["metadata"])
        notes = {}
        if not positive(m.get("output_frames")):
            m["output_frames"], notes["视频生成速度"] = artifact_frames(m.get("output", {}), root)
        if m.get("api_peak_gpu_gb") is None:
            raw = m.get("response", {}).get("peak_memory_mb")
            unit = m.get("api_peak_memory_unit") or peak_unit or "MB"
            if positive(raw) and unit in {"MB", "MiB"}:
                m["api_peak_gpu_gb"] = raw * (1e6 if unit == "MB" else 2**20) / 1e9
                notes["峰值 GPU 显存"] = f"API 原值 {raw:g}，按{unit}换算"
        if peak is not None:
            m["observed_concurrency"] = peak
            notes["观测并发"] = "仅统计报告内客户端请求区间的重叠峰值"
        if m.get("first_frame_latency_s") is None:
            notes["首帧生成时延"] = "未记录首帧可用事件，需在首帧可读时打点"
        m["report_notes"] = notes
        result.append(dict(run, metadata=m))
    return result
