#!/usr/bin/env python3
"""Recreate a container with the probe bind-mounts, preserving its config.

Usage: apply_probe.py [--dry-run|--apply] [--config probe.env]
"""
import argparse, json, os, shlex, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "assets" / "sglang"
DEFAULT_CONFIG = ROOT / "assets" / "probe.env"

def load_cfg(path):
    cfg = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        cfg[k.strip()] = v.split("#")[0].strip()
    return cfg

def build(cfg, with_probe):
    name = cfg["CONTAINER"]
    orig = json.loads(subprocess.check_output(["docker", "inspect", name]))[0]
    args = ["docker", "run", "-d", "--name", name, "--restart", "unless-stopped"]
    gpu = cfg.get("GPU_IDS") or ",".join(
        (orig["HostConfig"].get("DeviceRequests") or [{}])[0].get("DeviceIDs") or [])
    if gpu:
        args += ["--gpus", f"device={gpu}"]
    if orig["HostConfig"].get("NetworkMode") == "host":
        args += ["--network", "host"]
    if orig["HostConfig"].get("IpcMode") == "host":
        args += ["--ipc", "host"]
    args += ["--shm-size", str(orig["HostConfig"].get("ShmSize", 34359738368))]
    for ul in orig["HostConfig"].get("Ulimits") or []:
        args += ["--ulimit", f'{ul["Name"]}={ul["Soft"]}:{ul["Hard"]}']
    for e in orig["Config"].get("Env") or []:
        args += ["-e", e]
    rt = cfg["RUNTIME_ROOT"]
    pairs = [
        (PROBE / "minimax_h3.py", f"{rt}/models/dits/minimax_h3.py"),
        (PROBE / "pipeline_executor.py", f"{rt}/pipelines_core/executors/pipeline_executor.py"),
        (PROBE / "video_api.py", f"{rt}/entrypoints/openai/video_api.py"),
        (PROBE, cfg.get("PROBE_MOUNT", "/h3probe")),
    ]
    if cfg.get("PROBE_MOUNT", "/h3probe") != "/h3probe":
        raise ValueError("This version of the runtime adapter imports from /h3probe")
    targets = {dst: str(src) for src, dst in pairs}
    managed = {m["Destination"] for m in orig.get("Mounts", [])
               if m["Destination"] in targets and m["Source"] == targets[m["Destination"]]}
    conflicts = [m["Destination"] for m in orig.get("Mounts", [])
                 if m["Destination"] in targets and m["Destination"] not in managed]
    if conflicts:
        raise ValueError("Mounts from a different deployment already exist at: " + ", ".join(conflicts))
    if not with_probe and managed != set(targets):
        raise ValueError("No complete set of mounts from this installed Skill to restore")
    for m in orig.get("Mounts") or []:
        if m.get("Type") != "bind" or m["Destination"] in managed:
            continue
        spec = f'{m["Source"]}:{m["Destination"]}'
        args += ["-v", spec + ("" if m.get("RW") else ":ro")]
    if with_probe:
        for src, dst in pairs:
            args += ["-v", f"{src}:{dst}:ro"]
    entry = orig["Config"].get("Entrypoint") or []
    args += ["--entrypoint", entry[0] if entry else "bash", orig["Config"]["Image"]]
    args += orig["Config"].get("Cmd") or []
    return args

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    args = build(cfg, with_probe=True)
    preview = [v.split("=", 1)[0] + "=<redacted>" if i and args[i - 1] == "-e" else v
               for i, v in enumerate(args)]
    print(" ".join(shlex.quote(x) for x in preview))
    if not a.apply:
        return 0
    subprocess.run(["docker", "rm", "-f", cfg["CONTAINER"]], check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(args, check=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
