"""Measure one H3 request via a synchronous MP4 endpoint, existing client or Python pipeline."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

from evidence import mp4_boxes
from profile_h3 import Recorder


@contextmanager
def capture(directory, *, backend, boundary, plan=None, controls=None, client=False):
    """Yield (request-local Recorder, new MP4 destination). Save run.json even on failure."""
    run_id = uuid4().hex
    rec = Recorder({"report_mode": "simple", **(plan or {})}, {
        "request_id": run_id, "client_run_id": run_id,
        "controls": {**(controls or {}), "backend": backend, "measurement_boundary": boundary},
    })
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    pending = directory / "output.partial.mp4"
    video = directory / "output.mp4"
    if client:
        rec.metadata["timing_boundaries"] = {"client_end_to_end": boundary}
    rec.metadata["clock"] = {"t0_wall_ns": time.time_ns()}
    rec.origin = time.perf_counter_ns()
    try:
        with rec.span("end_to_end"):
            yield rec, pending
            with pending.open("rb") as media:
                contents = {kind for kind, a, b in mp4_boxes(media, 0, pending.stat().st_size) if b > a}
            if not {b"moov", b"mdat"} <= contents:
                raise ValueError("Expected a completed MP4. Check the client's completion and export steps.")
            pending.replace(video)
        rec.metadata["output"] = {"path": str(video), "bytes": video.stat().st_size}
    except BaseException as exc:
        rec.metadata["failure"] = type(exc).__name__
        if isinstance(exc, subprocess.CalledProcessError):
            rec.metadata["exit_code"] = exc.returncode
        raise
    finally:
        scratch = directory / "run.json.tmp"
        scratch.write_text(json.dumps(rec.result(), ensure_ascii=False, indent=2), encoding="utf-8")
        scratch.replace(directory / "run.json")


def fetch_mp4(request, destination, timeout, rec):
    with urlopen(request, timeout=timeout) as response:
        kind = response.headers.get_content_type()
        if response.status != 200 or kind not in {"video/mp4", "application/octet-stream"}:
            raise ValueError(f"Expected a completed MP4, received HTTP {response.status} ({kind}). "
                             "For job APIs use --command with a client that waits and downloads.")
        service_id = response.headers.get("X-Request-ID")
        if service_id:
            rec.metadata["request_id"] = service_id
        with destination.open("xb") as media:
            shutil.copyfileobj(response, media)
            length = response.headers.get("Content-Length")
            if length is not None and media.tell() != int(length):
                raise ValueError("Incomplete response body")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path, help="New directory for this request")
    parser.add_argument("--backend", required=True, help="Deployment label for the report")
    parser.add_argument("--plan", type=Path, help="Optional normalized measurement plan (separate from API payload)")
    parser.add_argument("--payload", type=Path, help="Endpoint's original JSON body for --url")
    parser.add_argument("--timeout", type=float, default=300, help="HTTP socket timeout in seconds")
    entry = parser.add_mutually_exclusive_group(required=True)
    entry.add_argument("--url", help="Synchronous HTTP(S) POST endpoint returning a complete MP4")
    entry.add_argument("--command", nargs=argparse.REMAINDER,
                       help="Last option: native client argv with a standalone {output} argument")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig")) if args.plan else {}
    if not isinstance(plan, dict):
        parser.error("--plan must contain a JSON object")
    if args.command is not None:
        if "{output}" not in args.command or args.payload:
            parser.error("--command needs a standalone {output} argument and takes its own request options")
        boundary = "客户端进程启动至退出并确认成片可用（含进程启动开销）"
    else:
        if urlsplit(args.url).scheme not in {"http", "https"} or not args.payload or args.timeout <= 0:
            parser.error("--url requires HTTP(S), --payload and a positive socket timeout")
        body = args.payload.read_bytes()
        json.loads(body)
        request = Request(args.url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        boundary = "HTTP 请求发起至完整 MP4 在客户端落盘"
    with capture(args.out_dir, backend=args.backend, boundary=boundary, plan=plan, client=True) as (rec, output):
        if args.command is not None:
            argv = [str(output) if item == "{output}" else item for item in args.command]
            subprocess.run(argv, check=True)
        else:
            fetch_mp4(request, output, args.timeout, rec)
    print(args.out_dir.resolve() / "run.json")


if __name__ == "__main__":
    main()
