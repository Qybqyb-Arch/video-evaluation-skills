"""Optional adapter for a user-selected H3-compatible video job endpoint."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from make_subset_prompts import read, write_json


def request(url, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"}
    req = Request(url, data=data, headers=headers)
    if os.getenv("AVBENCH_GEN_TOKEN"):
        req.add_unredirected_header("Authorization", "Bearer " + os.environ["AVBENCH_GEN_TOKEN"])
    return urlopen(req, timeout=180)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--videos-dir", type=Path, required=True)
    ap.add_argument("--endpoint", required=True, help="Full /v1/videos endpoint")
    ap.add_argument("--model", required=True)
    ap.add_argument("--payload", type=Path, help="Optional non-secret JSON generation parameters")
    ap.add_argument("--timeout", type=float, default=7200)
    ap.add_argument("--poll", type=float, default=5)
    a = ap.parse_args()
    url = a.endpoint.rstrip("/")
    parts = urlsplit(url)
    if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password
            or parts.query or parts.fragment or not parts.path.endswith("/v1/videos")):
        ap.error("Supply a full HTTP(S) /v1/videos endpoint without embedded credentials or a query")
    if a.poll <= 0 or a.timeout <= 0:
        ap.error("--poll and --timeout must be positive")
    params = read(a.payload) if a.payload else {}
    if not isinstance(params, dict) or {"prompt", "model", "task", "conditions"} & params.keys():
        ap.error("Payload must be an object of generation settings such as target, seed or inference steps")
    videos = a.videos_dir.resolve()
    plan = read(a.plan)
    state = videos / ".avbench_generation.json"
    identity = {"model": a.model, "endpoint": url, "settings": params,
                "plan_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()}
    record = read(state) if state.is_file() else {"identity": identity, "jobs": {}}
    if record["identity"] != identity:
        ap.error("Run configuration changed. Select a new output directory.")
    planned = [task["video"] for task in plan["tasks"]]
    if not planned or len(set(planned)) != len(planned):
        ap.error("Empty or duplicate plan")
    for rel in planned:
        path = (videos / rel).resolve()
        if not path.is_relative_to(videos) or path.suffix != ".mp4":
            ap.error(f"Invalid video destination: {rel}")
        if path.exists() and rel not in record["jobs"]:
            ap.error(f"Existing external input: {rel}. Score it directly or choose a new generation directory.")
    write_json(state, record)
    for task in plan["tasks"]:
        rel = task["video"]
        path = videos / rel
        job = record["jobs"].get(rel)
        if job and job.get("complete") and path.is_file() and path.stat().st_size == job["bytes"]:
            continue
        if not job:
            body = {**params, "prompt": task["prompt"], "task": "t2va", "conditions": [], "model": a.model}
            if "seed" in task:
                body["seed"] = task["seed"]
            with request(url, body) as response:
                answer = json.load(response)
            job_id = answer.get("id") or answer.get("task_id")
            if not job_id:
                raise ValueError("Service did not return a job ID; check service history before resubmitting.")
            job = {"id": str(job_id)}
            record["jobs"][rel] = job
            write_json(state, record)
        endpoint = url + "/" + quote(job["id"], safe="")
        end = time.monotonic() + a.timeout
        while time.monotonic() < end:
            with request(endpoint) as response:
                status = json.load(response).get("status")
            if status in ("completed", "succeeded"):
                break
            if status in ("failed", "cancelled", "canceled", "deleted", "error"):
                raise RuntimeError(f"{rel}: job {job['id']} {status}")
            time.sleep(a.poll)
        else:
            raise TimeoutError(f"{rel}: resume saved job {job['id']}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
        try:
            with request(endpoint + "/content") as source, temp.open("wb") as stream:
                shutil.copyfileobj(source, stream)
            size = temp.stat().st_size
            if not size:
                raise ValueError("Empty service response")
            os.replace(temp, path)
            job.update(complete=True, bytes=size)
            write_json(state, record)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
