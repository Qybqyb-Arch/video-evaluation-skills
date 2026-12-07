"""Optional adapter for a user-selected H3-compatible video job endpoint."""
import argparse
import base64
import mimetypes
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from make_tasks import digest, load, save
from check_inputs import verify_images


def request(url, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"}
    req = Request(url, data=data, headers=headers)
    if os.getenv("VBENCH_I2V_GEN_TOKEN"):
        req.add_unredirected_header("Authorization", "Bearer " + os.environ["VBENCH_I2V_GEN_TOKEN"])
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
    ap.add_argument("--image-root", type=Path, help="existing reference images; defaults to the official cache")
    ap.add_argument("--reference", type=Path, required=True)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--uri-map", type=Path, help="JSON object mapping image names to server-visible URIs")
    source.add_argument("--inline-images", action="store_true", help="send image bytes as data URIs if supported")
    a = ap.parse_args()
    url = a.endpoint.rstrip("/")
    parts = urlsplit(url)
    if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password
            or parts.query or parts.fragment or not parts.path.endswith("/v1/videos")):
        ap.error("Supply a full HTTP(S) /v1/videos endpoint without embedded credentials or a query")
    if a.poll <= 0 or a.timeout <= 0:
        ap.error("--poll and --timeout must be positive")
    params = load(a.payload) if a.payload else {}
    if not isinstance(params, dict) or {"prompt", "model", "task", "conditions", "seed"} & params.keys():
        ap.error("Payload must be an object of generation settings such as target or inference steps")
    videos = a.videos_dir.resolve()
    plan = load(a.plan)
    images, hashes = verify_images(plan["tasks"], a.image_root, load(a.reference), plan)
    uris = load(a.uri_map) if a.uri_map else {}
    if a.uri_map and any(not isinstance(uris.get(name), str) or not uris[name] for name in images):
        ap.error("URI map must cover each planned input image")
    state = videos / ".i2v_generation.json"
    identity = {"model": a.model, "endpoint": url, "settings": params,
                "plan_sha256": digest(plan), "images_sha256": digest(hashes), "uri_map_sha256": digest(uris)}
    record = load(state) if state.is_file() else {"identity": identity, "jobs": {}}
    if record["identity"] != identity:
        ap.error("Run configuration changed. Select a new output directory.")
    planned = [task["output_name"] for task in plan["tasks"]]
    if not planned or len(set(planned)) != len(planned):
        ap.error("Empty or duplicate plan")
    for rel in planned:
        path = (videos / rel).resolve()
        if not path.is_relative_to(videos) or path.suffix != ".mp4":
            ap.error(f"Invalid video destination: {rel}")
        if path.exists() and rel not in record["jobs"]:
            ap.error(f"Existing external input: {rel}. Score it directly or choose a new generation directory.")
    save(state, record)
    for task in plan["tasks"]:
        rel = task["output_name"]
        path = videos / rel
        job = record["jobs"].get(rel)
        if job and job.get("complete") and path.is_file() and path.stat().st_size == job["bytes"]:
            continue
        if not job:
            image_name = task["image_name"]
            if a.inline_images:
                mime = mimetypes.guess_type(image_name)[0] or "application/octet-stream"
                uri = "data:" + mime + ";base64," + base64.b64encode(images[image_name].read_bytes()).decode("ascii")
            else:
                uri = uris[image_name]
            condition = {"role": "keyframe", "type": "image", "uri": uri, "frame_index": 0}
            body = {**params, "prompt": task["prompt"], "task": "fl2va", "conditions": [condition],
                    "seed": task["seed"], "model": a.model}
            with request(url, body) as response:
                answer = json.load(response)
            job_id = answer.get("id") or answer.get("task_id")
            if not job_id:
                raise ValueError("Service did not return a job ID; check service history before resubmitting.")
            job = {"id": str(job_id)}
            record["jobs"][rel] = job
            save(state, record)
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
            save(state, record)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
