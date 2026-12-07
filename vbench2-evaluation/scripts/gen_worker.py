#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Optional H3 video generation using explicitly supplied endpoints and per-task seeds."""
from __future__ import annotations

import argparse
import shlex
import urllib.request
from urllib.parse import urlsplit, quote
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, Iterable, List, Optional, Tuple


HERE = Path(__file__).resolve().parent

CONFIG_ORDER = []
SSH_HOST = ""
ENDPOINTS: List[str] = []

ENDPOINT_CURSOR: int = 0
LAST_ENDPOINT: str = ""

DONE_STATUSES = {"completed", "succeeded", "success", "done", "finished"}
FAIL_STATUSES = {"failed", "cancelled", "canceled", "error"}
ACTIVE_STATUSES = {"queued", "running", "processing", "pending", "in_progress",
                   "submitted", "starting", "created", "unknown"}

REQUIRED_RECORD_FIELDS = [
    "task_id", "status", "t_submit", "t_done", "t_wall", "bytes", "sha256",
    "srv_inference_time_s", "srv_peak_memory_mb", "conditions", "dimensions",
]

# 运行时可覆盖（main 中解析）
SUBSET: Path = Path.cwd() / "vbench2_eval"
TASKS_PATH: Path = SUBSET / "tasks.json"
WINDOW: int = 4
POLL_INTERVAL: float = 15.0
LOOP_SLEEP: float = 15.0
RETRY_BASE_SEC: float = 15.0
RETRY_MAX_SEC: float = 600.0
MAX_RETRIES: int = int(os.environ.get("MAX_RETRIES", "5"))

CFG: Optional[dict] = None
TASKS: List[dict] = []
TPL: Dict[str, Any] = {}
EP: str = ""
SEED: Optional[int] = None

DRY_RUN: bool = False
STATUS_ONLY: bool = False
NETWORK_CALLS: int = 0

# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def log(*args: Any) -> None:
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), *args, flush=True)


def die(msg: str, code: int = 2) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr, flush=True)
    raise SystemExit(code)


class RateLimited(Exception):
    """LB at_capacity / 429: pause submissions for retry_after seconds."""
    def __init__(self, retry_after: float = 30.0, msg: str = ""):
        super().__init__(msg or f"rate limited; retry_after={retry_after}")
        self.retry_after = max(5.0, float(retry_after))


def load_json_file(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def atomic_write_json(path: Path, data: Any) -> None:
    """写临时文件再替换，避免半截 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
            f.write("\n")
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def backoff_seconds(attempt: int) -> float:
    """attempt 从 1 开始，指数退避并封顶。"""
    attempt = max(1, int(attempt))
    return min(RETRY_MAX_SEC, RETRY_BASE_SEC * (2 ** (attempt - 1)))


# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
def video_dir(config: str) -> Path:
    return SUBSET / f"videos_{config}"


def task_log_dir() -> Path:
    return SUBSET / "logs" / "tasks"


def task_log_path(task: dict) -> Path:
    return task_log_dir() / f"{task['config']}_{task['video_name']}.json"


def manifest_path(config: str) -> Path:
    return SUBSET / f"manifest_{config}.jsonl"


def video_path(task: dict) -> Path:
    return video_dir(task["config"]) / task["video_name"]


def rel_video_path(task: dict) -> str:
    return f"videos_{task['config']}/{task['video_name']}"


def existing_video(task: dict) -> Optional[Path]:
    p = video_path(task)
    try:
        if p.is_file() and p.stat().st_size > 0:
            return p
    except OSError:
        return None
    return None


def ensure_output_dirs() -> None:
    for c in CONFIG_ORDER:
        if any(t.get("config") == c for t in TASKS):
            video_dir(c).mkdir(parents=True, exist_ok=True)
    task_log_dir().mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------
def init_config(tasks_path: Path) -> None:
    global CFG, TASKS, TPL, EP, SEED, SUBSET, TASKS_PATH
    TASKS_PATH = tasks_path
    SUBSET = tasks_path.parent
    if not tasks_path.exists():
        die(f"缺少任务文件: {tasks_path}（请先运行 make_tasks.py）")
    try:
        CFG = load_json_file(tasks_path)
    except json.JSONDecodeError as e:
        die(f"任务文件 JSON 解析失败: {tasks_path}: {e}")

    if not isinstance(CFG, dict):
        die(f"任务文件顶层必须是 dict: {tasks_path}")
    missing = [k for k in ("payload_template", "seed", "tasks")
               if k not in CFG]
    if missing:
        die(f"任务文件缺少字段: {missing}")
    if not isinstance(CFG["tasks"], list) or not CFG["tasks"]:
        die("任务文件 tasks 必须是非空 list")
    TPL = CFG["payload_template"]
    EP = str(CFG.get("endpoint") or "").rstrip("/")
    SEED = CFG["seed"]
    TASKS = CFG["tasks"]

    if not isinstance(TPL, dict):
        die("payload_template 必须是 dict")
    if EP and not (EP.startswith("http://") or EP.startswith("https://")):
        die(f"endpoint 非法: {CFG.get('endpoint')!r}")
    if not isinstance(SEED, int):
        die(f"seed 必须是 int，实际 {type(SEED).__name__}")

    seen = set()
    bad = []
    for i, t in enumerate(TASKS):
        if not isinstance(t, dict):
            bad.append(f"第 {i} 条 task 不是 dict")
            continue
        for k in ("config", "num_inference_steps", "video_name", "prompt", "dimensions", "aux_info"):
            if k not in t:
                bad.append(f"第 {i} 条缺少 {k}")
        if bad:
            continue
        parts = t["video_name"].split("/")
        if (len(parts) != 2 or any(not part or PureWindowsPath(part).name != part or part in (".", "..") for part in parts)
                or not re.fullmatch(r"[\w-]+", t["config"])):
            die("Unsafe config or task file name")
        key = (t["config"], t["video_name"])
        if key in seen:
            bad.append(f"重复 task: {key}")
        seen.add(key)
        if not isinstance(t["dimensions"], list) or not t["dimensions"]:
            bad.append(f"第 {i} 条 dimensions 非法")
    if bad:
        die("任务文件校验失败:\n  - " + "\n  - ".join(bad[:20]))

    CONFIG_ORDER[:] = list(dict.fromkeys(t["config"] for t in TASKS))
    configs = Counter(t["config"] for t in TASKS)
    cfg_eps = CFG.get("endpoints") or EP or "<unspecified>"
    log(f"tasks={len(TASKS)} configs={dict(configs)} cfg_endpoints={cfg_eps} "
        f"seed={SEED} MAX_RETRIES={MAX_RETRIES}")


# ---------------------------------------------------------------------------
# 远端调用（唯一允许联网的出口；--dry-run/--status 下被硬拦截）
# ---------------------------------------------------------------------------
def request(method, url, payload=None, timeout=180):
    global NETWORK_CALLS
    if DRY_RUN or STATUS_ONLY:
        raise RuntimeError("offline mode")
    NETWORK_CALLS += 1
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if SSH_HOST:
        cmd = ["curl", "--fail", "--silent", "--show-error", "--max-time", str(timeout), "-X", method]
        if data is not None:
            cmd += ["-H", "Content-Type: application/json", "--data-binary", "@-"]
        proc = subprocess.run(["ssh", "-o", "BatchMode=yes", "--", SSH_HOST, shlex.join(cmd + ["--", url])],
                              input=data, capture_output=True, timeout=timeout + 15, check=True)
        return proc.stdout
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()


def _endpoint_candidates(preferred: Optional[str] = None) -> List[str]:
    """Return endpoints to try, preferred first, then the rest."""
    eps = [str(e).rstrip("/") for e in ENDPOINTS if e]
    if not eps and EP:
        eps = [EP.rstrip("/")]
    if preferred:
        p = str(preferred).rstrip("/")
        eps = [p] + [e for e in eps if e != p]
    return eps


def _api_once(method: str, path: str, payload: Optional[dict], timeout: float, ep: str) -> Any:
    return json.loads(request(method, ep + path, payload, timeout=timeout))


def api_any(method: str, path: str, payload: Optional[dict] = None,
            timeout: float = 180, preferred: Optional[str] = None) -> Tuple[Any, str]:
    """Call the H3 API with endpoint failover.

    Returns (response, endpoint_used).  When `preferred` is given it is tried
    first (a task must usually be polled on the instance that accepted it);
    otherwise endpoints are round-robined so submissions spread across the
    current deployment instead of hammering one port.
    """
    global ENDPOINT_CURSOR, LAST_ENDPOINT
    eps = _endpoint_candidates(preferred)
    if not eps:
        raise RuntimeError("无可用生成端点；请指定 --endpoints/H3_ENDPOINTS")
    if not preferred and len(eps) > 1:
        k = ENDPOINT_CURSOR % len(eps)
        eps = eps[k:] + eps[:k]
        ENDPOINT_CURSOR = (ENDPOINT_CURSOR + 1) % len(eps)
    errs: List[str] = []
    for i, ep in enumerate(eps):
        try:
            resp = _api_once(method, path, payload, timeout, ep)
            LAST_ENDPOINT = ep
            return resp, ep
        except Exception as e:  # noqa: BLE001
            errs.append(f"{ep}: {e}")
            if i + 1 < len(eps):
                log(f"ENDPOINT-ROTATE {ep} -> {eps[i+1]} reason={str(e)[:140]}")
    raise RuntimeError("所有端点均失败: " + " | ".join(errs))


def api(method: str, path: str, payload: Optional[dict] = None,
        timeout: float = 180) -> Any:
    """Backward-compatible single-response wrapper over api_any()."""
    return api_any(method, path, payload=payload, timeout=timeout)[0]


def download_content_any(task_id: str, preferred: Optional[str] = None) -> Tuple[bytes, str]:
    """Download a finished video, trying endpoints with failover."""
    eps = _endpoint_candidates(preferred)
    if not eps:
        raise RuntimeError("无可用生成端点，无法下载内容")
    errs: List[str] = []
    for i, ep in enumerate(eps):
        try:
            blob = request("GET", f"{ep}/{quote(task_id, safe='')}/content", timeout=300)
            return blob, ep
        except Exception as e:  # noqa: BLE001
            errs.append(f"{ep}: {e}")
            if i + 1 < len(eps):
                log(f"ENDPOINT-ROTATE(download) {ep} -> {eps[i+1]} reason={str(e)[:140]}")
    raise RuntimeError("下载失败，所有端点均失败: " + " | ".join(errs))


def download_content(task_id: str) -> bytes:
    return download_content_any(task_id)[0]


def extract_task_id(resp: Any) -> Optional[str]:
    if not isinstance(resp, dict):
        return None
    for key in ("id", "task_id", "taskId", "request_id", "requestId"):
        v = resp.get(key)
        if v:
            return str(v)
    for key in ("data", "result", "task"):
        v = resp.get(key)
        if isinstance(v, dict):
            got = extract_task_id(v)
            if got:
                return got
    return None


def extract_status(resp: Any) -> Optional[str]:
    if not isinstance(resp, dict):
        return None
    for key in ("status", "state"):
        v = resp.get(key)
        if isinstance(v, str) and v:
            return v.lower()
    for key in ("data", "result", "task"):
        v = resp.get(key)
        if isinstance(v, dict):
            got = extract_status(v)
            if got:
                return got
    return None


def _extract_number(resp: Any, keys: Iterable[str]) -> Optional[float]:
    if not isinstance(resp, dict):
        return None
    for key in keys:
        v = resp.get(key)
        if isinstance(v, (int, float)):
            return float(v)
    for key in ("data", "result", "metrics", "task"):
        v = resp.get(key)
        if isinstance(v, dict):
            got = _extract_number(v, keys)
            if got is not None:
                return got
    return None


def extract_inference_time(resp: Any) -> Optional[float]:
    return _extract_number(resp, ("inference_time_s", "srv_inference_time_s",
                                  "inference_time", "elapsed_s", "duration_s"))


def extract_peak_memory(resp: Any) -> Optional[float]:
    return _extract_number(resp, ("peak_memory_mb", "srv_peak_memory_mb",
                                  "peak_memory", "max_memory_mb"))


def extract_error(resp: Any) -> str:
    if isinstance(resp, dict):
        for key in ("error", "message", "detail", "reason"):
            v = resp.get(key)
            if v:
                return str(v)[:500]
        for key in ("data", "result"):
            v = resp.get(key)
            if isinstance(v, dict):
                return extract_error(v)
    return "unknown remote error"


# ---------------------------------------------------------------------------
# 记录
# ---------------------------------------------------------------------------
def make_record(task: dict) -> dict:
    now = time.time()
    return {
        # 任务身份 / 评分 metadata
        "config": task["config"],
        "num_inference_steps": task["num_inference_steps"],
        "seed": int(task.get("seed", SEED)),
        "video_name": task["video_name"],
        "prompt": task["prompt"],
        "dimensions": list(task["dimensions"]),
        "aux_info": task.get("aux_info") or {},
        # 生成记录
        "task_id": None,
        "status": "pending",
        "t_submit": None,
        "t_done": None,
        "t_wall": None,
        "bytes": None,
        "sha256": None,
        "video": None,
        "srv_inference_time_s": None,
        "srv_peak_memory_mb": None,
        "conditions": TPL.get("target"),
        # 参考 manifest 兼容字段
        "tag": task["video_name"],
        "arm": task["config"],
        "prompt_id": task["video_name"],
        "steps": task["num_inference_steps"],
        "task": TPL.get("task", "t2va"),
        # 重试 / 调度
        "attempts": 0,
        "retry_count": 0,
        "poll_errors": 0,
        "download_errors": 0,
        "submit_errors": 0,
        "next_retry_ts": 0.0,
        "next_poll_ts": 0.0,
        "last_error": None,
        "error": None,
        "created_at": now,
        "updated_at": now,
    }


def normalize_record(task: dict, rec: Optional[dict]) -> dict:
    if not isinstance(rec, dict):
        rec = make_record(task)
    base = make_record(task)
    for k, v in base.items():
        rec.setdefault(k, v)
    # 任务身份字段以 tasks.json 为准，避免手工改 log 后不一致
    rec["config"] = task["config"]
    rec["num_inference_steps"] = task["num_inference_steps"]
    rec["video_name"] = task["video_name"]
    rec["prompt"] = task["prompt"]
    rec["dimensions"] = list(task["dimensions"])
    rec["aux_info"] = task.get("aux_info") or {}
    rec["conditions"] = TPL.get("target")
    rec["seed"] = int(task.get("seed", SEED))
    # 兼容旧日志：历史上落盘过 inference_time_s / peak_memory_mb；
    # 统一迁移到 srv_* 后删除旧 key，避免 manifest 再写出旧字段名。
    if rec.get("srv_inference_time_s") is None and rec.get("inference_time_s") is not None:
        rec["srv_inference_time_s"] = rec.pop("inference_time_s")
    else:
        rec.pop("inference_time_s", None)
    if rec.get("srv_peak_memory_mb") is None and rec.get("peak_memory_mb") is not None:
        rec["srv_peak_memory_mb"] = rec.pop("peak_memory_mb")
    else:
        rec.pop("peak_memory_mb", None)
    rec["updated_at"] = time.time()
    return rec


def load_task_record(task: dict) -> Optional[dict]:
    p = task_log_path(task)
    try:
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except Exception as e:  # noqa: BLE001
        log(f"WARN 任务日志损坏，忽略: {p}: {e}")
        return None


def save_task_record(task: dict, rec: dict) -> None:
    if STATUS_ONLY:
        return
    rec["updated_at"] = time.time()
    atomic_write_json(task_log_path(task), rec)


def backfill_from_video(task: dict, rec: dict, path: Path, reason: str = "resume") -> bool:
    """本地已有非空视频时回填 bytes/sha256/t_done，保证 resume 后 manifest 完整。"""
    changed = False
    try:
        size = path.stat().st_size
        mtime = path.stat().st_mtime
    except OSError:
        return False

    rel = rel_video_path(task)
    if rec.get("video") != rel:
        rec["video"] = rel
        changed = True
    if rec.get("bytes") != size or not rec.get("sha256"):
        rec["bytes"] = size
        rec["sha256"] = sha256_file(path)
        changed = True
    if not rec.get("t_done"):
        rec["t_done"] = mtime
        changed = True
    if rec.get("t_submit") is None:
        rec["t_submit"] = rec.get("t_submit")
    if rec.get("t_wall") is None and rec.get("t_submit") is not None:
        try:
            rec["t_wall"] = max(0.0, float(rec["t_done"]) - float(rec["t_submit"]))
        except (TypeError, ValueError):
            rec["t_wall"] = 0.0
        changed = True
    if rec.get("t_wall") is None:
        rec["t_wall"] = 0.0
        changed = True
    if rec.get("status") != "succeeded":
        rec["status"] = "succeeded"
        changed = True
    if rec.get("error") is not None:
        rec["error"] = None
        changed = True
    if rec.get("last_error") is not None:
        rec["last_error"] = None
        changed = True
    if rec.get("next_retry_ts"):
        rec["next_retry_ts"] = 0.0
        changed = True
    rec["resume_reason"] = reason
    return changed


def write_manifest(config: str, records: Dict[Tuple[str, str], dict]) -> None:
    """把该 config 下已完成的记录写成 jsonl。只含本地非空视频。"""
    if STATUS_ONLY:
        return
    lines = []
    for t in TASKS:
        if t["config"] != config:
            continue
        rec = records.get((t["config"], t["video_name"]))
        if not isinstance(rec, dict):
            continue
        path = existing_video(t)
        if path is None:
            continue
        # manifest 要求字段齐备
        for k in REQUIRED_RECORD_FIELDS:
            rec.setdefault(k, None)
        if not rec.get("sha256") or rec.get("bytes") != path.stat().st_size:
            rec["bytes"] = path.stat().st_size
            rec["sha256"] = sha256_file(path)
        rec["video"] = rel_video_path(t)
        rec["status"] = "succeeded"
        rec["tag"] = rec.get("tag") or t["video_name"]
        rec["arm"] = rec.get("arm") or t["config"]
        rec["prompt_id"] = rec.get("prompt_id") or t["video_name"]
        rec["steps"] = rec.get("steps") or t["num_inference_steps"]
        rec["conditions"] = rec.get("conditions") or TPL.get("target")
        rec["dimensions"] = list(t["dimensions"])
        lines.append(json.dumps(rec, ensure_ascii=False))
    atomic_write_text(manifest_path(config), "".join(line + "\n" for line in lines))
    if lines:
        log(f"MANIFEST {config}: {len(lines)} 条 -> {manifest_path(config)}")


# ---------------------------------------------------------------------------
# 提交 / 轮询 / 下载
# ---------------------------------------------------------------------------
def submit_task(task: dict, rec: dict) -> dict:
    body = dict(TPL)
    body["prompt"] = task["prompt"]
    body["seed"] = int(task.get("seed", SEED))
    if task.get("num_inference_steps") is not None:
        body["num_inference_steps"] = int(task["num_inference_steps"])
    resp, used_ep = api_any("POST", "", body)
    used_ep = used_ep.rstrip("/")
    rec["endpoint"] = used_ep
    task_id = extract_task_id(resp)
    if not task_id:
        msg = str(resp)
        if "at_capacity" in msg or "429" in msg or "rejected create" in msg:
            m = re.search(r"retry_after_seconds['\"]?\s*[:=]\s*(\d+)", msg)
            raise RateLimited(float(m.group(1)) if m else 30.0, msg[:220])
        raise RuntimeError(f"提交成功但未找到 task_id，响应={msg[:220]}")
    rec["task_id"] = task_id
    rec["status"] = extract_status(resp) or "submitted"
    rec["t_submit"] = time.time()
    rec["t_done"] = None
    rec["t_wall"] = None
    rec["bytes"] = None
    rec["sha256"] = None
    rec["video"] = None
    rec["srv_inference_time_s"] = extract_inference_time(resp)
    rec["srv_peak_memory_mb"] = extract_peak_memory(resp)
    rec["error"] = None
    rec["last_error"] = None
    rec["attempts"] = 0
    rec["next_retry_ts"] = 0.0
    rec["next_poll_ts"] = time.time() + POLL_INTERVAL
    save_task_record(task, rec)
    log(f"SUBMIT {task['config']} {task['video_name']} task_id={task_id[:8]} "
        f"status={rec['status']} endpoint={used_ep}")
    return rec


def _mark_retryable_failure(rec: dict, kind: str, msg: str, retry_count: bool = False) -> None:
    key = f"{kind}_errors"
    rec[key] = int(rec.get(key, 0)) + 1
    rec["attempts"] = int(rec.get("attempts", 0)) + 1
    if rec["attempts"] > MAX_RETRIES:
        rec["status"] = "failed_terminal"
    if retry_count:
        rec["retry_count"] = int(rec.get("retry_count", 0)) + 1
    rec["last_error"] = f"{kind}: {msg}"[:600]
    rec["next_retry_ts"] = time.time() + backoff_seconds(rec["attempts"])


def poll_task(task: dict, rec: dict) -> None:
    task_id = rec.get("task_id")
    if not task_id:
        return
    try:
        resp, used_ep = api_any("GET", "/" + quote(str(task_id), safe=""), timeout=60,
                                 preferred=rec.get("endpoint"))
        if not rec.get("endpoint"):
            rec["endpoint"] = used_ep.rstrip("/")
    except Exception as e:  # noqa: BLE001
        _mark_retryable_failure(rec, "poll", repr(e)[:400])
        save_task_record(task, rec)
        log(f"POLL-ERR {task['config']} {task['video_name']} {repr(e)[:120]}")
        return

    # 上游丢失/不可达：LB 会返回 error JSON 而不是 HTTP 错误。不要把它
    # 一直当 queued 卡死；清空 task_id 让提交循环在退避后重提。
    if isinstance(resp, dict) and "error" in resp:
        msg = str(resp)
        if "upstream unreachable" in msg or "not found" in msg.lower():
            _mark_retryable_failure(rec, "poll", msg[:400], retry_count=True)
            rec["last_task_id"] = rec.get("task_id")
            rec["task_id"] = None
            rec["status"] = "failed_terminal" if rec["retry_count"] > MAX_RETRIES else "retry_pending"
            save_task_record(task, rec)
            log(f"POLL-LOST {task['config']} {task['video_name']} resubmit after backoff")
            return
    status = extract_status(resp) or rec.get("status") or "unknown"
    rec["status"] = status
    inf = extract_inference_time(resp)
    peak = extract_peak_memory(resp)
    if inf is not None:
        rec["srv_inference_time_s"] = inf
    if peak is not None:
        rec["srv_peak_memory_mb"] = peak

    if status in DONE_STATUSES:
        rec["next_retry_ts"] = 0.0
        save_task_record(task, rec)
        download_task(task, rec)
    elif status in FAIL_STATUSES:
        rec["error"] = extract_error(resp)
        rec["last_error"] = rec["error"]
        rec["next_retry_ts"] = time.time()  # 下一轮进入重试/重提
        save_task_record(task, rec)
        log(f"FAILED {task['config']} {task['video_name']} {rec['error'][:120]}")
    else:
        rec["next_poll_ts"] = time.time() + POLL_INTERVAL
        save_task_record(task, rec)


def download_task(task: dict, rec: dict) -> bool:
    if time.time() < float(rec.get("next_retry_ts") or 0.0):
        return False
    task_id = str(rec.get("task_id") or "")
    if not task_id:
        return False
    try:
        blob, used_ep = download_content_any(task_id, preferred=rec.get("endpoint"))
        if not rec.get("endpoint"):
            rec["endpoint"] = used_ep.rstrip("/")
        if len(blob) < 1024:
            raise RuntimeError(f"下载内容过短({len(blob)} bytes)，疑似错误响应")
        if blob.lstrip()[:1] == b"{":
            raise RuntimeError(f"下载内容疑似 JSON 错误: {blob[:160]!r}")
        dst = video_path(task)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        with tmp.open("wb") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
        st = dst.stat()
        rec["video"] = rel_video_path(task)
        rec["bytes"] = st.st_size
        rec["sha256"] = sha256_file(dst)
        rec["status"] = "succeeded"
        rec["t_done"] = time.time()
        rec["t_wall"] = (rec["t_done"] - rec["t_submit"]) if rec.get("t_submit") else 0.0
        rec["error"] = None
        rec["last_error"] = None
        rec["next_retry_ts"] = 0.0
        rec["attempts"] = 0
        save_task_record(task, rec)
        log(f"DL {task['config']} {task['video_name']} bytes={rec['bytes']} "
            f"sha256={rec['sha256'][:12]} wall={rec['t_wall']:.0f}s "
            f"endpoint={rec.get('endpoint', '?')}")
        return True
    except Exception as e:  # noqa: BLE001
        _mark_retryable_failure(rec, "download", repr(e)[:400])
        save_task_record(task, rec)
        log(f"DL-ERR {task['config']} {task['video_name']} {repr(e)[:140]}")
        return False


def _job_inflight(task: dict, rec: dict) -> bool:
    return (
        bool(rec.get("task_id"))
        and existing_video(task) is None
        and rec.get("status") != "failed_terminal" and rec.get("status") not in FAIL_STATUSES
    )


def _handle_failed_jobs(task: dict, rec: dict) -> None:
    """轮询到 failed/cancelled 后：保留 last_task_id，清空 task_id 以允许重提。"""
    status = rec.get("status")
    if status not in FAIL_STATUSES:
        return
    if existing_video(task) is not None:
        return
    task_id = rec.get("task_id")
    if task_id:
        rec["last_task_id"] = task_id
        rec["task_id"] = None
    rec["retry_count"] = int(rec.get("retry_count", 0)) + 1
    rec["attempts"] = int(rec.get("attempts", 0)) + 1
    if rec["attempts"] > MAX_RETRIES:
        rec["status"] = "failed_terminal"
    if rec["retry_count"] > MAX_RETRIES:
        rec["status"] = "failed_terminal"
        rec["error"] = rec.get("error") or rec.get("last_error") or "max retries exceeded"
        rec["last_error"] = rec["error"]
        rec["next_retry_ts"] = 0.0
        save_task_record(task, rec)
        log(f"TERMINAL {task['config']} {task['video_name']} {str(rec['error'])[:120]}")
        return
    rec["status"] = "retry_pending"
    rec["next_retry_ts"] = time.time() + backoff_seconds(rec["attempts"])
    save_task_record(task, rec)


# ---------------------------------------------------------------------------
# 主循环
# ---------------------------------------------------------------------------
def load_or_init_records() -> Dict[Tuple[str, str], dict]:
    records: Dict[Tuple[str, str], dict] = {}
    for t in TASKS:
        rec = normalize_record(t, load_task_record(t))
        p = existing_video(t)
        if p is not None:
            changed = backfill_from_video(t, rec, p, reason="local_nonempty_video")
            if changed or rec.get("status") != "succeeded":
                save_task_record(t, rec)
        records[(t["config"], t["video_name"])] = rec
    return records


def all_done(records: Dict[Tuple[str, str], dict]) -> bool:
    return all(existing_video(t) is not None for t in TASKS)


def run_worker() -> int:
    ensure_output_dirs()
    records = load_or_init_records()
    for c in CONFIG_ORDER:
        if any(t["config"] == c for t in TASKS):
            write_manifest(c, records)

    done_now = sum(1 for t in TASKS if existing_video(t) is not None)
    log(f"START worker: total={len(TASKS)} done={done_now} window={WINDOW}")

    while True:
        now = time.time()
        changed_done = 0

        # 0) 本地视频 resume：每轮先兜底
        for t in TASKS:
            rec = records[(t["config"], t["video_name"])]
            p = existing_video(t)
            if p is not None and rec.get("status") != "succeeded":
                if backfill_from_video(t, rec, p, reason="resume"):
                    if not STATUS_ONLY:
                        save_task_record(t, rec)
                changed_done += 1

        # 1) completed 但缺文件 -> 下载
        for t in TASKS:
            rec = records[(t["config"], t["video_name"])]
            if existing_video(t) is not None:
                continue
            if rec.get("task_id") and rec.get("status") in DONE_STATUSES:
                download_task(t, rec)

        # 2) 轮询活动任务
        for t in TASKS:
            rec = records[(t["config"], t["video_name"])]
            if existing_video(t) is not None:
                continue
            if not rec.get("task_id"):
                continue
            if rec.get("status") in DONE_STATUSES:
                continue
            if rec.get("status") in FAIL_STATUSES:
                continue
            if now < float(rec.get("next_poll_ts") or 0.0):
                continue
            poll_task(t, rec)

        # 3) 失败任务退避后重提
        for t in TASKS:
            rec = records[(t["config"], t["video_name"])]
            if existing_video(t) is not None:
                continue
            if rec.get("status") in FAIL_STATUSES:
                _handle_failed_jobs(t, rec)

        # 4) 滚动窗口补位（只对没有 task_id、没有视频、未终态的任务）
        inflight = sum(1 for t in TASKS if _job_inflight(t, records[(t["config"], t["video_name"])]))
        rate_limit_sleep = 0.0
        for t in TASKS:
            if inflight >= WINDOW:
                break
            rec = records[(t["config"], t["video_name"])]
            if existing_video(t) is not None:
                continue
            if rec.get("task_id"):
                continue
            if rec.get("status") == "failed_terminal":
                continue
            if int(rec.get("retry_count", 0)) > MAX_RETRIES:
                rec["status"] = "failed_terminal"
                rec["error"] = rec.get("error") or rec.get("last_error") or "max retries exceeded"
                save_task_record(t, rec)
                continue
            if time.time() < float(rec.get("next_retry_ts") or 0.0):
                continue
            try:
                submit_task(t, rec)
                inflight += 1
            except RateLimited as e:  # noqa: BLE001
                rec["last_error"] = f"rate_limited: {e}"[:600]
                rec["next_retry_ts"] = time.time() + e.retry_after
                save_task_record(t, rec)
                log(f"RATE-LIMITED {t['config']} {t['video_name']} sleep={e.retry_after:.0f}s")
                rate_limit_sleep = e.retry_after
                break
            except Exception as e:  # noqa: BLE001
                _mark_retryable_failure(rec, "submit", repr(e)[:400])
                save_task_record(t, rec)
                log(f"SUBMIT-ERR {t['config']} {t['video_name']} {repr(e)[:140]}")

        if rate_limit_sleep:
            # do not hammer the shared LB; let polling continue on next loop
            time.sleep(min(300.0, rate_limit_sleep))
            continue

        done = sum(1 for t in TASKS if existing_video(t) is not None)
        if done != done_now:
            log(f"PROGRESS {done}/{len(TASKS)} inflight={inflight}")
            done_now = done
        for c in CONFIG_ORDER:
            if any(t["config"] == c for t in TASKS):
                write_manifest(c, records)
        if all_done(records):
            log(f"ALL DONE {len(TASKS)}/{len(TASKS)}")
            return 0
        if any(rec.get("status") == "failed_terminal" for rec in records.values()):
            return 2
        time.sleep(LOOP_SLEEP)


# ---------------------------------------------------------------------------
# --dry-run / --status
# ---------------------------------------------------------------------------
def cmd_dry_run() -> int:
    """只打印将要提交的 任务，不调用任何网络。"""
    print(f"[DRY-RUN] tasks_file = {TASKS_PATH}")
    print(f"[DRY-RUN] host       = {SSH_HOST}")
    print(f"[DRY-RUN] endpoints  = {ENDPOINTS or (EP or '<unspecified>')}")
    print(f"[DRY-RUN] seed       = {SEED}  window = {WINDOW}")
    print(f"[DRY-RUN] output     = {SUBSET}/videos_<config>/<video_name>")
    print(f"[DRY-RUN] total      = {len(TASKS)} tasks")
    for i, t in enumerate(TASKS, 1):
        print(
            f"[DRY-RUN] {i:03d}/{len(TASKS)} config={t['config']} "
            f"steps={t['num_inference_steps']} video_name={t['video_name']} "
            f"prompt={t['prompt'][:70]!r}"
        )
    print(f"[DRY-RUN] complete: tasks={len(TASKS)} network_calls={NETWORK_CALLS}")
    return 0


def _status_record(task: dict) -> dict:
    rec = load_task_record(task)
    return rec if isinstance(rec, dict) else {}


def cmd_status() -> int:
    """只读本地日志/视频，不联网、不写文件。"""
    print(f"[STATUS] tasks_file = {TASKS_PATH}")
    print(f"[STATUS] subnet     = {SUBSET}")
    print(f"[STATUS] WINDOW     = {WINDOW}  endpoints(no call) = {ENDPOINTS or (EP or '<unspecified>')}")
    total = len(TASKS)
    total_done = total_running = total_failed = total_pending = 0
    for c in CONFIG_ORDER:
        ts = [t for t in TASKS if t["config"] == c]
        if not ts:
            continue
        done = running = failed = pending = 0
        for t in ts:
            p = existing_video(t)
            rec = _status_record(t)
            st = str(rec.get("status") or "")
            if p is not None:
                done += 1
            elif rec.get("task_id") and st not in FAIL_STATUSES and st != "failed_terminal":
                running += 1
            elif st in FAIL_STATUSES or st == "failed_terminal" or int(rec.get("retry_count", 0)) > MAX_RETRIES:
                failed += 1
            else:
                pending += 1
        mpath = manifest_path(c)
        mlines = 0
        if mpath.exists():
            try:
                with mpath.open("r", encoding="utf-8") as f:
                    mlines = sum(1 for line in f if line.strip())
            except OSError:
                mlines = -1
        print(
            f"[STATUS] {c:7s} total={len(ts):3d} done={done:3d} running={running:3d} "
            f"failed={failed:3d} pending={pending:3d} manifest_lines={mlines}"
        )
        total_done += done
        total_running += running
        total_failed += failed
        total_pending += pending
    print(
        f"[STATUS] TOTAL total={total} done={total_done} running={total_running} "
        f"failed={total_failed} pending={total_pending}"
    )
    print(f"[STATUS] network_calls={NETWORK_CALLS} (status 模式不会联网)")
    return 0


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def _default_root():
    env = os.environ.get("VBENCH2_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path.cwd().resolve()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="VBench-2.0 生成驱动（H3 兼容接口）"
    )
    ap.add_argument("--root", default=str(_default_root()),
                    help="工作区根目录，默认 VBENCH2_ROOT / 自动发现 %(default)s")
    ap.add_argument("--tasks", default=None,
                    help="任务文件路径，默认读取本次 scope.json 中的 task_file")
    ap.add_argument("--dry-run", action="store_true",
                    help="打印任务列表，全程离线")
    ap.add_argument("--status", action="store_true",
                    help="只读本地日志和视频，不联网（含不扫描端点）")
    ap.add_argument("--window", type=int, default=None,
                    help="覆盖滚动窗口（优先级 CLI > WINDOW env > 显式端点数量）")
    ap.add_argument("--host", default=os.environ.get("H3_SSH_HOST", ""),
                    help="ssh 主机（H3 服务所在），可选；省略时直接访问端点")
    ap.add_argument("--endpoint", action="append", default=None,
                    help="显式端点（可重复）；最高优先级，必须是活端点")
    ap.add_argument("--endpoints", default=None,
                    help="显式端点 CSV/空格列表；最高优先级")
    ap.add_argument("--model", default=os.environ.get("VBENCH2_GEN_MODEL"), help="H3 model ID")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    global DRY_RUN, STATUS_ONLY, WINDOW, POLL_INTERVAL, LOOP_SLEEP
    args = parse_args(argv)
    if args.dry_run and args.status:
        die("--dry-run 与 --status 不能同时使用")
    DRY_RUN = bool(args.dry_run)
    STATUS_ONLY = bool(args.status)
    POLL_INTERVAL = float(os.environ.get("POLL_INTERVAL", str(POLL_INTERVAL)))
    LOOP_SLEEP = float(os.environ.get("LOOP_SLEEP", str(LOOP_SLEEP)))

    root = Path(args.root).resolve()
    work = root / "vbench2_eval"
    if args.tasks:
        tasks_path = Path(args.tasks).resolve()
    elif (work / "scope.json").is_file():
        tasks_path = work / load_json_file(work / "scope.json")["task_file"]
    else:
        tasks_path = work / "tasks_subset8.json"
    init_config(tasks_path)
    global SSH_HOST, ENDPOINTS
    SSH_HOST = args.host
    configured = args.endpoint or args.endpoints or os.environ.get("H3_ENDPOINTS") or CFG.get("endpoints") or EP
    urls = configured if isinstance(configured, list) else re.split(r"[,\s]+", configured or "")
    ENDPOINTS = []
    for url in filter(None, urls):
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.query or parsed.fragment:
            die("Expected an explicit http(s) service endpoint")
        base = url.rstrip("/")
        ENDPOINTS.append(base if base.endswith("/v1/videos") else base + "/v1/videos")
    WINDOW = args.window if args.window is not None else int(os.environ.get("WINDOW", max(1, len(ENDPOINTS))))
    if WINDOW < 1:
        die("--window must be positive")
    if args.model:
        TPL["model"] = args.model

    if STATUS_ONLY:
        # local-only: never probe endpoints on --status
        return cmd_status()


    if DRY_RUN:
        return cmd_dry_run()

    if not TPL.get("model") or not ENDPOINTS:
        die("Specify the actual --model and --endpoint before generating.")
    identity_path = SUBSET / "generation_config.json"
    identity = {"model": TPL["model"], "payload": TPL, "task_file": TASKS_PATH.name}
    if identity_path.exists() and load_json_file(identity_path) != identity:
        die("Generation configuration changed. Use a new work directory.")
    atomic_write_json(identity_path, identity)
    log(f"真实生成模式：host={SSH_HOST} endpoints={ENDPOINTS} window={WINDOW}；"
        "按 Ctrl-C 可中断，已下载视频会 resume。")
    try:
        return run_worker()
    except KeyboardInterrupt:
        log("用户中断；已保存的任务日志可在下次运行时 resume。")
        return 130


if __name__ == "__main__":
    sys.exit(main())
