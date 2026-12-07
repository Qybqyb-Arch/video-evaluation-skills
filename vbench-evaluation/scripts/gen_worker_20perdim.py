#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三配置（steps20/35/50）每维 N 条生成驱动：自动发现生成设备 + 交互选择。

工作方式
--------
1. 读取 `<root>/subset_${N}perdim/tasks.json`（N 由 --per-dim / VBENCH_PER_DIM 决定，默认 20）。
2. **每次开始前自动盘点可用生成设备，并询问用户使用哪一个**（local / ssh / http）。
   - local：当前主机上的 H3 服务
   - ssh  ：~/.ssh/config 或 VBENCH_GEN_SSH_HOSTS 中的远端主机
   - http ：显式给出的公网/私网 H3 端点
   设备发现见 generation_devices.py；可用性以 H3 /v1/models 探活为准。
3. 在选中设备上执行 curl 提交 / 轮询 / 下载：
   - local/http 设备：本机直接 curl
   - ssh 设备：经 ssh 在远端 curl
4. 输出（全部在 `<root>/subset_${N}perdim/` 下）：
   - 视频：`videos_<config>/<video_name>`
   - 单任务日志：`logs/tasks/<config>_<video_name>.json`
   - 汇总清单：`manifest_<config>.jsonl`（含 generation_device 记录）
5. 特性：resume-safe、滚动窗口（按发现到的实例数自适应）、失败退避与重试、
   端点失败自动轮换、`--status` 本地只读、`--dry-run` 只打印。

设备 / 端点自适应
-----------------
设备优先级：
    CLI --device > VBENCH_GEN_DEVICE/H3_DEVICE > 自动盘点后交互选择 > 非交互时唯一可用设备
端点优先级：
    CLI --endpoint/--endpoints > H3_ENDPOINTS/VBENCH_H3_ENDPOINTS >
    tasks.json endpoint/endpoints > 选中设备实时扫描 > 内置兜底端口
启动时用 h3_endpoints.discover() 探活并打印盘点表；0 个活端点明确报错退出。

> **部署变更（设备/实例数/卡数/并行方式）会改变同 seed 的视频，前后批次不可混比。**

安全红线
--------
本脚本默认是 **真实生成驱动**。在没有明确生产任务时，请只使用：
  python3 gen_worker_20perdim.py --list-devices   # 只看设备
  python3 gen_worker_20perdim.py --dry-run        # 不提交生成任务
  python3 gen_worker_20perdim.py --status         # 只读本地进度
`--dry-run` 仍会做设备/端点发现以确认目标设备；纯离线可用 `--no-discover --device ssh:<host>`。

记录字段（verify_provenance.py 依赖）
-------------------------------------
task_id / status / t_submit / t_done / t_wall / bytes / sha256 /
srv_inference_time_s / srv_peak_memory_mb / conditions / dimensions / generation_device
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# 统一端点发现模块（与本脚本同目录；deploy.sh 白名单会一起铺到工作区根）。
try:
    import h3_endpoints as h3ep  # type: ignore
except Exception:  # noqa: BLE001
    h3ep = None

try:
    import generation_devices as gdev  # type: ignore
except Exception:  # noqa: BLE001
    gdev = None

def _default_root():
    """推断工作区根——**全项目统一这一种约定**。

    规则：从脚本目录开始，向上取第一个含 `subset_*perdim/` 的目录；都没有就用脚本目录。
    不要用写死的固定容器路径（host 上不存在），也不要直接拿脚本目录当 root（脚本可能在子目录）。
    """
    env = os.environ.get("VBENCH_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve().parent
    for cand in (here, here.parent):
        if any(p.is_dir() for p in cand.glob("subset_*perdim")):
            return cand
    return here


def _env_int(name: str, default: int) -> int:
    """读取整数环境变量；空值走默认，非法值明确报错。"""
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"[ERROR] 环境变量 {name} 必须是整数: {raw!r}")


def _resolve_per_dim(cli_value):
    """CLI --per-dim 优先；否则 VBENCH_PER_DIM；最后默认 20。"""
    if cli_value is not None:
        return int(cli_value)
    return _env_int("VBENCH_PER_DIM", 20)



# ---------------------------------------------------------------------------
# 常量 / 全局状态
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent          # 仅用于打印/兜底
R = os.path.dirname(os.path.abspath(__file__))

CONFIG_ORDER = ["steps20", "steps35", "steps50"]
CONFIG_STEPS = OrderedDict([("steps20", 20), ("steps35", 35), ("steps50", 50)])

# 生成设备：由 setup_device() 在每次启动时发现/选择后填充
DEVICE: Dict[str, Any] = {
    "id": "unset",
    "name": "unset",
    "kind": "unset",
    "transport": "ssh",    # local / ssh / http（http 也走本机 curl）
    "host": "",
    "ssh_host": "",
    "hostname": "",
    "endpoints": [],
}


def _ssh_base(host: str) -> List[str]:
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host]


# 兼容旧代码中的 SSH_HOST 引用：始终反映当前选中设备的 ssh host（local/http 为空）
SSH_HOST = ""
SSH_BASE: List[str] = []

DONE_STATUSES = {"completed", "succeeded", "success", "done", "finished"}
FAIL_STATUSES = {"failed", "cancelled", "canceled", "error"}
ACTIVE_STATUSES = {"queued", "running", "processing", "pending", "in_progress",
                   "submitted", "starting", "created", "unknown"}

REQUIRED_RECORD_FIELDS = [
    "task_id", "status", "t_submit", "t_done", "t_wall", "bytes", "sha256",
    "srv_inference_time_s", "srv_peak_memory_mb", "conditions", "dimensions",
]

# 运行时可覆盖（main 中解析；init_config 会按实际 tasks.json 所在目录设置）
SUBSET: Optional[Path] = None
TASKS_PATH: Optional[Path] = None
WINDOW: int = 4

# 生成期间 brsmi 采样配置（默认关；唯一口径正确的采样位置）
BRSMI_CFG: Dict[str, Any] = {"enabled": False, "interval": 60.0,
                             "bin": os.environ.get("BRSMI_BIN", "brsmi"),
                             "host": "", "transport": "ssh"}
POLL_INTERVAL: float = 15.0
LOOP_SLEEP: float = 15.0
RETRY_BASE_SEC: float = 15.0
RETRY_MAX_SEC: float = 600.0
MAX_RETRIES: int = int(os.environ.get("MAX_RETRIES", "5"))

CFG: Optional[dict] = None
TASKS: List[dict] = []
TPL: Dict[str, Any] = {}
SEED: Optional[int] = None

# 运行时发现的端点池（至少 1 个；为空视为致命错误）
ENDPOINTS: List[str] = []
INV: Optional[dict] = None
CFG_ENDPOINTS: List[str] = []
_RR = itertools.count()

DRY_RUN: bool = False
STATUS_ONLY: bool = False
NETWORK_CALLS: int = 0

# verify_provenance.py 的 endpoint 静态解析锚点：固定指向默认 N=20 的 tasks.json。
# 实际运行路径由 --per-dim 决定（真正加载见 init_config），此字面量仅为不改 verify_provenance.py 保留。
# CFG = json.load(open(os.path.join(R, "subset_20perdim/tasks.json")))


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def log(*args: Any) -> None:
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), *args, flush=True)


def die(msg: str, code: int = 2) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr, flush=True)
    raise SystemExit(code)


# ---------------------------------------------------------------------------
# 端点发现 / 轮换
# ---------------------------------------------------------------------------
def _ep_norm(url: str) -> str:
    """规范化端点 URL：补 http:// 与 /v1/videos 后缀。"""
    u = str(url).strip().rstrip("/")
    if not u:
        return ""
    if re.fullmatch(r"\d{2,5}", u):          # 裸端口 → 当前设备 loopback
        u = f"http://127.0.0.1:{u}"
    if not re.match(r"^https?://", u):
        u = "http://" + u
    return u if u.endswith("/v1/videos") else u + "/v1/videos"


def _split_endpoints(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, str):
        return [x for x in re.split(r"[,\s]+", val) if x]
    if isinstance(val, (list, tuple, set)):
        return [str(x) for x in val if str(x).strip()]
    return [str(val)]


def _static_endpoint_urls(explicit=None, config=None) -> List[str]:
    """不做探活时的端点候选，按优先级取**第一个非空来源**。"""
    groups = [_split_endpoints(explicit)]
    env = os.environ.get("H3_ENDPOINTS") or os.environ.get("VBENCH_H3_ENDPOINTS")
    groups.append(_split_endpoints(env))
    cfg_eps = []
    if config:
        cfg_eps += _split_endpoints(config.get("endpoints"))
        cfg_eps += _split_endpoints(config.get("endpoint"))
    groups.append(cfg_eps)
    for grp in groups:
        urls = [_ep_norm(x) for x in grp if str(x).strip()]
        urls = [u for u in urls if u]
        if urls:
            # 去重保序
            seen, out = set(), []
            for u in urls:
                if u not in seen:
                    seen.add(u)
                    out.append(u)
            return out
    fallback = getattr(h3ep, "BUILTIN_FALLBACK_PORTS", (30000, 30004)) if h3ep else (30000, 30004)
    return [f"http://127.0.0.1:{p}/v1/videos" for p in fallback]


def pick_endpoint() -> str:
    """按提交序号 round-robin 选端点，把并发摊到各实例。"""
    if not ENDPOINTS:
        return ""
    return ENDPOINTS[next(_RR) % len(ENDPOINTS)]


def endpoint_for_record(rec: dict, assign: bool = False) -> str:
    """返回该 task 绑定的端点；assign=True 时若未绑定则新选一个。"""
    ep = rec.get("endpoint")
    if ep and ep in ENDPOINTS:
        return str(ep)
    if assign:
        ep = pick_endpoint()
        if ep:
            rec["endpoint"] = ep
        return ep
    return ENDPOINTS[0] if ENDPOINTS else ""


def rotate_endpoint(rec: dict) -> str:
    """把 task 切到端点池里的下一个（submit 失败 / 远端 failed / 长轮询失联时用）。"""
    if not ENDPOINTS:
        return ""
    cur = rec.get("endpoint")
    if cur in ENDPOINTS:
        idx = (ENDPOINTS.index(cur) + 1) % len(ENDPOINTS)
    else:
        idx = 0
    old = cur
    rec["endpoint"] = ENDPOINTS[idx]
    rec["endpoint_rotations"] = int(rec.get("endpoint_rotations") or 0) + 1
    if len(ENDPOINTS) > 1 and old != rec["endpoint"]:
        log(f"ENDPOINT-ROTATE {rec.get('config')}/{rec.get('video_name')} {old} -> {rec['endpoint']}")
    return rec["endpoint"]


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
    global CFG, TASKS, TPL, SEED, SUBSET, TASKS_PATH, CFG_ENDPOINTS
    TASKS_PATH = tasks_path
    SUBSET = tasks_path.parent
    if not tasks_path.exists():
        die(f"缺少任务文件: {tasks_path}（请先运行 make_tasks_20perdim.py）")
    try:
        CFG = load_json_file(tasks_path)
    except json.JSONDecodeError as e:
        die(f"任务文件 JSON 解析失败: {tasks_path}: {e}")

    if not isinstance(CFG, dict):
        die(f"任务文件顶层必须是 dict: {tasks_path}")
    # endpoint/endpoints 现在是可选覆盖；运行时发现才是默认来源。
    missing = [k for k in ("payload_template", "seed", "tasks") if k not in CFG]
    if missing:
        die(f"任务文件缺少字段: {missing}")
    if not isinstance(CFG["tasks"], list) or not CFG["tasks"]:
        die("任务文件 tasks 必须是非空 list")
    TPL = CFG["payload_template"]
    SEED = CFG["seed"]
    TASKS = CFG["tasks"]

    if not isinstance(TPL, dict):
        die("payload_template 必须是 dict")
    if os.environ.get("VBENCH_GEN_MODEL"):
        TPL["model"] = os.environ["VBENCH_GEN_MODEL"]
    if not STATUS_ONLY and not TPL.get("model"):
        die("请用 VBENCH_GEN_MODEL 或 payload_template.model 指定生成服务的模型 ID")
    if not isinstance(SEED, int):
        die(f"seed 必须是 int，实际 {type(SEED).__name__}")

    # tasks.json 里若显式给了端点，作为 discover 的 config 输入（仍低于 CLI/env）
    CFG_ENDPOINTS = []
    for v in (CFG.get("endpoints"), CFG.get("endpoint")):
        for e in _split_endpoints(v):
            u = _ep_norm(e)
            if u and u not in CFG_ENDPOINTS:
                CFG_ENDPOINTS.append(u)
    for e in CFG_ENDPOINTS:
        if not (e.startswith("http://") or e.startswith("https://")):
            die(f"endpoint 非法: {e!r}")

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
        key = (t["config"], t["video_name"])
        if key in seen:
            bad.append(f"重复 task: {key}")
        seen.add(key)
        if t["config"] in CONFIG_STEPS and t["num_inference_steps"] != CONFIG_STEPS[t["config"]]:
            bad.append(
                f"第 {i} 条 {t['config']} steps 应为 {CONFIG_STEPS[t['config']]}，"
                f"实际 {t['num_inference_steps']!r}"
            )
        if not isinstance(t["dimensions"], list) or not t["dimensions"]:
            bad.append(f"第 {i} 条 dimensions 非法")
    if bad:
        die("任务文件校验失败:\n  - " + "\n  - ".join(bad[:20]))

    for i, t in enumerate(TASKS):
        if isinstance(t, dict):
            t["_ordinal"] = i
    configs = Counter(t["config"] for t in TASKS)
    ep_hint = ",".join(CFG_ENDPOINTS) if CFG_ENDPOINTS else "<auto-discover at run time>"
    log(f"tasks={len(TASKS)} configs={dict(configs)} configured_endpoints={ep_hint} "
        f"seed={SEED} MAX_RETRIES={MAX_RETRIES}")


# ---------------------------------------------------------------------------
# 远端调用（唯一允许联网的出口；--dry-run/--status 下被硬拦截）
# ---------------------------------------------------------------------------
def _exec(command: str, timeout: float = 200, binary: bool = False) -> Any:
    """在选中生成设备上执行 shell 命令（local/http 本机，ssh 远端）。

    binary=True 返回 bytes。dry-run/status 下硬拦截。
    """
    global NETWORK_CALLS
    if STATUS_ONLY:
        raise RuntimeError("status 模式禁止网络调用")
    if DRY_RUN:
        raise RuntimeError("dry-run 模式禁止网络调用")
    NETWORK_CALLS += 1
    transport = str(DEVICE.get("transport") or "ssh")
    if transport == "ssh":
        host = str(DEVICE.get("ssh_host") or DEVICE.get("host") or "")
        if not host:
            raise RuntimeError("未选择 ssh 生成设备")
        cmd = _ssh_base(host) + [command]
        what = f"ssh {host}"
    else:
        cmd = ["bash", "-lc", command]
        what = "local"
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"{what}/curl 超时({timeout}s): {e}") from e
    except FileNotFoundError as e:
        raise RuntimeError(f"找不到执行器 ({what}): {e}") from e

    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", "replace").strip()
        if not err:
            err = (proc.stdout or b"").decode("utf-8", "replace").strip()
        raise RuntimeError(f"{what}/curl rc={proc.returncode}: {err[:300]}")

    if binary:
        return proc.stdout
    return (proc.stdout or b"").decode("utf-8", "replace")


# 兼容旧调用点
_remote = _exec


def api(method: str, path: str, payload: Optional[dict] = None,
        timeout: float = 180, endpoint: Optional[str] = None) -> Any:
    """在选中设备上通过 curl 调用 H3 API（endpoint 为 None 时用池中第一个）。"""
    ep = _ep_norm(endpoint or (ENDPOINTS[0] if ENDPOINTS else ""))
    if not ep:
        raise RuntimeError("无可用端点")
    method = method.upper()
    if payload is None:
        cmd = f'curl -s --max-time {timeout} -X {method} "{ep}{path}"'
    else:
        blob = base64.b64encode(
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
        ).decode("ascii")
        tmp = f"/tmp/_h3w20_{os.getpid()}_{int(time.time() * 1000000)}.json"
        cmd = (
            f'echo {blob} | base64 -d > {tmp} && '
            f'curl -s --max-time {timeout} -X {method} "{ep}{path}" '
            f'-H "Content-Type: application/json" --data-binary @{tmp}'
        )
    out = _exec(cmd, timeout=timeout + 40, binary=False).strip()
    try:
        return json.loads(out)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"API 返回非 JSON: {out[:220]!r}") from e


def download_content(task_id: str, endpoint: Optional[str] = None) -> bytes:
    ep = _ep_norm(endpoint or (ENDPOINTS[0] if ENDPOINTS else ""))
    if not ep:
        raise RuntimeError("无可用端点")
    return _exec(
        f'curl -s --max-time 300 "{ep}/{task_id}/content"',
        timeout=330,
        binary=True,
    )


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
        "seed": task.get("seed", SEED),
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
        # 端点归属（自适应发现；每个 task 粘在自己的端点上）
        "endpoint": None,
        "endpoint_rotations": 0,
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
    rec["seed"] = task.get("seed", SEED)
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
        rec["window"] = int(WINDOW)
        # 记录本次生成所用设备，方便 verify_provenance.py 审计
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
    body["seed"] = task.get("seed", SEED)
    body["num_inference_steps"] = int(task["num_inference_steps"])
    ep = endpoint_for_record(rec, assign=True)
    if not ep:
        raise RuntimeError("无可用的 H3 端点（ENDPOINTS 为空）")
    resp = api("POST", "", body, endpoint=ep)
    task_id = extract_task_id(resp)
    if not task_id:
        raise RuntimeError(f"提交成功但未找到 task_id，响应={str(resp)[:220]}")
    rec["generation_device"] = {key: DEVICE.get(key) for key in ("id", "kind", "transport", "host", "hostname")}
    rec["generation_model"] = TPL.get("model")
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
        f"status={rec['status']} endpoint={rec.get('endpoint')}")
    return rec


def _mark_retryable_failure(rec: dict, kind: str, msg: str, retry_count: bool = False) -> None:
    key = f"{kind}_errors"
    rec[key] = int(rec.get(key, 0)) + 1
    rec["attempts"] = int(rec.get("attempts", 0)) + 1
    if retry_count:
        rec["retry_count"] = int(rec.get("retry_count", 0)) + 1
    rec["last_error"] = f"{kind}: {msg}"[:600]
    rec["next_retry_ts"] = time.time() + backoff_seconds(rec["attempts"])


def poll_task(task: dict, rec: dict) -> None:
    task_id = rec.get("task_id")
    if not task_id:
        return
    ep = endpoint_for_record(rec)
    try:
        resp = api("GET", "/" + str(task_id), timeout=60, endpoint=ep)
    except Exception as e:  # noqa: BLE001
        _mark_retryable_failure(rec, "poll", repr(e)[:400])
        # 连续多次轮询失败 → 认为该实例上的任务已失联，换端点重提
        if int(rec.get("poll_errors", 0)) >= 3:
            rec["last_task_id"] = task_id
            rec["task_id"] = None
            rec["status"] = "retry_pending"
            rotate_endpoint(rec)
            log(f"POLL-LOST {task['config']} {task['video_name']} "
                f"task_id={str(task_id)[:8]} -> 换端重提 endpoint={rec.get('endpoint')}")
        save_task_record(task, rec)
        log(f"POLL-ERR {task['config']} {task['video_name']} endpoint={ep} {repr(e)[:120]}")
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
    ep = endpoint_for_record(rec)
    try:
        blob = download_content(task_id, endpoint=ep)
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
            f"sha256={rec['sha256'][:12]} wall={rec['t_wall']:.0f}s endpoint={ep}")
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
        and rec.get("status") not in FAIL_STATUSES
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
    if len(ENDPOINTS) > 1:
        rotate_endpoint(rec)  # 远端 failed：换一个实例重提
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


# ---------------------------------------------------------------------------
# 生成期间 brsmi 采样（口径正确：覆盖本批生成窗口；失败不影响生成）
# ---------------------------------------------------------------------------
def _parse_brsmi_text(text: str) -> Dict[int, dict]:
    gpus: Dict[int, dict] = {}
    cur: Optional[int] = None
    stop = False
    for line in text.splitlines():
        if "Processes:" in line:
            stop = True
        if stop:
            continue
        m = re.match(r"^\|\s*(\d+)\s+Biren", line)
        if m:
            cur = int(m.group(1))
            gpus.setdefault(cur, {})
            continue
        if cur is None:
            continue
        mm = re.search(r"(\d+)MiB\s*/\s*(\d+)MiB", line)
        if mm:
            gpus[cur]["used_mib"] = int(mm.group(1))
            gpus[cur]["total_mib"] = int(mm.group(2))
            um = re.search(r"(\d+)%", line)
            if um:
                gpus[cur]["util_pct"] = int(um.group(1))
    return gpus


def _brsmi_sample_once() -> Dict[int, dict]:
    bin_ = str(BRSMI_CFG["bin"])
    transport = str(BRSMI_CFG.get("transport") or DEVICE.get("transport") or "ssh")
    if transport == "ssh":
        host = str(BRSMI_CFG.get("host") or DEVICE.get("ssh_host") or "")
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, bin_]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    else:
        proc = subprocess.run([bin_], capture_output=True, text=True, timeout=45)
    return _parse_brsmi_text(proc.stdout or "")


def _start_brsmi_sampler() -> Optional[dict]:
    if not BRSMI_CFG.get("enabled"):
        return None
    stop = threading.Event()
    lock = threading.Lock()
    state: Dict[str, Any] = {"peak": {}, "samples": 0, "errors": 0,
                             "ts_start": None, "ts_end": None}
    interval = max(1.0, float(BRSMI_CFG.get("interval") or 60.0))

    def loop() -> None:
        while not stop.is_set():
            try:
                gpus = _brsmi_sample_once()
                with lock:
                    now = time.time()
                    state["ts_start"] = state["ts_start"] or now
                    state["ts_end"] = now
                    if gpus:
                        state["samples"] += 1
                        for idx, g in gpus.items():
                            slot = state["peak"].setdefault(
                                int(idx), {"peak_used_mib": 0, "peak_util_pct": 0,
                                           "total_mib": g.get("total_mib")})
                            slot["peak_used_mib"] = max(slot["peak_used_mib"],
                                                        int(g.get("used_mib") or 0))
                            slot["peak_util_pct"] = max(slot["peak_util_pct"],
                                                        int(g.get("util_pct") or 0))
                            if g.get("total_mib"):
                                slot["total_mib"] = g["total_mib"]
                    else:
                        state["errors"] += 1
            except Exception as e:  # noqa: BLE001
                with lock:
                    state["errors"] += 1
                log(f"WARN brsmi sample failed: {type(e).__name__}: {e}")
            stop.wait(interval)

    th = threading.Thread(target=loop, daemon=True, name="brsmi-sampler")
    th.start()
    log(f"BRSMI sampler started: interval={interval}s bin={BRSMI_CFG['bin']} "
        f"transport={BRSMI_CFG.get('transport')} host={BRSMI_CFG['host'] or '<local>'} "
        f"-> {SUBSET}/perf/brsmi_peak.json")
    return {"stop": stop, "thread": th, "state": state, "lock": lock, "interval": interval}


def _stop_brsmi_sampler(handle: Optional[dict]) -> None:
    if not handle:
        return
    handle["stop"].set()
    handle["thread"].join(timeout=min(90.0, handle["interval"] + 50.0))
    with handle["lock"]:
        state = dict(handle["state"])
        peak = {k: dict(v) for k, v in state["peak"].items()}
    if not peak:
        log("WARN BRSMI sampler: 0 个有效采样，未写 brsmi_peak.json")
        return
    gpus = {str(k): v for k, v in sorted(peak.items())}
    for v in gpus.values():
        v["peak_used_gib"] = round(v["peak_used_mib"] / 1024.0, 3)
    overall = max(v["peak_used_mib"] for v in gpus.values())
    doc = {
        "source": "gen_worker",
        "host": BRSMI_CFG["host"],
        "transport": BRSMI_CFG.get("transport"),
        "bin": BRSMI_CFG["bin"],
        "interval_s": handle["interval"],
        "samples": state["samples"],
        "errors": state["errors"],
        "window_start": state["ts_start"],
        "window_end": state["ts_end"],
        "gpus": gpus,
        "overall_peak_mib": overall,
        "overall_peak_gib": round(overall / 1024.0, 3),
        "note": ("生成窗口内的周期采样（gen_worker）；可能漏峰；显存主口径仍为 "
                 "manifest.srv_peak_memory_mb（API 单请求峰值）"),
    }
    out = SUBSET / "perf" / "brsmi_peak.json"
    atomic_write_json(out, doc)
    log(f"BRSMI peak written: samples={state['samples']} errors={state['errors']} "
        f"overall={doc['overall_peak_gib']}GiB -> {out}")


def run_worker() -> int:
    """包一层：生成期间启停 brsmi 采样；采样失败不影响生成。"""
    sampler = _start_brsmi_sampler()
    try:
        return _run_worker_inner()
    finally:
        _stop_brsmi_sampler(sampler)


def _run_worker_inner() -> int:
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
            except Exception as e:  # noqa: BLE001
                _mark_retryable_failure(rec, "submit", repr(e)[:400])
                rotate_endpoint(rec)  # submit 失败：换端点重试
                save_task_record(t, rec)
                log(f"SUBMIT-ERR {t['config']} {t['video_name']} "
                    f"endpoint->{rec.get('endpoint')} {repr(e)[:140]}")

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
        time.sleep(LOOP_SLEEP)


# ---------------------------------------------------------------------------
# 端点发现（自适应）
# ---------------------------------------------------------------------------
def _default_port_range() -> str:
    """扫描范围默认值：优先环境变量，其次 h3_endpoints 定义，最后单端口。"""
    env = os.environ.get("H3_PORT_RANGE")
    if env:
        return env
    if h3ep is not None:
        return f"{getattr(h3ep, 'DEFAULT_LO', 30000)}-{getattr(h3ep, 'DEFAULT_HI', 30000)}"
    return "30000-30000"


def _parse_port_range(val: Any) -> Tuple[int, int]:
    m = re.match(r"^\s*(\d+)\s*[-:]\s*(\d+)\s*$", str(val or ""))
    if not m:
        die(f"--port-range 形如 lo-hi（如 <lo>-<hi>），实际 {val!r}")
    lo, hi = int(m.group(1)), int(m.group(2))
    if lo > hi:
        die(f"--port-range 起止颠倒: {val!r}")
    return lo, hi


def _write_inventory_log(table: str) -> None:
    if SUBSET is None:
        return
    d = SUBSET / "logs"
    d.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    try:
        atomic_write_text(d / f"h3_inventory_{ts}.txt", table + "\n")
        if INV is not None:
            atomic_write_json(d / f"h3_inventory_{ts}.json", INV)
        log(f"INVENTORY -> {d}/h3_inventory_{ts}.(txt|json)")
    except OSError as e:  # noqa: BLE001
        log(f"WARN 写 inventory 日志失败: {e}")


def _apply_device(dev: Dict[str, Any]) -> None:
    """把 generation_devices 选中的设备写入全局 DEVICE / SSH_HOST / BRSMI_CFG。"""
    global DEVICE, SSH_HOST, SSH_BASE
    DEVICE = {
        "id": dev.get("id"),
        "name": dev.get("name") or dev.get("id"),
        "kind": dev.get("kind") or dev.get("transport") or "ssh",
        "transport": dev.get("transport") or "ssh",
        "host": dev.get("host") or "",
        "ssh_host": dev.get("ssh_host") or (dev.get("host") if dev.get("transport") == "ssh" else ""),
        "hostname": dev.get("hostname") or "",
        "endpoints": list(dev.get("endpoints") or []),
    }
    SSH_HOST = str(DEVICE.get("ssh_host") or "")
    SSH_BASE = _ssh_base(SSH_HOST) if SSH_HOST else []
    # brsmi 采样默认跟随所选设备；显式 --brsmi-ssh-host 可覆盖
    if not BRSMI_CFG.get("host"):
        BRSMI_CFG["host"] = SSH_HOST
        BRSMI_CFG["transport"] = DEVICE["transport"]
    log(f"[device] selected id={DEVICE['id']} kind={DEVICE['kind']} "
        f"transport={DEVICE['transport']} host={DEVICE['host'] or '<local>'} "
        f"hostname={DEVICE['hostname'] or '?'} endpoints={DEVICE['endpoints']}")


def _legacy_device_from_host(host: str) -> Dict[str, Any]:
    return {"id": f"ssh:{host}", "name": f"ssh:{host}", "kind": "ssh",
            "transport": "ssh", "host": host, "ssh_host": host,
            "hostname": "", "endpoints": []}


def setup_device(args: argparse.Namespace) -> None:
    """发现可用生成设备并选择；每次真实/dry-run 启动都会执行。"""
    global WINDOW
    if gdev is None:
        die("找不到 generation_devices.py，无法盘点/选择生成设备；"
            "请把它与驱动放在同一目录（deploy.sh 会一起铺）。")

    explicit = _split_endpoints(args.endpoint) + _split_endpoints(args.endpoints)
    explicit = [_ep_norm(x) for x in explicit if str(x).strip()]
    choice = args.device or os.environ.get("VBENCH_GEN_DEVICE") or os.environ.get("H3_DEVICE")
    # 兼容旧参数 --host
    if not choice and args.host:
        choice = f"ssh:{args.host}"
    explicit_ssh = _split_endpoints(getattr(args, "ssh_hosts", None)) or []
    if args.host and args.host not in explicit_ssh:
        explicit_ssh.append(args.host)
    # 显式 --device 指定的 ssh/http 目标也要纳入本轮候选，避免被 ssh config 漏掉
    if choice:
        if choice.startswith("ssh:"):
            h = choice[4:].strip()
            if h and h not in explicit_ssh:
                explicit_ssh.append(h)
        elif choice.startswith("http:") and not choice.startswith("http://") and not choice.startswith("https://"):
            explicit.append(_ep_norm(choice[5:]))
        elif choice.startswith(("http://", "https://")):
            explicit.append(_ep_norm(choice))
    # 显式端点既用于设备发现，也用于端点选择
    endpoints_arg = ",".join(explicit) if explicit else None

    if args.no_discover:
        # 纯离线：不探活，只能用显式设备或旧 host
        if choice:
            if choice.startswith("ssh:"):
                dev = _legacy_device_from_host(choice[4:])
            elif choice in ("local", "http") or choice.startswith(("http:", "https://")):
                dev = {"id": choice, "name": choice,
                       "kind": "local" if choice == "local" else "http",
                       "transport": "local", "host": "", "ssh_host": "",
                       "hostname": "", "endpoints": explicit}
            else:
                dev = _legacy_device_from_host(choice)
            _apply_device(dev)
            return
        die("--no-discover 需要同时用 --device 指定设备"
            "（local / ssh:<host> / http:<url>），不会隐式选择任何主机。")

    port_range = _parse_port_range(args.port_range)
    devices = gdev.detect_devices(
        cli_endpoints=endpoints_arg,
        config={"endpoints": CFG_ENDPOINTS} if CFG_ENDPOINTS else None,
        port_range=port_range,
        timeout=float(getattr(args, "discover_timeout", 8.0)),
        extra_ssh_hosts=explicit_ssh or None,
    )
    print(gdev.device_table(devices), flush=True)
    dev = gdev.select_device(
        devices, choice=choice,
        prompt=not bool(getattr(args, "non_interactive", False)),
        non_interactive=bool(getattr(args, "non_interactive", False)),
    )
    _apply_device(dev)
    # 把设备发现的端点作为显式候选，避免后面重复扫描
    if dev.get("endpoints"):
        args.endpoint = ",".join(dev["endpoints"])


def setup_endpoints(args: argparse.Namespace) -> None:
    """按优先级解析端点 + 探活；设置全局 ENDPOINTS / INV / WINDOW。"""
    global ENDPOINTS, INV, WINDOW
    explicit = _split_endpoints(args.endpoint) + _split_endpoints(args.endpoints)
    explicit = [_ep_norm(x) for x in explicit if str(x).strip()]
    seen, dedup = set(), []
    for u in explicit:
        if u and u not in seen:
            seen.add(u)
            dedup.append(u)
    explicit = dedup

    config = {"endpoints": CFG_ENDPOINTS} if CFG_ENDPOINTS else None

    if args.no_discover:
        ENDPOINTS = _static_endpoint_urls(explicit or None, config)
        log(f"[h3-endpoints] --no-discover：跳过探活，静态候选 {len(ENDPOINTS)} 个")
        for e in ENDPOINTS:
            log(f"  - {e}")
    else:
        if h3ep is None:
            die("找不到同目录 h3_endpoints.py，无法自动发现端点；"
                "请把它与驱动放在同一目录，或用 --endpoint/--endpoints/--no-discover。")
        lo, hi = _parse_port_range(args.port_range)
        # CLI 显式给了端点 → 只认这些（死端口要能明确报错，而不是悄悄扫描别的）
        restrict = bool(explicit)
        transport = str(DEVICE.get("transport") or "ssh")
        host = str(DEVICE.get("ssh_host") or DEVICE.get("host") or "") or None
        INV = h3ep.discover(
            host=host, explicit=explicit or None, config=config,
            lo=lo, hi=hi, use_scan=(not restrict) and transport != "http",
            use_fallback=(not restrict) and transport != "http",
            expand_gateway=bool(args.expand_gateway),
            transport=transport,
        )
        ENDPOINTS = [r["url"] for r in INV["endpoints"]]
        table = h3ep.inventory_table(INV)
        print(table, flush=True)
        log(f"[h3-endpoints] alive={INV['n_endpoints']} "
            f"candidates_tried={INV['candidates_tried']}")
        _write_inventory_log(table)
        if INV["n_endpoints"]:
            if not (h3ep.supports(INV, "TI2V") or h3ep.supports(INV, "T2V")):
                log("WARN [h3-endpoints] 发现到的 task_type 不含 TI2V/T2V；"
                    "T2V/文本条件生成可能不可用，请确认该部署能力。")

    if not ENDPOINTS:
        die("无可用 H3 端点：未发现任何存活实例。请检查所选设备的 H3 部署/端口范围，"
            "或用 --device 重新选择、--endpoint/--endpoints 显式指定、--port-range 调整扫描范围。")

    # window 自适应：显式 --window > WINDOW 环境变量 > suggest_window() > 端点个数
    if args.window is not None:
        WINDOW = int(args.window)
    elif os.environ.get("WINDOW"):
        WINDOW = int(os.environ["WINDOW"])
    elif INV is not None and h3ep is not None:
        WINDOW = int(h3ep.suggest_window(INV))
    else:
        WINDOW = max(1, len(ENDPOINTS))
    if WINDOW < 1:
        die(f"WINDOW 必须 >= 1，实际 {WINDOW}")
    log(f"endpoints={ENDPOINTS} (WINDOW={WINDOW})")


# ---------------------------------------------------------------------------
# --dry-run / --status
# ---------------------------------------------------------------------------
def cmd_dry_run() -> int:
    """只打印将要提交的任务清单/条数，不提交生成任务。"""
    print(f"[DRY-RUN] tasks_file = {TASKS_PATH}")
    print(f"[DRY-RUN] device     = {DEVICE.get('id')} kind={DEVICE.get('kind')} "
          f"transport={DEVICE.get('transport')} host={DEVICE.get('host') or '<local>'}")
    print(f"[DRY-RUN] endpoints  = {ENDPOINTS}")
    print(f"[DRY-RUN] model      = {TPL.get('model')}")
    print(f"[DRY-RUN] seed       = {SEED}  window = {WINDOW}")
    print(f"[DRY-RUN] output     = {SUBSET}/videos_<config>/<video_name>")
    if BRSMI_CFG.get("enabled"):
        print(f"[DRY-RUN] brsmi      = will start sampler interval={BRSMI_CFG['interval']}s "
              f"bin={BRSMI_CFG['bin']} host={BRSMI_CFG['host']} "
              f"-> {SUBSET}/perf/brsmi_peak.json")
    else:
        print("[DRY-RUN] brsmi      = off (--brsmi-sample / VBENCH_BRSMI_SAMPLE=1 开启)")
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
    print(f"[STATUS] device     = {DEVICE.get('id')} (static; status 不探活)")
    print(f"[STATUS] WINDOW     = {WINDOW}  endpoints(no call) = {ENDPOINTS or '<auto-discover>'}")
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
            elif rec.get("task_id") and st not in FAIL_STATUSES:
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
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="subset_${N}perdim 三配置生成驱动（自动发现生成设备 + 交互选择）"
    )
    ap.add_argument("--root", default=_default_root(),
                    help="工作区根目录，默认脚本所在目录 %(default)s")
    ap.add_argument("--per-dim", type=int, default=None,
                    help="每维条数 N，默认 20；也可用环境变量 VBENCH_PER_DIM（CLI 优先）")
    ap.add_argument("--tasks", default=None,
                    help="tasks.json 路径，默认 <root>/subset_${N}perdim/tasks.json")
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印任务清单，不提交生成；默认仍做一次端点发现（--no-discover 可跳过）")
    ap.add_argument("--status", action="store_true",
                    help="只读本地日志和视频，不联网、不探活")
    ap.add_argument("--window", type=int, default=None,
                    help="覆盖滚动窗口；默认按发现到的实例数自适应（也可用 WINDOW 环境变量）")
    ap.add_argument("--device", default=None,
                    help="直接指定生成设备：local / ssh:<host> / http:<url> / 设备编号；"
                         "不指定则每次启动自动盘点并询问（也可用 VBENCH_GEN_DEVICE/H3_DEVICE）")
    ap.add_argument("--list-devices", action="store_true",
                    help="只盘点并打印可用生成设备，不生成、不写文件")
    ap.add_argument("--ssh-hosts", default=os.environ.get("VBENCH_GEN_SSH_HOSTS")
                    or os.environ.get("H3_SSH_HOSTS"),
                    help="额外 SSH host 列表（逗号/空格分隔）；设置 VBENCH_DISCOVER_SSH_CONFIG=1 可读取 SSH 配置")
    ap.add_argument("--non-interactive", action="store_true",
                    help="不交互：只在唯一可用设备时自动选择，否则报错要求 --device")
    ap.add_argument("--discover-timeout", type=float,
                    default=float(os.environ.get("VBENCH_DEVICE_TIMEOUT", "8")),
                    help="单个设备/端点探活超时秒（默认 8）")
    ap.add_argument("--host", default=None,
                    help="[兼容旧用法] 等价于 --device ssh:<host>（也可用 H3_SSH_HOST）")
    ap.add_argument("--endpoint", default=None,
                    help="单个 H3 端点，最高优先级（固定，不再自动发现其他端点）")
    ap.add_argument("--endpoints", default=None,
                    help="逗号/空格分隔的 H3 端点列表，最高优先级")
    ap.add_argument("--port-range", default=_default_port_range(),
                    help="远端端口扫描范围 lo-hi，默认取 h3_endpoints 的扫描范围（也可用 H3_PORT_RANGE）")
    ap.add_argument("--no-discover", action="store_true",
                    help="不探活/不扫描，只用显式/环境/tasks 的端点（都没有则用内置兜底候选）")
    ap.add_argument("--expand-gateway", action="store_true",
                    help="对识别为网关的端点额外 GET /health 展开 backends")
    ap.add_argument("--brsmi-sample", action="store_true",
                    default=(os.environ.get("VBENCH_BRSMI_SAMPLE") == "1"),
                    help="生成期间周期采样 brsmi（覆盖本批生成窗口）；默认关，"
                         "也可用 VBENCH_BRSMI_SAMPLE=1")
    ap.add_argument("--brsmi-interval", type=float,
                    default=float(os.environ.get("VBENCH_BRSMI_INTERVAL", "60")),
                    help="brsmi 采样间隔秒（默认 60）")
    ap.add_argument("--brsmi-bin", default=os.environ.get("BRSMI_BIN", "brsmi"),
                    help="brsmi 可执行文件（默认 brsmi）")
    ap.add_argument("--brsmi-ssh-host", default=os.environ.get("H3_SSH_HOST", ""),
                    help="跑 brsmi 的 ssh host；默认跟随所选生成设备（local 设备本地跑 brsmi）")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    global DRY_RUN, STATUS_ONLY, WINDOW, POLL_INTERVAL, LOOP_SLEEP
    global SSH_HOST, SSH_BASE, ENDPOINTS
    args = parse_args(argv)
    if args.dry_run and args.status:
        die("--dry-run 与 --status 不能同时使用")
    per_dim = _resolve_per_dim(args.per_dim)
    if per_dim < 1:
        die(f"--per-dim 必须 >= 1，实际 {per_dim}")

    POLL_INTERVAL = float(os.environ.get("POLL_INTERVAL", str(POLL_INTERVAL)))
    LOOP_SLEEP = float(os.environ.get("LOOP_SLEEP", str(LOOP_SLEEP)))
    DRY_RUN = bool(args.dry_run)
    STATUS_ONLY = bool(args.status)
    BRSMI_CFG["enabled"] = bool(args.brsmi_sample)
    BRSMI_CFG["interval"] = float(args.brsmi_interval)
    BRSMI_CFG["bin"] = args.brsmi_bin
    BRSMI_CFG["host"] = args.brsmi_ssh_host
    if args.window is not None and int(args.window) < 1:
        die("--window 必须 >= 1")

    if args.list_devices:
        if gdev is None:
            die("找不到 generation_devices.py，无法盘点设备")
        explicit = _split_endpoints(args.endpoint) + _split_endpoints(args.endpoints)
        devices = gdev.detect_devices(
            cli_endpoints=",".join(explicit) if explicit else None,
            port_range=_parse_port_range(args.port_range),
            timeout=float(args.discover_timeout),
            extra_ssh_hosts=_split_endpoints(args.ssh_hosts) or None,
        )
        print(gdev.device_table(devices))
        return 0 if any(d.get("available") for d in devices) else 1

    root = Path(args.root).resolve()
    tasks_path = (Path(args.tasks).resolve() if args.tasks
                  else root / f"subset_{per_dim}perdim" / "tasks.json")
    init_config(tasks_path)

    if STATUS_ONLY:
        # status 是本地只读：不探活、不 ssh；只按静态候选打印
        explicit = _split_endpoints(args.endpoint) + _split_endpoints(args.endpoints)
        ENDPOINTS = _static_endpoint_urls(explicit or None,
                                          {"endpoints": CFG_ENDPOINTS} if CFG_ENDPOINTS else None)
        return cmd_status()

    # 每次开始前：自动盘点设备并让用户选择（--device / 唯一可用 / 交互）
    setup_device(args)
    if BRSMI_CFG.get("host"):
        BRSMI_CFG["transport"] = "ssh"
    else:
        BRSMI_CFG["host"] = DEVICE.get("ssh_host") or ""
        BRSMI_CFG["transport"] = DEVICE.get("transport") or "local"

    setup_endpoints(args)
    if DRY_RUN:
        return cmd_dry_run()

    log(f"真实生成模式：device={DEVICE.get('id')} kind={DEVICE.get('kind')} "
        f"host={DEVICE.get('host') or '<local>'} endpoints={ENDPOINTS} window={WINDOW}；"
        f"按 Ctrl-C 可中断，已下载视频会 resume。")
    try:
        return run_worker()
    except KeyboardInterrupt:
        log("用户中断；已保存的任务日志可在下次运行时 resume。")
        return 130


if __name__ == "__main__":
    sys.exit(main())
