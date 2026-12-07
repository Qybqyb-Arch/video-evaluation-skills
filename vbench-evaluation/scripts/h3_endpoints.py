#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H3 生成端点发现（可迁移 / 自适应）。

设计原则：**不假设部署形态**。实例数、每实例卡数、端口、并行方式都可能变，
所以端点一律在运行时探活得到，而不是写死。

候选来源优先级（高 -> 低）：
  1. 显式传入（CLI --endpoints / --endpoint）
  2. 环境变量  H3_ENDPOINTS / VBENCH_H3_ENDPOINTS
  3. 配置文档（tasks json / tasks_template.json 的 endpoints/endpoint 字段）
  4. **目标设备实时扫描**：本地或 ssh <host> 执行 'ss -lnt' 抓取监听端口（默认 30000-30100）
  5. 内置兜底端口（最后手段，仅为兼容极老环境）

探测方式由 `transport` 决定：
  - transport="local"：在当前主机直接 curl / ss
  - transport="ssh"  ：经 ssh <host> 在远端 curl / ss
  - transport="http" ：对显式公网/私网 URL 直接 curl，不做端口扫描

每个候选都会 GET /v1/models 探活，并解析真实部署信息：
  num_gpus / task_type / model id / pipeline_class / max_parallel

网关（LB）识别：GET /health 若回 {"backends":[...]} 则为网关，可展开为后端列表。

CLI:
  python3 h3_endpoints.py --local                        # 探测当前主机
  python3 h3_endpoints.py --host <ssh-host>              # 探测远端主机
  python3 h3_endpoints.py --local --endpoints URL        # 探测显式端点
  python3 h3_endpoints.py --local --json                 # 输出 JSON
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

DEFAULT_HOST = os.environ.get("H3_SSH_HOST", "")  # 空表示未配置；由调用方显式提供
DEFAULT_LO, DEFAULT_HI = 30000, 30100
# 仅为兼容极老环境的兜底；正常情况下应被实时扫描覆盖
BUILTIN_FALLBACK_PORTS = (30000, 30004, 30010, 30020, 30030, 30100)

CONTAINER_HINT = os.environ.get("H3_CONTAINER", "minimax_H3")


# ---------------------------------------------------------- transport helpers
def local_run(cmd: str, timeout: float = 20.0):
    """在当前主机执行 shell 命令（失败不抛异常）。"""
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except Exception as exc:  # noqa: BLE001
        return 1, f"{type(exc).__name__}: {exc}"


def ssh_run(host: str, cmd: str, timeout: float = 20.0):
    """在远端执行命令（BatchMode，失败不抛异常）。"""
    try:
        p = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, cmd],
            capture_output=True, text=True, timeout=timeout,
        )
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except Exception as exc:  # noqa: BLE001
        return 1, f"{type(exc).__name__}: {exc}"


def run_on(transport: str, host: str | None, cmd: str, timeout: float = 20.0):
    """统一的命令执行入口。transport ∈ {local, ssh, http}；http 也走本地 curl。"""
    t = (transport or "ssh").lower()
    if t == "ssh":
        return ssh_run(str(host or DEFAULT_HOST), cmd, timeout=timeout)
    return local_run(cmd, timeout=timeout)


def _norm(url: str) -> str:
    url = str(url).strip().rstrip("/")
    if not url:
        return ""
    if not re.match(r"^https?://", url):
        url = "http://" + url
    return url if url.endswith("/v1/videos") else url + "/v1/videos"


def _base(url: str) -> str:
    return _norm(url)[: -len("/v1/videos")]


# ------------------------------------------------------- candidate collection
def scan_ports(host: str | None, lo: int = DEFAULT_LO, hi: int = DEFAULT_HI,
               timeout: float = 20.0, transport: str = "ssh"):
    """在目标设备上返回监听中的端口号列表（在 [lo,hi] 内）。"""
    rc, out = run_on(transport, host,
                     "ss -lnt 2>/dev/null || netstat -lnt 2>/dev/null", timeout=timeout)
    if rc != 0:
        return []
    ports = set()
    for line in out.splitlines():
        for tok in re.findall(r"[:.](\d{4,5})\s", line + " "):
            p = int(tok)
            if lo <= p <= hi:
                ports.add(p)
    return sorted(ports)


def gather_candidates(*, host: str | None = None, explicit=None, config=None,
                      lo=DEFAULT_LO, hi=DEFAULT_HI, use_scan=True, use_fallback=True,
                      transport: str = "ssh") -> list[dict]:
    """按优先级收集候选端点，返回 [{'url','via'}]（已去重保序）。"""
    out, seen = [], set()

    def add(url, via):
        u = _norm(url)
        if u and u not in seen:
            seen.add(u)
            out.append({"url": u, "via": via})

    def add_many(vals, via):
        if isinstance(vals, str):
            vals = [x for x in re.split(r"[,\s]+", vals) if x]
        for v in (vals or []):
            if isinstance(v, dict):
                v = v.get("url") or v.get("endpoint")
            add(v, via)

    if explicit:
        add_many(explicit, "explicit")
    env = os.environ.get("H3_ENDPOINTS") or os.environ.get("VBENCH_H3_ENDPOINTS")
    if env:
        add_many(env, "env")
    if config:
        add_many(config.get("endpoints"), "config")
        add_many(config.get("endpoint"), "config")
    if use_scan and (transport != "http") and (host or transport == "local"):
        for p in scan_ports(host, lo, hi, transport=transport):
            add(f"http://127.0.0.1:{p}/v1/videos", "scan")
    if use_fallback:
        for p in BUILTIN_FALLBACK_PORTS:
            add(f"http://127.0.0.1:{p}/v1/videos", "fallback")
    return out


# ------------------------------------------------------------------- probing
def probe_models(host: str | None, url: str, timeout: float = 8.0, transport: str = "ssh"):
    """GET /v1/models 探活并解析部署信息；失败返回 None。"""
    base = _base(url)
    rc, out = run_on(transport, host,
                     f"curl -s -m {int(timeout)} -o - -w '\\n%{{http_code}}' {base}/v1/models",
                     timeout=timeout + 12)
    if rc != 0 or not out.strip():
        return None
    body, _, code = out.rpartition("\n")
    if not code.strip().startswith("2"):
        return None
    try:
        doc = json.loads(body)
    except Exception:  # noqa: BLE001
        return None
    data = doc.get("data") or []
    models = []
    for m in data:
        models.append({
            "id": m.get("id"),
            "task_type": m.get("task_type"),
            "num_gpus": m.get("num_gpus"),
            "pipeline_class": m.get("pipeline_class"),
            "dit_precision": m.get("dit_precision"),
            "owned_by": m.get("owned_by"),
        })
    return {"url": url, "base": base, "models": models, "alive": True}


def probe_health(host: str | None, url: str, timeout: float = 6.0, transport: str = "ssh"):
    """GET /health；若是网关（含 backends）则返回后端列表。"""
    base = _base(url)
    rc, out = run_on(transport, host, f"curl -s -m {int(timeout)} {base}/health", timeout=timeout + 10)
    if rc != 0 or not out.strip():
        return None
    try:
        doc = json.loads(out)
    except Exception:  # noqa: BLE001
        return None
    return doc if isinstance(doc, dict) else None


def discover(*, host: str | None = None, explicit=None, config=None, lo=DEFAULT_LO, hi=DEFAULT_HI,
             use_scan=True, use_fallback=True, expand_gateway=False, workers: int = 8,
             timeout: float = 8.0, transport: str = "ssh") -> dict:
    """完整发现流程，返回 {'host','transport','endpoints':[...],'inventory':{...}}。"""
    if transport == "ssh" and not host:
        host = DEFAULT_HOST
    if transport == "ssh" and not host:
        raise ValueError("transport=ssh 但没有提供 host（设置 H3_SSH_HOST 或传 host/--host）")
    cands = gather_candidates(host=host, explicit=explicit, config=config, lo=lo, hi=hi,
                              use_scan=use_scan, use_fallback=use_fallback, transport=transport)
    live = []
    if cands:
        with ThreadPoolExecutor(max_workers=min(workers, max(1, len(cands)))) as ex:
            futs = {ex.submit(probe_models, host, c["url"], timeout, transport): c for c in cands}
            for f in as_completed(futs):
                c = futs[f]
                try:
                    r = f.result()
                except Exception:  # noqa: BLE001
                    r = None
                if r:
                    r["via"] = c["via"]
                    live.append(r)
    # 保序（按候选顺序）
    order = {c["url"]: i for i, c in enumerate(cands)}
    live.sort(key=lambda r: order.get(r["url"], 1 << 30))

    inv = {"host": host, "transport": transport, "n_endpoints": len(live), "endpoints": live,
           "n_gpus_per_instance": sorted({m.get("num_gpus") for r in live for m in r["models"]
                                          if m.get("num_gpus") is not None}),
           "task_types": sorted({m.get("task_type") for r in live for m in r["models"]
                                 if m.get("task_type")}),
           "models": sorted({m.get("id") for r in live for m in r["models"] if m.get("id")}),
           "candidates_tried": len(cands),
           "dead": [c["url"] for c in cands if c["url"] not in {r["url"] for r in live}]}

    if expand_gateway:
        gateways = []
        for r in live:
            h = probe_health(host, r["url"], transport=transport)
            if h and isinstance(h.get("backends"), list):
                r["gateway"] = {"backends_up": h.get("backends_up"),
                                "backends": [b.get("spec") for b in h["backends"]
                                             if isinstance(b, dict)]}
                gateways.append(r["url"])
        inv["gateways"] = gateways
    return inv


# ------------------------------------------------------------------ reporting
def inventory_table(inv: dict) -> str:
    L = []
    L.append(f"[h3-endpoints] transport={inv.get('transport', 'ssh')} host={inv.get('host') or '<local>'}"
             f"  alive={inv['n_endpoints']}  (tried {inv['candidates_tried']} candidates)")
    if inv["n_endpoints"]:
        L.append(f"  gpus/instance : {inv['n_gpus_per_instance'] or '?'}")
        L.append(f"  task types    : {inv['task_types'] or '?'}")
        for r in inv["endpoints"]:
            for m in r["models"]:
                L.append(f"  - {r['base']:34} num_gpus={m.get('num_gpus')} "
                         f"task={m.get('task_type')} model={m.get('id')} [{r.get('via')}]")
    if inv.get("dead"):
        L.append(f"  dead: {', '.join(inv['dead'])}")
    return "\n".join(L)


def supports(inv: dict, task_type: str) -> bool:
    """该部署是否声明支持某 task_type（大小写不敏感的子串匹配）。"""
    t = (task_type or "").upper()
    return any(t in str(x).upper() for x in inv.get("task_types") or [])


def suggest_window(inv: dict, per_instance: int = 2) -> int:
    """按发现的实例数给出并发建议（不再写死 4）。"""
    n = max(1, int(inv.get("n_endpoints") or 1))
    return max(1, n * max(1, int(per_instance)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="H3 endpoint discovery (adaptive)")
    ap.add_argument("--host", default=None, help=f"ssh host (default {DEFAULT_HOST} for ssh transport)")
    ap.add_argument("--local", action="store_true", help="probe H3 endpoints on the local host (no ssh)")
    ap.add_argument("--endpoints", default=None, help="explicit CSV/space list (highest priority)")
    ap.add_argument("--tasks", default=None, help="tasks json providing endpoints/endpoint")
    ap.add_argument("--port-range", default=f"{DEFAULT_LO}-{DEFAULT_HI}")
    ap.add_argument("--no-scan", action="store_true", help="skip remote port scan")
    ap.add_argument("--no-fallback", action="store_true", help="skip builtin fallback ports")
    ap.add_argument("--expand-gateway", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    lo, _, hi = a.port_range.partition("-")
    cfg = None
    if a.tasks and os.path.isfile(a.tasks):
        try:
            cfg = json.load(open(a.tasks, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            cfg = None
    if a.local:
        transport, host = "local", None
    elif a.host:
        transport, host = "ssh", a.host
    elif DEFAULT_HOST:
        transport, host = "ssh", DEFAULT_HOST
    else:
        # 没给 host 就默认探测当前主机，避免隐式依赖某个固定生成机
        transport, host = "local", None
    inv = discover(host=host, explicit=a.endpoints, config=cfg,
                   lo=int(lo), hi=int(hi or lo),
                   use_scan=not a.no_scan, use_fallback=not a.no_fallback,
                   expand_gateway=a.expand_gateway, transport=transport)
    if a.json:
        print(json.dumps(inv, ensure_ascii=False, indent=2))
    else:
        print(inventory_table(inv))
        print(f"[h3-endpoints] suggest window = {suggest_window(inv)}")
    return 0 if inv["n_endpoints"] else 1


if __name__ == "__main__":
    sys.exit(main())
