#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H3 生成设备发现与交互式选择。

每次开始生成前，自动盘点可用设备并让用户选择：

  - local   ：当前主机（本地 H3 服务 / 本地 GPU）
  - ssh     ：~/.ssh/config 或环境变量中列出的 SSH 主机（远端 H3 服务）
  - http    ：显式给出的公网/私网 H3 端点（本地直接 curl）

设备可用性以“能否探活到 H3 /v1/models”为准；GPU 信息只作展示（nvidia-smi / brsmi）。

候选来源：
  env  VBENCH_GEN_DEVICES / H3_DEVICES      显式设备列表，逗号/空格分隔：
                                             local, ssh:hostA, http:https://api.example
  env  VBENCH_GEN_SSH_HOSTS / H3_SSH_HOSTS   额外 SSH host 列表
  env  H3_SSH_HOST                           兼容旧配置的单个 SSH host
  opt-in VBENCH_DISCOVER_SSH_CONFIG=1: ~/.ssh/config                         Host 别名（跳过通配符）
  env  H3_ENDPOINTS / VBENCH_H3_ENDPOINTS    显式 H3 端点；非 loopback 端点会作为 http 设备
  CLI  --endpoint / --endpoints              同上，优先级最高

CLI:
  python3 generation_devices.py                      # 盘点并打印
  python3 generation_devices.py --json               # JSON 输出
  python3 generation_devices.py --select             # 盘点后交互选择（打印选择结果）
  python3 generation_devices.py --select --non-interactive
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:
    import h3_endpoints as h3ep  # type: ignore
except Exception:  # noqa: BLE001
    h3ep = None


# ---------------------------------------------------------------------------
# 候选来源
# ---------------------------------------------------------------------------
def _split_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [x for x in re.split(r"[,\s]+", value.strip()) if x]
    if isinstance(value, (list, tuple, set)):
        return [str(x).strip() for x in value if str(x).strip()]
    return [str(value).strip()]


def _ssh_config_hosts(path: Optional[Path] = None) -> List[str]:
    """从 ~/.ssh/config 提取 Host 别名（跳过通配符/否定模式）。"""
    p = Path(path or os.path.expanduser("~/.ssh/config"))
    if not p.is_file():
        return []
    hosts: List[str] = []
    try:
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = re.match(r"(?i)^host\s+(.+)$", line)
            if not m:
                continue
            for h in shlex.split(m.group(1)):
                if any(ch in h for ch in "*?!"):
                    continue
                if h.lower() in {"*", "localhost"}:
                    continue
                if h not in hosts:
                    hosts.append(h)
    except OSError:
        return []
    return hosts


def _explicit_endpoints(cli_endpoints: Optional[str] = None) -> List[str]:
    vals: List[str] = []
    vals += _split_list(cli_endpoints)
    for name in ("H3_ENDPOINTS", "VBENCH_H3_ENDPOINTS", "VBENCH_GEN_ENDPOINTS"):
        vals += _split_list(os.environ.get(name))
    return vals


def _norm_url(u: str) -> str:
    u = str(u).strip().rstrip("/")
    if not u:
        return ""
    if re.fullmatch(r"\d{2,5}", u):
        u = f"http://127.0.0.1:{u}"
    if not re.match(r"^https?://", u):
        u = "http://" + u
    return u if u.endswith("/v1/videos") else u + "/v1/videos"


def _is_loopback_url(u: str) -> bool:
    try:
        host = urllib.parse.urlparse(_norm_url(u)).hostname or ""
    except Exception:  # noqa: BLE001
        return False
    return host in {"127.0.0.1", "localhost", "::1", "0.0.0.0"} or host.startswith("127.")


# ---------------------------------------------------------------------------
# GPU / 主机信息
# ---------------------------------------------------------------------------
def _parse_nvidia_smi(out: str) -> List[Dict[str, Any]]:
    gpus = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2 and parts[0]:
            try:
                total = int(float(parts[1]))
            except ValueError:
                total = None
            gpus.append({"name": parts[0], "total_mib": total})
    return gpus


def _parse_brsmi(out: str) -> List[Dict[str, Any]]:
    gpus: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    gpu_name_re = re.compile(r"(Biren|GPU|Ascend|NVIDIA|AMD|A100|H100|H800|MI\d)", re.I)
    for line in out.splitlines():
        m = re.match(r"^\|\s*(\d+)\s+([A-Za-z][A-Za-z0-9 ._+\-]*?)\s*\|", line)
        if m:
            name = m.group(2).strip()
            # brsmi 的进程表也会出现 "| 0 N/A ... |"；只认设备行
            if "N/A" not in name and gpu_name_re.search(name):
                cur = {"index": int(m.group(1)), "name": name}
                gpus.append(cur)
                mm = re.search(r"(\d+)MiB\s*/\s*(\d+)MiB", line)
                if mm:
                    cur["used_mib"] = int(mm.group(1))
                    cur["total_mib"] = int(mm.group(2))
                continue
        if cur is not None:
            mm = re.search(r"(\d+)MiB\s*/\s*(\d+)MiB", line)
            if mm:
                cur["used_mib"] = int(mm.group(1))
                cur["total_mib"] = int(mm.group(2))
    return gpus


def _probe_host(transport: str, host: Optional[str], timeout: float = 12.0) -> Dict[str, Any]:
    """返回 hostname / gpus / gpu_tool。失败不抛异常。"""
    if h3ep is None:
        return {"hostname": "", "gpus": [], "gpu_tool": None, "error": "h3_endpoints.py missing"}
    if transport == "ssh":
        rc, out = h3ep.ssh_run(host or "", "hostname 2>/dev/null || true", timeout=timeout)
        if rc != 0 and "Permission denied" in out:
            return {"hostname": "", "gpus": [], "gpu_tool": None, "error": out.strip()[:300]}
        hostname = out.strip().splitlines()[-1] if out.strip() else ""
    else:
        hostname = socket.gethostname()
    gpus: List[Dict[str, Any]] = []
    tool = None
    rc, out = h3ep.run_on(transport, host,
                          "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null",
                          timeout=timeout)
    if rc == 0 and out.strip():
        gpus = _parse_nvidia_smi(out)
        tool = "nvidia-smi"
    if not gpus:
        rc, out = h3ep.run_on(transport, host, "brsmi 2>/dev/null", timeout=timeout)
        if rc == 0 and out.strip():
            parsed = _parse_brsmi(out)
            if parsed:
                gpus = parsed
                tool = "brsmi"
    return {"hostname": hostname, "gpus": gpus, "gpu_tool": tool, "error": None}


def _gpu_summary(gpus: List[Dict[str, Any]]) -> str:
    if not gpus:
        return "GPU?（未检测到 nvidia-smi/brsmi）"
    names = sorted({str(g.get("name")) for g in gpus if g.get("name")})
    totals = sorted({g.get("total_mib") for g in gpus if g.get("total_mib")})
    label = names[0] if len(names) == 1 else " / ".join(names[:2])
    if len(names) > 2:
        label += " …"
    mem = f" {totals[0]}MiB" if len(totals) == 1 else ""
    return f"{len(gpus)}× {label}{mem}"


# ---------------------------------------------------------------------------
# 设备盘点
# ---------------------------------------------------------------------------
def _make_device(kind: str, name: str, transport: str, host: Optional[str],
                 explicit_endpoints: Optional[List[str]], config: Optional[dict],
                 port_range: tuple, timeout: float, use_scan: bool = True) -> Dict[str, Any]:
    dev: Dict[str, Any] = {
        "id": name,
        "name": name,
        "kind": kind,
        "transport": transport,
        "host": host or "",
        "available": False,
        "hostname": "",
        "gpus": [],
        "gpu_tool": None,
        "gpu_summary": "",
        "endpoints": [],
        "error": None,
    }
    if h3ep is None:
        dev["error"] = "h3_endpoints.py missing"
        return dev
    info = _probe_host(transport, host, timeout=timeout)
    dev.update({k: info.get(k) for k in ("hostname", "gpus", "gpu_tool")})
    dev["gpu_summary"] = _gpu_summary(dev["gpus"])
    if info.get("error") and transport == "ssh":
        dev["error"] = info["error"]
        return dev
    try:
        inv = h3ep.discover(
            host=host, explicit=explicit_endpoints, config=config,
            lo=port_range[0], hi=port_range[1],
            use_scan=use_scan, use_fallback=use_scan, transport=transport, timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        dev["error"] = f"{type(exc).__name__}: {exc}"
        return dev
    dev["inventory"] = inv
    dev["endpoints"] = [r["url"] for r in inv.get("endpoints", [])]
    dev["available"] = bool(dev["endpoints"])
    if not dev["endpoints"] and not dev["error"]:
        dev["error"] = "SSH/主机可达，但未发现存活 H3 端点"
    return dev


def detect_devices(
    cli_endpoints: Optional[str] = None,
    config: Optional[dict] = None,
    port_range: tuple = (30000, 30100),
    timeout: float = 8.0,
    include_local: bool = True,
    include_ssh: bool = True,
    include_http: bool = True,
    extra_ssh_hosts: Optional[List[str]] = None,
    max_workers: int = 8,
) -> List[Dict[str, Any]]:
    """自动盘点可用生成设备。返回设备列表（含不可用项，供用户判断）。"""
    explicit = [_norm_url(x) for x in _explicit_endpoints(cli_endpoints) if str(x).strip()]
    env_devices = _split_list(os.environ.get("VBENCH_GEN_DEVICES") or os.environ.get("H3_DEVICES"))
    ssh_hosts: List[str] = []
    for x in _split_list(os.environ.get("VBENCH_GEN_SSH_HOSTS") or os.environ.get("H3_SSH_HOSTS")):
        ssh_hosts.append(x)
    for x in _split_list(os.environ.get("H3_SSH_HOST")):
        ssh_hosts.append(x)
    for x in (extra_ssh_hosts or []):
        ssh_hosts.append(x)
    for x in env_devices:
        if x.startswith("ssh:"):
            ssh_hosts.append(x[4:])
    if not extra_ssh_hosts and os.environ.get("VBENCH_DISCOVER_SSH_CONFIG") == "1":
        ssh_hosts.extend(_ssh_config_hosts())
    seen = set()
    ssh_hosts = [h for h in ssh_hosts if h and not (h in seen or seen.add(h))]
    try:
        max_ssh = int(os.environ.get("VBENCH_GEN_MAX_SSH_HOSTS", "16"))
    except ValueError:
        max_ssh = 16
    if max_ssh > 0:
        ssh_hosts = ssh_hosts[:max_ssh]

    # 显式声明只含某类设备时，尊重声明
    want_local = include_local
    want_ssh = include_ssh
    if env_devices:
        want_local = any(x == "local" or x.startswith("local:") for x in env_devices)
        want_ssh = any(x.startswith("ssh:") for x in env_devices)
        # 若 env 只列了 ssh，则不再自动补 local；反之亦然
        if not want_local and not want_ssh:
            want_local = want_ssh = True

    tasks = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        if want_local:
            tasks.append(("local", ex.submit(
                _make_device, "local", "local", "local", None, explicit, config,
                port_range, timeout)))
        for host in ssh_hosts:
            if not want_ssh:
                continue
            tasks.append((f"ssh:{host}", ex.submit(
                _make_device, "ssh", f"ssh:{host}", "ssh", host, explicit, config,
                port_range, timeout)))
        # 非 loopback 显式端点 → http 设备（loopback 已由 local/ssh 覆盖）
        http_urls = [u for u in explicit if not _is_loopback_url(u)]
        if include_http and http_urls:
            groups: Dict[str, List[str]] = {}
            for u in http_urls:
                host = urllib.parse.urlparse(u).hostname or u
                groups.setdefault(host, []).append(u)
            for host, urls in groups.items():
                tasks.append((f"http:{host}", ex.submit(
                    _make_device, "http", f"http:{host}", "http", None, urls, None,
                    port_range, timeout, False)))

        devices = []
        for dev_id, fut in tasks:
            try:
                dev = fut.result()
            except Exception as exc:  # noqa: BLE001
                dev = {"id": dev_id, "name": dev_id, "kind": "unknown", "transport": "unknown",
                       "host": "", "available": False, "endpoints": [],
                       "gpu_summary": "", "error": f"{type(exc).__name__}: {exc}"}
            devices.append(dev)

    # 去重：同一设备被 local/ssh 重复探测时保留端点更多的一个
    uniq: Dict[str, Dict[str, Any]] = {}
    for dev in devices:
        key = dev.get("id") or dev.get("name")
        old = uniq.get(key)
        if old is None or len(dev.get("endpoints", [])) > len(old.get("endpoints", [])):
            uniq[key] = dev
    return list(uniq.values())


def device_table(devices: List[Dict[str, Any]]) -> str:
    lines = [
        "可用生成设备盘点：",
        f"  {'#':<3} {'设备':<24} {'类型':<7} {'状态':<10} {'GPU':<34} H3 端点",
        "  " + "-" * 118,
    ]
    for i, d in enumerate(devices, 1):
        status = "可用" if d.get("available") else "不可用"
        eps = ", ".join(d.get("endpoints") or []) or (d.get("error") or "-")
        lines.append(
            f"  {i:<3} {str(d.get('id'))[:23]:<24} {str(d.get('kind')):<7} "
            f"{status:<10} {str(d.get('gpu_summary') or '-')[:33]:<34} {eps[:120]}"
        )
        if d.get("hostname"):
            lines.append(f"      hostname={d['hostname']}  transport={d.get('transport')}")
    return "\n".join(lines)


def _match_device(devices: List[Dict[str, Any]], choice: str) -> Optional[Dict[str, Any]]:
    c = str(choice).strip()
    if not c:
        return None
    if c.isdigit():
        idx = int(c) - 1
        return devices[idx] if 0 <= idx < len(devices) else None
    c_norm = _norm_url(c)
    for d in devices:
        ids = {str(d.get("id")), str(d.get("name")), str(d.get("host")), str(d.get("hostname"))}
        if c in ids:
            return d
        if c_norm and c_norm in (d.get("endpoints") or []):
            return d
        if any(c.lower() in str(x).lower() for x in ids if x):
            return d
    return None


def select_device(
    devices: List[Dict[str, Any]],
    choice: Optional[str] = None,
    prompt: bool = True,
    non_interactive: bool = False,
) -> Dict[str, Any]:
    """按用户选择返回设备；无法确定时 SystemExit。"""
    available = [d for d in devices if d.get("available")]
    if choice:
        d = _match_device(devices, choice)
        if d is None and choice.startswith("http:") and not choice.startswith(("http://", "https://")):
            d = _match_device(devices, choice[5:])
        if d is None and choice.startswith(("http://", "https://")):
            d = _match_device(devices, choice)
        if d is None:
            raise SystemExit(f"[ERROR] 找不到设备 {choice!r}；可用设备：{[x.get('id') for x in devices]}")
        if not d.get("available"):
            raise SystemExit(f"[ERROR] 设备 {d.get('id')} 不可用：{d.get('error')}")
        return d
    if len(available) == 1 and (non_interactive or not sys.stdin.isatty()):
        print(f"[device] 自动选择唯一可用设备: {available[0].get('id')}", flush=True)
        return available[0]
    if non_interactive or not sys.stdin.isatty():
        if not available:
            raise SystemExit("[ERROR] 未发现任何可用 H3 生成设备。"
                             "请检查 H3 服务/端口，或用 --device 显式指定、--endpoints 指定端点。")
        raise SystemExit("[ERROR] 检测到多个可用设备，但当前不是交互终端；"
                         f"请用 --device 指定：{[x.get('id') for x in available]}")
    if not devices:
        raise SystemExit("[ERROR] 未发现任何候选生成设备。请检查 SSH 配置/H3 服务，"
                         "或设置 VBENCH_GEN_SSH_HOSTS / H3_ENDPOINTS。")
    print(device_table(devices), flush=True)
    if not available:
        raise SystemExit("[ERROR] 所有候选设备都不可用："
                         + "; ".join(f"{d.get('id')}: {d.get('error')}" for d in devices))
    while True:
        try:
            ans = input("\n请选择用于本次生成的设备编号（回车=唯一可用设备/取消）: ").strip()
        except EOFError:
            ans = ""
        if not ans:
            if len(available) == 1:
                ans = str(devices.index(available[0]) + 1)
            else:
                print("  需要显式输入编号，或使用 --device 指定。", flush=True)
                continue
        d = _match_device(devices, ans)
        if d is None:
            print("  无效编号/名称，请重试。", flush=True)
            continue
        if not d.get("available"):
            print(f"  设备 {d.get('id')} 不可用：{d.get('error')}", flush=True)
            continue
        print(f"[device] 已选择: {d.get('id')}  endpoints={d.get('endpoints')}", flush=True)
        return d


def default_device_id() -> Optional[str]:
    for name in ("VBENCH_GEN_DEVICE", "H3_DEVICE"):
        v = os.environ.get(name)
        if v and str(v).strip():
            return str(v).strip()
    return None


def detect_and_select(
    cli_choice: Optional[str] = None,
    cli_endpoints: Optional[str] = None,
    config: Optional[dict] = None,
    prompt: bool = True,
    non_interactive: bool = False,
    port_range: tuple = (30000, 30100),
    timeout: float = 8.0,
) -> Dict[str, Any]:
    devices = detect_devices(cli_endpoints=cli_endpoints, config=config,
                             port_range=port_range, timeout=timeout)
    choice = cli_choice or default_device_id()
    return select_device(devices, choice=choice, prompt=prompt, non_interactive=non_interactive)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="H3 生成设备发现与选择")
    ap.add_argument("--endpoints", "--endpoint", dest="endpoints", default=None,
                    help="显式 H3 端点（逗号/空格分隔）")
    ap.add_argument("--ssh-hosts", default=None, help="额外 SSH host 列表")
    ap.add_argument("--ports", default="30000-30100", help="端口扫描范围 lo-hi")
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--select", action="store_true", help="盘点后交互选择")
    ap.add_argument("--device", default=None, help="直接指定设备（id/名称/端点/编号）")
    ap.add_argument("--non-interactive", action="store_true")
    a = ap.parse_args(argv)
    lo, _, hi = a.ports.partition("-")
    extra = _split_list(a.ssh_hosts) if a.ssh_hosts else None
    devices = detect_devices(cli_endpoints=a.endpoints,
                             port_range=(int(lo), int(hi or lo)),
                             timeout=a.timeout, extra_ssh_hosts=extra)
    if a.json:
        print(json.dumps(devices, ensure_ascii=False, indent=2))
    else:
        print(device_table(devices))
    if a.select or a.device:
        d = select_device(devices, choice=a.device, prompt=not a.non_interactive,
                          non_interactive=a.non_interactive)
        if a.json:
            print(json.dumps(d, ensure_ascii=False, indent=2))
        else:
            print(f"\nselected: {d.get('id')}")
            print(f"endpoints: {d.get('endpoints')}")
        return 0
    return 0 if any(d.get("available") for d in devices) else 1


if __name__ == "__main__":
    sys.exit(main())
