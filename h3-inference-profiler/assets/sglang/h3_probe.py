"""Per-request CUDA-event probe with explicit gating.

Default OFF: a request is instrumented only when the API layer wrote a marker
file for its real request id (the request carried "probe": true).  Normal
requests and service warmup create no Recorder, no CUDA events and no files.
"""
import contextlib
import contextvars
import json
import os
import sys
import time

sys.path.insert(0, "/h3probe")
import torch  # noqa: E402
from profile_h3 import Recorder  # noqa: E402

PROBE_DIR = "/work/probe"
REQ_DIR = os.path.join(PROBE_DIR, "requests")
LABELS = {
    "block": "Block 总计",
    "attention": "Attention",
    "mlp": "MLP 整体",
    "adaln": "AdaLN 投影",
    "norm": "RMSNorm（仅归一化，不含 scale/shift）",
    "dit_forward": "DiT forward",
    "probe_noop": "空 Event 区间（底噪）",
}
_ctx = contextvars.ContextVar("h3_probe_state", default=None)


def log(msg):
    print(f"[h3probe] {msg}", flush=True)


def write_marker(request_id):
    os.makedirs(REQ_DIR, exist_ok=True)
    path = os.path.join(REQ_DIR, f"{request_id}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"probe": True, "request_id": request_id, "ts": time.time()}, f)
    log(f"marker written rid={request_id}")


def current():
    return _ctx.get()


@contextlib.contextmanager
def request_scope(batch):
    rid = str(getattr(batch, "request_id", "unknown"))
    warm = bool(getattr(batch, "is_warmup", False))
    marker = os.path.join(REQ_DIR, f"{rid}.json")
    enabled = (not warm) and os.path.exists(marker)
    try:
        batch_size = int(getattr(batch, "batch_size", 1) or 1)
    except Exception:
        batch_size = 1
    state = {"rid": rid, "enabled": enabled, "rec": None, "events": 0,
             "blocks": 0, "cur_block": None, "batch_size": batch_size,
             "counts": {}}
    if enabled:
        state["rec"] = Recorder(
            {"roles": [], "detail": "deep"},
            {"request_id": rid, "source": "in-process CUDA events",
             "batch_size": batch_size})
    token = _ctx.set(state)
    t0 = time.time()
    try:
        yield
    finally:
        try:
            if enabled and state["rec"] is not None:
                run = state["rec"].result()
                run["metadata"]["request_id"] = rid
                run["metadata"]["batch_size"] = batch_size
                run["metadata"]["probe_events"] = state["events"]
                run["metadata"]["elapsed_s"] = round(time.time() - t0, 3)
                run["metadata"]["labels"] = LABELS
                run["metadata"]["call_counts"] = dict(state["counts"])
                if batch_size > 1:
                    run["metadata"]["batch_note"] = (
                        "multi-request forward; span durations are batch-shared")
                    for s in run["spans"]:
                        s["attrs"]["batch_shared"] = True
                os.makedirs(PROBE_DIR, exist_ok=True)
                path = os.path.join(PROBE_DIR, f"{rid}.json")
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(run, f, ensure_ascii=False)
                log(f"probe=on rid={rid} events={state['events']} "
                    f"spans={len(run['spans'])} batch={batch_size} -> {path}")
            else:
                log(f"probe=off rid={rid} warmup={warm} events=0")
        except Exception as exc:
            log(f"finalize failed rid={rid}: {type(exc).__name__}: {exc}")
        finally:
            try:
                os.remove(marker)
            except OSError:
                pass
            _ctx.reset(token)


class _Span:
    def __init__(self, name, **attrs):
        self.name = name
        self.attrs = attrs
        self.cm = None

    def __enter__(self):
        st = current()
        if not st or not st["enabled"]:
            return self
        try:
            if self.name == "block":
                st["cur_block"] = st["blocks"] % 50
                self.attrs.setdefault("block_id", st["cur_block"])
            elif self.name == "attention":
                self.attrs.setdefault("block_id", st["cur_block"])
            cm = st["rec"].span(self.name, level=4,
                                stream=torch.cuda.current_stream(), **self.attrs)
            cm.__enter__()
            self.cm = cm
            st["events"] += 2
            st["counts"][self.name] = st["counts"].get(self.name, 0) + 1
            if self.name == "block":
                st["blocks"] += 1
        except Exception as exc:
            log(f"span {self.name} failed: {type(exc).__name__}: {exc}")
        return self

    def __exit__(self, *exc):
        if self.cm is not None:
            return self.cm.__exit__(*exc)
        return False


def block_span():
    return _Span("block", block_id_source="call_order_mod50")


def attention_span():
    return _Span("attention")


def mlp_span():
    return _Span("mlp")


def adaln_span():
    return _Span("adaln")


def norm_span():
    return _Span("norm")


def forward_span():
    return _Span("dit_forward")


def noop_span():
    return _Span("probe_noop")
