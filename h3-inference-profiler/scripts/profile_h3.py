"""Plan a MiniMax H3 measurement or import Recorder in a deployment adapter."""

import argparse
from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4


FRAME = {"first_frame", "last_frame"}
REF = {"reference_image", "reference_video", "reference_audio"}
COMMON = ("input_preparation", "text_encoder", "latent_preparation", "sampling_setup",
          "denoising", "video_vae_decode", "audio_vae_decode", "export")
CONDITION = {"first_frame": "first_frame_prepare", "last_frame": "last_frame_prepare",
             "reference_image": "image_condition_encode", "reference_video": "video_condition_encode",
             "reference_audio": "audio_condition_encode"}
TASKS = {"t2va": "T2VA", "fl2va": "FL2VA", "ref2va": "Ref2VA"}


def diffusers_roles(inputs):
    """Use only with complete, resolved MiniMaxH3Blocks base inputs."""
    roles = [role for key, role in (("image", "first_frame"), ("last_image", "last_frame"))
             if inputs.get(key) is not None]
    ref_types = {"MiniMaxH3ImageReference": "reference_image",
                 "MiniMaxH3VideoReference": "reference_video",
                 "MiniMaxH3AudioReference": "reference_audio"}
    for item in inputs.get("references") or []:
        roles.append(ref_types.get(type(item).__name__, "unknown_reference"))
    return roles


def plan(request):
    """roles is a complete inventory of external media consumed by the base pass."""
    if not isinstance(request, dict):
        raise ValueError("Expected a JSON object")
    steps = request.get("sampling_steps")
    if steps is not None and (type(steps) is not int or steps < 1):
        raise ValueError("sampling_steps must be a positive integer")
    rule = request.get("forward_rule")
    if rule not in (None, "sigma_intervals"):
        raise ValueError("forward_rule must be omitted or sigma_intervals")
    roles = request.get("roles")
    if roles is not None and (not isinstance(roles, list) or
                              any(not isinstance(role, str) for role in roles)):
        raise ValueError("roles must be a list of media roles, or null for unknown")
    roles_set = set(roles or [])
    runtime = request.get("runtime_task")
    if runtime is not None and str(runtime).lower() not in TASKS:
        raise ValueError("runtime_task must be a verified T2VA, FL2VA or Ref2VA route")
    runtime = TASKS.get(str(runtime).lower())
    inferred = None
    if roles is not None and roles_set <= FRAME | REF:
        if not roles_set:
            inferred = "T2VA"
        elif roles_set <= FRAME:
            inferred = "FL2VA"
        elif roles_set <= REF:
            inferred = "Ref2VA"
    warnings = []
    task = runtime or inferred
    if runtime and roles is not None and runtime != inferred:
        warnings.append("Media evidence conflicts with or cannot identify the observed route. Verify branch hooks.")
    if not task:
        warnings.append("Task unresolved. Inspect the base dispatcher or obtain the media roles.")
    if roles is None:
        warnings.append("Media inventory missing. Identify condition nodes from the executed path.")
    policy = request.get("regen_policy", "auto")
    mode = request.get("report_mode", "full")
    if mode not in ("simple", "full"):
        raise ValueError("report_mode must be simple or full")
    detail = "basic" if mode == "simple" else request.get("detail", "detailed" if "report_mode" in request else "basic")
    focus = request.get("focus", "request")
    if focus not in ("request", "regen") or (focus == "regen" and policy == "exclude"):
        raise ValueError("focus must be request or regen and must agree with regen_policy")
    if policy not in ("auto", "include", "exclude") or detail not in ("basic", "detailed", "deep"):
        raise ValueError("Invalid regen_policy or detail")
    compatible = FRAME if task == "FL2VA" else REF if task == "Ref2VA" else set()
    nodes = [CONDITION[r] for r in sorted(roles_set & compatible)]
    if task == "FL2VA":
        nodes += ["keyframe_vae_encode", "anchor_pack"]
    elif task == "Ref2VA":
        nodes += ["reference_prepare", "reference_pack"]
    return {"task": task or "unknown", "runtime_task": runtime, "roles": roles,
            "report_mode": mode,
            "sampling_steps": steps, "forward_rule": rule,
            "expected_forwards": steps - 1 if steps is not None and rule == "sigma_intervals" else None,
            "evidence": "runtime" if runtime else "roles" if inferred else "unresolved",
            "warnings": warnings, "detail": detail, "regen_policy": policy, "focus": focus,
            "base_candidates": [] if focus == "regen" else [*COMMON[:1], *nodes, *COMMON[1:]],
            "regen_hook": "observe_entry" if policy == "exclude" else "time_on_entry"}


class Recorder:
    """One recorder per request and rank. Finish after all its workers have joined."""

    def __init__(self, request, metadata=None):
        self.plan = plan(request)
        self.metadata = dict(metadata or {})
        self.rows = []
        self.events = []
        self.origin = perf_counter_ns()
        self.parent = ContextVar("h3_parent", default=None)
        self.phase = ContextVar("h3_phase", default="base")
        self.regen = "unknown"
        self.first_frame_ns = None

    def mark_first_frame(self):
        """Call at the first readable output frame on this recorder's clock."""
        if self.first_frame_ns is None:
            self.first_frame_ns = perf_counter_ns() - self.origin

    def regen_skipped(self):
        """Call only on a verified bypass of this request's optional branch."""
        if self.regen == "unknown":
            self.regen = "skipped"

    @contextmanager
    def regeneration(self, **attrs):
        """Wrap the existing branch body, including its actual completion boundary."""
        if self.regen != "failed":
            self.regen = "executed"
        token = self.phase.set("regen")
        try:
            with self.span("high_resolution_regeneration", **attrs):
                yield
        except BaseException:
            self.regen = "failed"
            raise
        finally:
            self.phase.reset(token)

    @contextmanager
    def span(self, name, *, level=1, stream=None, **attrs):
        """Wall interval and optional CUDA events on the supplied torch CUDA stream."""
        phase = self.phase.get()
        limit = {"basic": 2, "detailed": 3, "deep": 4}[self.plan["detail"]]
        outside_focus = self.plan["focus"] == "regen" and phase != "regen" and name != "end_to_end"
        if outside_focus or level > limit or (phase == "regen" and self.plan["regen_policy"] == "exclude"):
            yield
            return
        scope = "request" if name in {"end_to_end", "generation_latency", "request_queue", "export"} and phase == "base" else phase
        row = {"id": uuid4().hex, "parent": self.parent.get(), "phase": scope,
               "name": name, "attrs": attrs, "status": "measured", "gpu_ms": None}
        self.rows.append(row)
        token = self.parent.set(row["id"])
        begin = None
        try:
            if stream is not None:
                try:
                    import torch
                    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    begin.record(stream)
                except Exception as exc:
                    row["gpu_error"] = f"event setup: {type(exc).__name__}: {exc}"
                    begin = None
            row["start_ns"] = perf_counter_ns() - self.origin
            try:
                yield
            except BaseException:
                row["status"] = "failed"
                raise
            finally:
                row["end_ns"] = perf_counter_ns() - self.origin
                row["wall_ms"] = (row["end_ns"] - row["start_ns"]) / 1e6
            if begin is not None:
                try:
                    end.record(stream)
                    self.events.append((row, begin, end))
                except Exception as exc:
                    row["gpu_error"] = f"event record: {type(exc).__name__}: {exc}"
        finally:
            self.parent.reset(token)

    def result(self):
        roots = [r for r in self.rows if r["name"] == "end_to_end" and r["status"] == "measured"]
        if self.first_frame_ns is not None and len(roots) == 1:
            r = roots[0]
            if r["start_ns"] <= self.first_frame_ns <= r["end_ns"]:
                self.metadata.setdefault("first_frame_latency_s", (self.first_frame_ns - r["start_ns"]) / 1e9)
        for row, begin, end in self.events:
            try:
                end.synchronize()
                row["gpu_ms"] = begin.elapsed_time(end)
            except Exception as exc:
                row["gpu_error"] = f"event read: {type(exc).__name__}: {exc}"
        self.events.clear()
        regen_rows = [r for r in self.rows if r["name"] == "high_resolution_regeneration"
                      and r["phase"] == "regen"]
        if self.regen in ("skipped", "failed"):
            status = self.regen
        elif self.plan["regen_policy"] == "exclude":
            status = "excluded"
        else:
            status = "measured" if regen_rows else "unavailable"
        return {"schema": 1, "plan": self.plan, "metadata": self.metadata,
                "regeneration": {"execution": self.regen, "timing": status,
                                 "wall_ms_by_call": [r["wall_ms"] for r in regen_rows]},
                "spans": self.rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resolve H3 task and timing policy from a normalized request")
    parser.add_argument("request", type=Path, help="JSON with roles, runtime_task, regen_policy and detail")
    args = parser.parse_args()
    try:
        print(json.dumps(plan(json.loads(args.request.read_text(encoding="utf-8-sig"))),
                         indent=2, ensure_ascii=False))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
