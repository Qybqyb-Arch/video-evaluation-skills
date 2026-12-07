"""CPU-only routing and accounting regression tests. No model or external service needed."""

import json
from pathlib import Path
from itertools import product
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from compare import compare
from profile_h3 import Recorder, diffusers_roles, plan


def sample(roles, policy, enabled, focus="request", precision="bf16"):
    rec = Recorder({"roles": roles, "regen_policy": policy, "focus": focus, "detail": "detailed"},
                   {"controls": {"seed": 12, "precision": precision}})
    with rec.span("end_to_end"):
        with rec.span("denoise_step", level=3, step_index=0):
            with rec.span("transformer_forward", level=3):
                pass
        if enabled:
            with rec.regeneration():
                with rec.span("denoise_step", level=3, step_index=0):
                    pass
        else:
            rec.regen_skipped()
    return rec.result()


class RoutingTests(unittest.TestCase):
    def test_dit_components_respect_forward_and_missing_coverage(self):
        from pdf_report import forward_document
        first = [{"block": "0", "cpu_ms": 9, "attention_ms": 4.5, "mlp_ms": 0},
                 {"block": "1", "cpu_ms": 8, "attention_ms": 3.5}]
        second = [{"block": "0", "cpu_ms": 5, "attention_ms": 2}]
        html = forward_document({"forwards": [
            {"start_ts": 10, "cpu_ms": 20, "blocks": first},
            {"start_ts": 30, "cpu_ms": 6, "blocks": second}]})
        self.assertIn("<td>20</td><td>2</td><td>8</td><td>0（1/2）</td><td>缺测</td>", html)
        self.assertIn("<td>6</td><td>1</td><td>2</td><td>缺测</td>", html)
        self.assertIn("<td>0</td><td>9</td><td>4.5</td><td>0</td>", html)
        self.assertIn("<td>1</td><td>8</td><td>3.5</td><td>缺测</td>", html)

    def test_mp4_without_ffprobe_and_mib(self):
        from evidence import resolve
        def box(kind, data):
            return (8 + len(data)).to_bytes(4, "big") + kind + data
        def track(kind, count):
            hdlr = box(b"hdlr", bytes(8) + kind)
            sizes = box(b"stsz", bytes(4) + (1).to_bytes(4, "big") + count.to_bytes(4, "big"))
            return box(b"trak", box(b"mdia", hdlr + box(b"minf", box(b"stbl", sizes))))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "request.mp4"
            path.write_bytes(box(b"moov", track(b"soun", 999) + track(b"vide", 107)))
            run = sample([], "auto", False)
            run["metadata"].update(output={"path": path.name}, response={"peak_memory_mb": 46676})
            with patch("evidence.subprocess.run", side_effect=FileNotFoundError()):
                m = resolve([run], path.parent, "MiB")[0]["metadata"]
            self.assertEqual(m["output_frames"], 107)
            self.assertEqual(m["api_peak_gpu_gb"], 46676 * 2**20 / 1e9)

    def test_independent_forward_artifact(self):
        from pdf_report import forward_document
        data = {"source": "other-request.trace.gz", "markers": [],
                "forwards": [{"start_ts": 100, "cpu_ms": 20, "blocks": [{"block": "1", "cpu_ms": 14}]},
                             {"start_ts": 200, "cpu_ms": 30, "blocks": [{"block": "1", "cpu_ms": 24}]}]}
        html = forward_document(data)
        self.assertIn("<td>1</td><td>14</td><td>24</td>", html)
        self.assertIn("未记录", html)
        self.assertIn("other-request.trace.gz", html)
        self.assertEqual(html.count("<h2>"), 3)
        from pdf_report import METRICS, metric_summary
        self.assertTrue(all(name in html.split("<h2>2.")[0] for name, _, _ in METRICS))
        run = sample([], "auto", False)
        run["metadata"]["request_id"] = "baseline-request"
        combined = forward_document(data, run)
        first = combined.split("<h2>2.")[0]
        self.assertIn(metric_summary([run]), first)
        self.assertIn("baseline-request", first)
        self.assertIn("other-request.trace.gz", first)
        self.assertEqual(combined.split("<h2>2.")[1], html.split("<h2>2.")[1])

    def test_harness_stage_only_evidence(self):
        from evidence import resolve
        from pdf_report import document, request_metrics
        run = sample([], "auto", False)
        run["metadata"].update(request_id="one", response={"peak_memory_mb": 46676},
                               output={"path": "/remote/one.mp4", "bytes": 3},
                               clock={"t0_wall_ns": 1000}, timing_boundaries={"client_end_to_end": "POST to MP4"})
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "one.mp4").write_bytes(b"mp4")
            with patch("evidence.subprocess.run") as probe:
                probe.return_value.stdout = '{"streams":[{"nb_frames":"107"}]}'
                enriched = resolve([run], Path(folder))
                metrics = request_metrics(enriched[0])
                self.assertEqual(enriched[0]["metadata"]["output_frames"], 107)
                self.assertEqual(metrics[2:5], [46.676, 1, None])
                self.assertNotIn("GPU ms</th>", document(enriched, "full"))
                run["metadata"]["output"]["bytes"] = 55
                self.assertIsNone(resolve([run], Path(folder))[0]["metadata"]["output_frames"])
                self.assertEqual(probe.call_count, 1)
        self.assertNotIn("observed_concurrency", run["metadata"])

    def test_observed_overlap_and_first_frame(self):
        from evidence import client_peak
        runs = []
        for i, start in enumerate([0, 5, 10]):
            rec = Recorder({"roles": []}, {"request_id": str(i), "batch_id": "b",
                           "timing_boundaries": {"client_end_to_end": "read"},
                           "clock": {"t0_wall_ns": start, "domain": "client"}})
            with rec.span("end_to_end"):
                rec.mark_first_frame()
                rec.mark_first_frame()
            run = rec.result()
            self.assertGreaterEqual(run["metadata"]["first_frame_latency_s"], 0)
            run["spans"][0].update(start_ns=0, end_ns=10)
            runs.append(run)
        self.assertEqual(client_peak(runs), 2)
        runs[-1]["metadata"]["batch_id"] = "other"
        self.assertIsNone(client_peak(runs))

    def test_simple_metrics_and_modes(self):
        from pdf_report import document, request_metrics
        rec = Recorder({"roles": [], "detail": "deep", "report_mode": "simple"},
                       {"output_frames": 40, "api_peak_gpu_gb": 19.5,
                        "observed_concurrency": 2, "first_frame_latency_s": 0.3})
        rec.regen_skipped()
        with rec.span("end_to_end"):
            with rec.span("denoise_step", level=3):
                pass
        run = rec.result()
        run["spans"][0]["wall_ms"] = 2000
        self.assertEqual(len(run["spans"]), 1)
        self.assertEqual(request_metrics(run), [2, 20, 19.5, 2, 0.3, None, None])
        self.assertEqual(document([run, run], "simple").count("<h2>"), 3)
        self.assertEqual(plan({"report_mode": "full"})["detail"], "detailed")

    def test_decode_overlap_and_missing_regen(self):
        from pdf_report import request_metrics
        run = sample([], "auto", False)
        def interval(name, start, stop):
            return {"name": name, "phase": "base", "status": "measured",
                    "start_ns": int(start*1e9), "end_ns": int(stop*1e9)}
        run["spans"] += [interval("denoising", 1, 3), interval("video_vae_decode", 3, 5)]
        self.assertEqual(request_metrics(run)[-2:], [2, None])
        run["spans"].append(interval("audio_vae_decode", 4, 6))
        self.assertEqual(request_metrics(run)[-2:], [2, 3])
        run["regeneration"]["execution"] = "executed"
        self.assertEqual(request_metrics(run)[-2:], [None, None])

    def test_steps_are_not_always_forward_count(self):
        self.assertIsNone(plan({"sampling_steps": 4})["expected_forwards"])
        p = plan({"sampling_steps": 4, "forward_rule": "sigma_intervals"})
        self.assertEqual(p["expected_forwards"], 3)
        for value in (True, 0, -1, 3.5):
            with self.assertRaises(ValueError):
                plan({"sampling_steps": value})

    def test_stage_only_report_and_trace_coverage(self):
        from report import render
        rec = Recorder({"roles": [], "sampling_steps": 4, "forward_rule": "sigma_intervals"},
                       {"dit_forwards": 3, "profiled_forwards": 2,
                        "unavailable": {"gpu_timeline": "CUPTI <unavailable>"}})
        with rec.span("denoising"):
            pass
        run = rec.result()
        html = render(run)
        for label in ("GPU 区间计时缺测", "逐步去噪耗时缺测", "Block 与内部算子耗时缺测",
                      "CUPTI &lt;unavailable&gt;", "<td>4</td><td>3</td><td>3</td><td>2</td>"):
            self.assertIn(label, html)
        run["spans"][0]["gpu_ms"] = 0.0
        self.assertNotIn("GPU 区间计时缺测", render(run))
        for key in ("sampling_steps", "forward_rule", "expected_forwards"):
            del run["plan"][key]
        self.assertIn("Base 采样与覆盖", render(run))

    def test_compare_guards_sampling_steps(self):
        a, b = sample([], "auto", False), sample([], "auto", False, precision="int8")
        a["plan"]["sampling_steps"], b["plan"]["sampling_steps"] = 4, 20
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            compare([[a], [b]], "precision")

    def test_optional_cuda_failure_keeps_work_and_report(self):
        from report import render
        rec = Recorder({"roles": []})
        calls = []
        with patch.dict(sys.modules, torch=None):
            with rec.span("text_encoder", stream=object()):
                calls.append(True)
        run = rec.result()
        self.assertEqual(calls, [True])
        self.assertIsNone(run["spans"][0]["gpu_ms"])
        self.assertIn("event setup", render(run))

    def test_compare_checks_media_roles(self):
        first = sample(["first_frame"], "auto", False)
        last = sample(["last_frame"], "auto", False, precision="int8")
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            compare([[first], [last]], "precision")

    def test_matrix(self):
        tasks = [(r, "FL2VA") for r in (["first_frame"], ["last_frame"], ["first_frame", "last_frame"])]
        tasks += [([], "T2VA"), (["reference_image"], "Ref2VA"),
                  (["reference_video", "reference_audio"], "Ref2VA")]
        for (roles, task), policy, enabled in product(tasks, ("auto", "include", "exclude"), (False, True)):
            with self.subTest(roles=roles, policy=policy, enabled=enabled):
                run = sample(roles, policy, enabled)
                self.assertEqual(run["plan"]["task"], task)
                self.assertEqual(run["regeneration"]["execution"], "executed" if enabled else "skipped")
                status = ("excluded" if policy == "exclude" else "measured") if enabled else "skipped"
                self.assertEqual(run["regeneration"]["timing"], status)
                rows = [r for r in run["spans"] if r["phase"] == "regen"]
                self.assertEqual(len(rows), 2 if status == "measured" else 0)
                self.assertEqual(sum(r["phase"] == "base" for r in run["spans"]), 2)
                if rows:
                    self.assertEqual(rows[1]["parent"], rows[0]["id"])
                targets = run["plan"]["base_candidates"]
                self.assertEqual("last_frame_prepare" in targets, "last_frame" in roles)
                self.assertEqual("reference_pack" in targets, task == "Ref2VA")
                self.assertEqual("audio_condition_encode" in targets, "reference_audio" in roles)

    def test_unknown_conflict(self):
        for roles in (None, ["image"], ["first_frame", "reference_image"]):
            self.assertEqual(plan({"roles": roles})["task"], "unknown")
        conflict = plan({"roles": [], "runtime_task": "ref2va"})
        self.assertEqual(conflict["task"], "Ref2VA")
        self.assertTrue(conflict["warnings"])
        self.assertEqual(Recorder({}).result()["regeneration"]["timing"], "unavailable")

    def test_diffusers_mapping(self):
        image_ref = type("MiniMaxH3ImageReference", (), {})()
        self.assertEqual(diffusers_roles({"image": object(), "last_image": object()}),
                         ["first_frame", "last_frame"])
        self.assertEqual(diffusers_roles({"references": [image_ref]}), ["reference_image"])

    def test_failure_and_granularity(self):
        rec = Recorder({"roles": []})
        with self.assertRaises(RuntimeError):
            with rec.regeneration():
                with rec.span("block", level=3):
                    raise RuntimeError("simulated")
        run = rec.result()
        self.assertEqual(run["regeneration"]["execution"], "failed")
        self.assertEqual([r["status"] for r in run["spans"]], ["failed"])
        run = sample([], "include", True, "regen")
        self.assertEqual([r["phase"] for r in run["spans"]], ["request", "regen", "regen"])

    def test_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            request = tmp / "request.json"
            request.write_text('{"roles":["last_frame"]}', encoding="utf-8")
            def cli(script, *args):
                return subprocess.check_output([sys.executable, "-X", "utf8", SCRIPTS / script, *args],
                                               encoding="utf-8")
            self.assertEqual(json.loads(cli("profile_h3.py", request))["task"], "FL2VA")
            a, b = tmp / "a.json", tmp / "b.json"
            for file, precision in ((a, "bf16"), (b, "int8")):
                file.write_text(json.dumps(sample([], "auto", True, precision=precision)), encoding="utf-8")
            out = tmp / "report.html"
            cli("report.py", a, out)
            self.assertIn("<svg", out.read_text(encoding="utf-8"))
            import pymupdf
            for mode in ("simple", "full"):
                cli("report.py", a, out, "--mode", mode)
                with pymupdf.open(out.with_suffix(".pdf")) as pdf:
                    text = "".join(page.get_text() for page in pdf).replace(" ", "")
                for heading in ("阶段明细", "逐步去噪", "TransformerBlock明细"):
                    self.assertIn(heading, text)
            report = json.loads(cli("compare.py", "--baseline", a, "--candidate", b, "--vary", "precision"))
            self.assertEqual(report["variants"], ["bf16", "int8"])
            self.assertIsNone(report["baseline"]["base_mean_forward_gpu_ms"])
            mismatched = sample([], "auto", False, precision="int8")
            with self.assertRaises(ValueError):
                compare([[sample([], "auto", True)], [mismatched]], "precision")


if __name__ == "__main__":
    unittest.main()
