"""Exercise the portable collectors without loading a model."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from measure_portable import capture
from pdf_report import request_metrics


# Top-level MP4 boxes for container-completeness tests.
MP4 = bytes.fromhex("000000146674797069736f6d0000000069736f6d"
                    "000000106d6f6f760000000866726565000000096d64617400")


class PortableTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def cli(self, name, *args):
        return subprocess.run([sys.executable, "-B", "-X", "utf8", SCRIPTS / "measure_portable.py",
                               "--out-dir", self.root / name, "--backend", "fixture", *args],
                              capture_output=True, encoding="utf-8", timeout=20,
                              env={**os.environ, "NO_PROXY": "127.0.0.1"})

    def record(self, name):
        return json.loads((self.root / name / "run.json").read_text(encoding="utf-8"))

    def test_http_and_submission_only(self):
        requests = []

        class Service(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                requests.append(self.rfile.read(int(self.headers["Content-Length"])))
                done = self.path == "/generate"
                blob = MP4 if done else b'{"job_id": "pending"}'
                self.send_response(200 if done else 202)
                self.send_header("Content-Type", "video/mp4" if done else "application/json")
                self.send_header("Content-Length", str(len(blob)))
                self.send_header("X-Request-ID", "server-test")
                self.end_headers()
                self.wfile.write(blob)

        with HTTPServer(("127.0.0.1", 0), Service) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                payload = self.root / "request.json"
                body = b'{"custom_schema": 7}'
                payload.write_bytes(body)
                url = f"http://127.0.0.1:{server.server_port}"
                for name in ("generate", "submit"):
                    proc = self.cli(name, "--url", f"{url}/{name}", "--payload", payload)
                    self.assertEqual(proc.returncode == 0, name == "generate", proc.stderr)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(requests, [body, body])
        self.assertEqual((self.root / "generate/output.mp4").read_bytes(), MP4)
        ok = self.record("generate")
        self.assertEqual(ok["metadata"]["request_id"], "server-test")
        self.assertEqual(ok["regeneration"]["execution"], "unknown")
        self.assertEqual(ok["plan"]["task"], "unknown")
        self.assertEqual(request_metrics(ok)[4:], [None, None, None])
        self.assertFalse((self.root / "submit/output.mp4").exists())
        self.assertTrue(all(x is None for x in request_metrics(self.record("submit"))))

    def test_existing_client_and_failures(self):
        source = self.root / "seed.mp4"
        source.write_bytes(MP4)
        plan = self.root / "plan.json"
        plan.write_text('{"roles":["last_frame"]}')
        cmd = ("--plan", plan, "--command", sys.executable, "-c",
               "import shutil, sys; shutil.copyfile(sys.argv[1], sys.argv[2])", source, "{output}")
        ok = self.cli("client with spaces", *cmd)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        record = self.record("client with spaces")
        self.assertEqual(record["plan"]["task"], "FL2VA")
        self.assertGreater(request_metrics(record)[0], 0)
        self.assertNotEqual(self.cli("client with spaces", *cmd).returncode, 0)
        self.assertEqual(self.record("client with spaces"), record)
        source.write_bytes(MP4[:-1])
        self.assertNotEqual(self.cli("truncated", *cmd).returncode, 0)
        self.assertFalse((self.root / "truncated/output.mp4").exists())
        bad = self.cli("failed", "--command", sys.executable, "-c", "raise SystemExit(7)", "{output}")
        self.assertNotEqual(bad.returncode, 0)
        self.assertEqual(self.record("failed")["metadata"]["exit_code"], 7)
        self.assertNotEqual(self.cli("no-movie", "--command", sys.executable, "-c", "pass", "{output}").returncode, 0)
        self.assertEqual(self.record("no-movie")["spans"][0]["status"], "failed")

    def test_local_stages_and_block(self):
        plan = {"roles": ["reference_image"], "report_mode": "full"}
        with capture(self.root / "local", backend="custom-python", boundary="test", plan=plan) as (rec, out):
            with rec.span("denoising"):
                with rec.span("denoise_step", level=3, step_index=0):
                    with rec.span("block", level=3, block_id=17, step_index=0):
                        pass
            with rec.span("vae_decode"):
                pass
            rec.regen_skipped()
            out.write_bytes(MP4)
        run = self.record("local")
        self.assertEqual(run["plan"]["task"], "Ref2VA")
        self.assertTrue(all(x is not None for x in request_metrics(run)[5:]))
        self.assertEqual(run["spans"][3]["parent"], run["spans"][2]["id"])
        self.assertIsNone(run["spans"][3]["gpu_ms"])


if __name__ == "__main__":
    unittest.main()
