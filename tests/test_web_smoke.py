"""Real loopback HTTP smoke test. Owns and reaps one short-lived CPU server.

Run with PYTHONPATH=src python -m unittest discover -s tests -p test_web_smoke.py -v
or set PYTHONPATH to a clean wheel installation target. No permanent server is used.
"""
import csv
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SHA = "459726958d73ef27e472ae8046c1d94c9e03d4095d21376b1eac9d23fb282434"


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for the HTTP CPU smoke")
class WebSmoke(unittest.TestCase):
    def test_real_http_upload_search_explanation_and_download(self):
        env = os.environ.copy()
        # The child runs outside the source tree, including when testing a wheel.
        if env.get("PYTHONPATH"):
            env["PYTHONPATH"] = os.pathsep.join(str(Path(p).resolve()) for p in env["PYTHONPATH"].split(os.pathsep) if p)
        checkpoint = Path(env.get("NECTO_CHECKPOINT", ROOT / "weights/necto.pt")).resolve()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        token = ""

        def call(path, payload=None, *, headers=None, raw=False):
            data = None if payload is None else json.dumps(payload).encode()
            request_headers = dict(headers or {})
            if payload is not None:
                request_headers.update({"Content-Type": "application/json", "X-NecTo-Token": token, "Origin": base})
            with urlopen(Request(base + path, data=data, headers=request_headers), timeout=20) as response:
                body = response.read()
                return body if raw else json.loads(body)

        with tempfile.TemporaryDirectory(prefix="necto-http-smoke-") as directory:
            log = Path(directory) / "server.log"
            with log.open("w+") as stream:
                process = subprocess.Popen([sys.executable, "-m", "necto_web", "--no-browser", "--device", "cpu", "--port", str(port), "--checkpoint", str(checkpoint)],
                                           cwd=directory, env=env, stdout=stream, stderr=subprocess.STDOUT)
                try:
                    deadline = time.monotonic() + 120
                    while True:
                        try:
                            status = call("/api/status"); break
                        except (URLError, TimeoutError):
                            if process.poll() is not None or time.monotonic() > deadline:
                                stream.flush()
                                self.fail("HTTP server did not become ready:\n" + log.read_text())
                            time.sleep(.2)
                    self.assertTrue(status["ready"])
                    self.assertEqual(status["model"]["inference_checkpoint_sha256"], SHA)
                    self.assertEqual(status["model"]["step"], 150000)
                    token = status["token"]
                    page = call("/", raw=True).decode()
                    self.assertIn("/static/app.js", page)
                    app = call("/static/app.js", raw=True).decode()
                    self.assertIn("NecTo A1", app)
                    self.assertNotIn("NecTo F11", app)
                    self.assertTrue(call("/static/vendor/3Dmol-min.js", raw=True))
                    structure = call("/api/structures", {"pdb": (ROOT / "examples/1UBQ.pdb").read_text(), "name": "1UBQ.pdb"})
                    self.assertEqual(len(structure["residues"]), 76)
                    job = call("/api/jobs", dict(structure_id=structure["id"], task="ddg", mutation_count=1,
                                                  left=["A"], right=[], region="selected", selected=["A:27"],
                                                  alphabet="KR", direction="increase", top_k=1))
                    deadline = time.monotonic() + 120
                    while job["status"] not in ("completed", "failed", "cancelled"):
                        self.assertLess(time.monotonic(), deadline, "Search timed out")
                        time.sleep(.1); job = call("/api/jobs/" + job["id"])
                    self.assertEqual(job["status"], "completed", job)
                    result = job["result"]
                    self.assertEqual(result["scoring_mode"], "ddg_conditional_fp32")
                    self.assertEqual(result["returned_candidates"], 1)
                    self.assertTrue(result["global_optimum_verified"])
                    self.assertTrue(math.isfinite(result["candidates"][0]["score"]))
                    prefix = "/api/jobs/" + job["id"]
                    downloaded = list(csv.DictReader(io.StringIO(call(prefix + "/csv", raw=True).decode())))
                    self.assertEqual(downloaded[0]["checkpoint_sha256"], SHA)
                    self.assertEqual(downloaded[0]["scoring_mode"], "ddg_conditional_fp32")
                    explanation = call(prefix + "/explanations", {"rank": 1})
                    deadline = time.monotonic() + 120
                    while explanation["status"] not in ("completed", "failed"):
                        self.assertLess(time.monotonic(), deadline, "Explanation timed out")
                        time.sleep(.1); explanation = call(prefix + "/explanations/1")
                    self.assertEqual(explanation["status"], "completed", explanation)
                    self.assertTrue(explanation["result"]["reconciled"])
                    self.assertEqual(explanation["result"]["scoring_mode"], "ddg_conditional_fp32")
                    with self.assertRaises(HTTPError) as forbidden:
                        urlopen(Request(base + "/api/structures", data=b"{}", headers={"Content-Type": "application/json", "X-NecTo-Token": "invalid"}), timeout=5)
                    self.assertEqual(forbidden.exception.code, 403)
                finally:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
