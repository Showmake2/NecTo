"""HTTP contract checks and an opt-in real BB150k CPU forward pass."""
from contextlib import contextmanager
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

WEB = Path(__file__).resolve().parents[1]
ROOT = WEB.parent
SHA = "a51395cc5e4d4862c163e2ffb0e9a65422153b3e9f4ee16ffe896906a306d890"


@contextmanager
def server(*args):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="NecTo-Web-test-") as directory:
        path = Path(directory)
        env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        with (path / "server.log").open("w+") as log:
            process = subprocess.Popen([sys.executable, str(WEB / "NecTo_web.py"), "--no-browser", "--port", str(port),
                "--receipt", str(path / "startup.json"), *args], cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT)
            base = f"http://127.0.0.1:{port}"
            def call(endpoint, payload=None, token="", raw=False, headers=None):
                data = None if payload is None else json.dumps(payload).encode()
                request_headers = dict(headers or {})
                if payload is not None:
                    request_headers.update({"Content-Type": "application/json", "Origin": base, "X-NecTo-Token": token})
                with urlopen(Request(base + endpoint, data=data, headers=request_headers), timeout=30) as response:
                    body = response.read()
                    return body if raw else json.loads(body)
            deadline = time.monotonic() + 150
            try:
                while True:
                    try:
                        status = call("/api/status")
                        break
                    except (URLError, TimeoutError):
                        if process.poll() is not None or time.monotonic() > deadline:
                            log.flush()
                            raise AssertionError("NecTo web did not start:\n" + (path / "server.log").read_text())
                        time.sleep(.1)
                yield call, status, path
            finally:
                if os.name == "nt":
                    # The Windows venv launcher owns a real Python child. Killing
                    # only the launcher leaves the child holding server.log open.
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20, check=False)
                else:
                    process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                destination = os.environ.get("NECTO_WEB_VALIDATION_OUTPUT")
                if destination:
                    import shutil
                    saved = Path(destination)
                    saved.mkdir(parents=True, exist_ok=True)
                    identifier = str(process.pid)
                    for name in ("startup.json", "server.log"):
                        if (path / name).is_file():
                            shutil.copy2(path / name, saved / f"{identifier}-{name}")
                # The Windows launcher can finish just before its real Python
                # child's inherited log handle is released. Reap only this
                # fixture's log after closing our own handle, with a bounded
                # wait, before TemporaryDirectory removes the directory.
                log.close()
                if os.name == "nt":
                    for attempt in range(30):
                        try:
                            (path / "server.log").unlink(missing_ok=True)
                            break
                        except PermissionError:
                            if attempt == 29:
                                raise
                            time.sleep(.1)


class WebHTTP(unittest.TestCase):
    def test_missing_checkpoint_is_actionable_and_never_infers(self):
        with server("--checkpoint", str(WEB / "missing-test-checkpoint.pt")) as (call, status, directory):
            self.assertFalse(status["ready"])
            self.assertIn("Checkpoint not found", status["reason"])
            self.assertEqual(status["model"]["checkpoint_sha256"], SHA)
            self.assertFalse(status["reference_replay"])
            with self.assertRaises(HTTPError) as error:
                call("/healthz")
            self.assertEqual(error.exception.code, 503)
            page = call("/", raw=True).decode()
            self.assertIn("Mutation Studio", page)
            self.assertNotIn("A1 seed42", page)
            for source in ("app.js", "style.css", "vendor/3Dmol-min.js"):
                self.assertGreater(len(call("/static/" + source, raw=True)), 100)
            pdb = call("/examples/1UBQ.pdb", raw=True).decode()
            structure = call("/api/structures", dict(pdb=pdb, name="1UBQ.pdb"), status["token"])
            self.assertEqual(len(structure["residues"]), 76)
            with self.assertRaises(HTTPError) as error:
                call("/api/jobs", dict(structure_id=structure["id"], task="stability", left=["A"], right=[],
                    mutations=[dict(chain="A", number=27, insertion="", wt="K", mutant="R")]), status["token"])
            self.assertEqual(error.exception.code, 503)
            with self.assertRaises(HTTPError) as error:
                call("/api/structures", dict(pdb=pdb), "invalid-token")
            self.assertEqual(error.exception.code, 403)
            with self.assertRaises(HTTPError) as error:
                call("/", headers={"Host":"external.example"})
            self.assertEqual(error.exception.code, 403)
            receipt = json.loads((directory / "startup.json").read_text())
            self.assertGreater(receipt["pid"], 0)
            if os.name == "posix" and Path("/proc").is_dir():
                self.assertEqual(receipt["comm"], "NecTo-Web")
                self.assertEqual(Path(receipt["argv"][0]).name, "NecTo-Web")

    @unittest.skipUnless(os.environ.get("NECTO_WEB_REAL_SMOKE") == "1", "Set NECTO_WEB_REAL_SMOKE=1 for a real CPU forward pass")
    def test_real_frozen_cpu_forward_pass(self):
        args = []
        if os.environ.get("NECTO_CHECKPOINT"):
            args = ["--checkpoint", os.environ["NECTO_CHECKPOINT"]]
        with server("--device", "cpu", *args) as (call, status, _):
            self.assertTrue(status["ready"], status.get("reason"))
            self.assertEqual(status["model"].get("checkpoint_sha256") or status["model"].get("inference_checkpoint_sha256"), SHA)
            token = status["token"]
            pdb = call("/examples/1UBQ.pdb", raw=True).decode()
            structure = call("/api/structures", dict(pdb=pdb, name="1UBQ.pdb"), token)
            job = call("/api/jobs", dict(structure_id=structure["id"], task="stability", left=["A"], right=[],
                mutations=[dict(chain="A", number=27, insertion="", wt="K", mutant="R")]), token)
            deadline = time.monotonic() + 180
            while job["status"] in ("queued", "running"):
                self.assertLess(time.monotonic(), deadline, "Real inference timed out")
                time.sleep(.1)
                job = call("/api/jobs/" + job["id"])
            self.assertEqual(job["status"], "completed", job)
            self.assertTrue(math.isfinite(job["result"]["score"]))
            self.assertEqual(job["result"]["checkpoint_sha256"], SHA)
            self.assertIn("scoring_mode", job["result"])
            downloaded = call("/api/jobs/" + job["id"] + "/json")
            self.assertEqual(downloaded["result"], job["result"])
            self.assertIn(SHA, call("/api/jobs/" + job["id"] + "/csv", raw=True).decode())

    @unittest.skipUnless(os.environ.get("NECTO_WEB_REAL_SMOKE") == "1", "Set NECTO_WEB_REAL_SMOKE=1 for current-paper studio checks")
    def test_studio_screen_explanation_and_current_figure5_atoms(self):
        with server("--device", "cpu") as (call, status, _):
            self.assertTrue(status["ready"], status.get("reason"))
            self.assertTrue(status["atom_explanations"]["enabled"])
            token = status["token"]
            def finish(job, endpoint):
                deadline = time.monotonic() + 180
                while job["status"] in ("queued", "running"):
                    self.assertLess(time.monotonic(), deadline, "Studio inference timed out")
                    time.sleep(.1)
                    job = call(endpoint)
                self.assertEqual(job["status"], "completed", job)
                return job["result"]
            structure = call("/api/structures", dict(pdb=call("/examples/1UBQ.pdb", raw=True).decode(), name="1UBQ.pdb"), token)
            job = call("/api/jobs", dict(structure_id=structure["id"], task="ddg", left=["A"], right=[],
                mutation_count=1, region="selected", selected=["A:27"], direction="increase", top_k=20, alphabet="AR"), token)
            result = finish(job, "/api/jobs/"+job["id"])
            self.assertEqual(len(result["candidates"]), 2)
            self.assertTrue(result["global_optimum_verified"])
            self.assertEqual(result["scoring_mode"], "interaction_only")
            self.assertFalse(result["reference_replay"])
            entry = call("/api/jobs/"+job["id"]+"/explanations", dict(rank=1), token)
            explanation = finish(entry, "/api/jobs/"+job["id"]+"/explanations/1")
            self.assertTrue(explanation["reconciled"])
            self.assertAlmostEqual(math.fsum(row["total"] for row in explanation["residues"]), result["candidates"][0]["score"], places=8)
            self.assertEqual(explanation["pair_sum"], 0.)
            self.assertIn("atom_terms", call("/api/jobs/"+job["id"]+"/explanations/1/csv", raw=True).decode())
            self.assertEqual(len(call("/api/jobs/"+job["id"]+"/json")["candidates"]), 2)
            pdb_path = ROOT / "data/paper/result_05/pcna/7KQ1.pdb"
            if not pdb_path.is_file():
                self.skipTest("Paper data package is needed for Figure 5 forward verification")
            structure = call("/api/structures", dict(pdb=pdb_path.read_text(), name="7KQ1.pdb"), token)
            job = call("/api/atom-explanations", dict(structure_id=structure["id"], left=["A"], right=["B"],
                residue_id="B:146", mutant="R"), token)
            atom = finish(job, "/api/atom-explanations/"+job["id"])
            self.assertEqual((atom["model"], atom["readout"], atom["checkpoint_sha256"]), ("BB150k", "I", SHA))
            self.assertFalse(atom["reference_replay"])
            self.assertEqual(atom["structure_sha256"], structure["sha256"])
            self.assertEqual((atom["left"], atom["right"]), (["A"], ["B"]))
            self.assertEqual(len(atom["rows"]), 74)
            self.assertEqual(len(atom["alternatives"]), 19)
            self.assertNotIn("S", [row["mutant"] for row in atom["alternatives"]])
            self.assertEqual(1+sum(row["score"] > atom["score"] for row in atom["alternatives"]), 3)
            self.assertAlmostEqual(atom["score"], .9228486981863853, delta=1e-5)
            self.assertAlmostEqual(math.fsum(row["delta"] for row in atom["rows"]), atom["score"], places=10)
            his44 = next(row for row in atom["rows"] if (row["chain"], row["number"], row["atom_name"]) == ("A", 44, "O"))
            self.assertEqual((his44["residue"], his44["serial"]), ("HIS", 328))
            self.assertAlmostEqual(his44["wt"], -.007732647005468607, delta=1e-6)
            self.assertAlmostEqual(his44["mutant"], -.08511630445718765, delta=1e-6)
            self.assertAlmostEqual(his44["delta"], .07738365745171905, delta=1e-6)
            if os.environ.get("NECTO_WEB_VALIDATION_OUTPUT"):
                output = Path(os.environ["NECTO_WEB_VALIDATION_OUTPUT"])
                output.mkdir(parents=True, exist_ok=True)
                (output / "figure5_fresh_atom_forward.json").write_text(json.dumps(atom, indent=2), encoding="utf-8")

    @unittest.skipUnless(os.environ.get("NECTO_WEB_REAL_SMOKE") == "1", "Set NECTO_WEB_REAL_SMOKE=1 for joint-interface verification")
    def test_joint_ppi_studio_matches_core_and_retains_masked_pair_terms(self):
        with server("--device", "cpu") as (call, status, _):
            self.assertTrue(status["ready"], status.get("reason"))
            token = status["token"]
            structure = call("/api/structures", dict(pdb=call("/examples/2PTC.pdb", raw=True).decode(), name="2PTC.pdb"), token)
            def finish(job, endpoint):
                deadline = time.monotonic() + 180
                while job["status"] in ("queued", "running"):
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.1); job = call(endpoint)
                self.assertEqual(job["status"], "completed", job)
                return job["result"]
            job = call("/api/jobs", dict(structure_id=structure["id"], task="ppi", left=["E"], right=["I"],
                mutation_count=2, region="selected", selected=["E:189", "I:15"], direction="increase", top_k=5, alphabet="R"), token)
            screen = finish(job, "/api/jobs/"+job["id"])
            self.assertEqual(screen["scoring_mode"], "I")
            self.assertEqual(len(screen["candidates"]), 1)
            direct = call("/api/jobs", dict(structure_id=structure["id"], task="binding", left=["E"], right=["I"], mutations=[
                dict(chain="E", number=189, insertion="", wt="D", mutant="R"),
                dict(chain="I", number=15, insertion="", wt="K", mutant="R")]), token)
            direct = finish(direct, "/api/jobs/"+direct["id"])
            self.assertEqual(direct["scoring_mode"], "I")
            self.assertAlmostEqual(direct["score"], screen["candidates"][0]["score"], places=8)
            entry = call("/api/jobs/"+job["id"]+"/explanations", dict(rank=1), token)
            explanation = finish(entry, "/api/jobs/"+job["id"]+"/explanations/1")
            self.assertEqual(len(explanation["masked_pairs"]), 1)
            self.assertGreater(abs(explanation["pair_sum"]), 1e-10)
            self.assertTrue(all(row["cross_partner"] for row in explanation["pairs"]))
            self.assertAlmostEqual(explanation["atom_sum"]+explanation["pair_sum"], direct["score"], places=8)
            self.assertAlmostEqual(math.fsum(row["total"] for row in explanation["residues"]), direct["score"], places=8)


if __name__ == "__main__":
    unittest.main()
