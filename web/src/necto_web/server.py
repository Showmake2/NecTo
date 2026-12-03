"""Loopback HTTP UI. Missing assets are reported, never replaced by predictions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
from pathlib import Path
import secrets
import threading
import time
import traceback
from urllib.parse import urlsplit
import webbrowser

from .structures import parse_pdb
from .backend import Backend
from .studio import Cancelled, validate_search

ROOT = Path(__file__).resolve().parent
AA = "ACDEFGHIKLMNPQRSTVWY"


def mutations_for(structure, rows):
    if not isinstance(rows, list) or not 1 <= len(rows) <= 20:
        raise ValueError("Provide 1–20 substitutions for one jointly scored variant.")
    lookup = {(r["chain"], r["number"], r["icode"]): r for r in structure["residues"]}
    mutations, seen = [], set()
    for row in rows:
        if not isinstance(row, dict) or type(row.get("number")) is not int:
            raise ValueError("Each substitution needs chain, integer number, insertion, wt and mutant.")
        key = (row.get("chain"), row["number"], row.get("insertion", ""))
        residue = lookup.get(key)
        if key in seen or not residue or not residue["mutable"]:
            raise ValueError("Substitutions must identify distinct residues with complete backbone.")
        if row.get("wt") != residue["aa"]:
            raise ValueError(f"WT identity mismatch at {residue['id']}; the structure contains {residue['aa']}.")
        if row.get("mutant") not in AA or len(row["mutant"]) != 1 or row["mutant"] == row["wt"]:
            raise ValueError("Choose a different standard amino acid for each substitution.")
        seen.add(key)
        mutations.append(dict(chain=key[0], number=key[1], insertion=key[2], wt=row["wt"], mutant=row["mutant"]))
    return mutations


class Application:
    def __init__(self, checkpoint, device, data_root):
        self.backend = Backend(checkpoint, device, data_root)
        self.token = secrets.token_urlsafe(32)
        self.structures, self.jobs, self.atom_jobs = {}, {}, {}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="NecTo")

    def upload(self, text, name):
        structure = parse_pdb(text)
        structure.update(id=secrets.token_hex(12), name=str(name)[:120])
        with self.lock:
            if len(self.structures) >= 8:
                self.structures.pop(next(iter(self.structures)))
            self.structures[structure["id"]] = structure
        return structure

    def start(self, payload):
        health = self.backend.health()
        if not health["ready"]:
            raise RuntimeError(health["reason"])
        with self.lock:
            if self.busy():
                raise ValueError("One inference is already running; wait for it to finish.")
            structure = self.structures.get(payload.get("structure_id"))
            if structure is None:
                raise ValueError("Upload the PDB again; this local session has expired.")
            task = payload.get("task")
            if task in ("ddg", "ppi"):
                request = validate_search(structure, payload)
                return self.start_search(structure, request)
            if task not in ("stability", "binding"):
                raise ValueError("Choose stability or binding.")
            left, right = payload.get("left", []), payload.get("right", [])
            if (not isinstance(left, list) or not isinstance(right, list) or not left
                    or any(chain not in structure["chains"] for chain in left + right)
                    or len(set(left + right)) != len(left + right)):
                raise ValueError("Select valid, non-overlapping partner chains.")
            if task == "stability" and (len(left) != 1 or right):
                raise ValueError("Stability scoring requires one protein chain.")
            if task == "binding" and not right:
                raise ValueError("Binding scoring requires two partners.")
            mutations = mutations_for(structure, payload.get("mutations"))
            if any(m["chain"] not in left + right for m in mutations):
                raise ValueError("Every substitution must belong to a selected chain.")
            request = dict(task=task, mutations=mutations, left=left, right=right)
            if len(self.jobs) >= 24:
                self.jobs.pop(next(iter(self.jobs)))
            job = dict(id=secrets.token_hex(12), status="queued", request=request,
                       input_sha256=structure["sha256"], created=time.time())
            self.jobs[job["id"]] = job
        self.pool.submit(self.run, job, structure, request)
        return job.copy()

    def public(self, job):
        return {key: value for key, value in job.items() if not key.startswith("_")}

    def busy(self):
        return any(job["status"] in ("queued", "running") or any(
            entry["status"] in ("queued", "running") for entry in job.get("_explanations", {}).values())
            for job in list(self.jobs.values()) + list(self.atom_jobs.values()))

    def start_search(self, structure, request):
        # Caller holds the application lock, including validation and insertion.
        if len(self.jobs) >= 24:
            self.jobs.pop(next(iter(self.jobs)))
        job = dict(id=secrets.token_hex(12), status="queued", phase="Preparing BB150k context",
                   done=0, total=1, request=request, created=time.time(), input_sha256=structure["sha256"],
                   _cancel=threading.Event(), _structure=structure, _explanations={})
        self.jobs[job["id"]] = job
        self.pool.submit(self.run, job, structure, request)
        return self.public(job)

    def explanation(self, identifier, rank):
        with self.lock:
            job = self.jobs.get(identifier)
            if not job or job["status"] != "completed" or "candidates" not in job.get("result", {}):
                raise ValueError("Complete a mutation screen before explaining a candidate.")
            if type(rank) is not int or not 1 <= rank <= len(job["result"]["candidates"]):
                raise ValueError("Choose a valid candidate rank.")
            cache = job["_explanations"]
            if rank in cache and cache[rank]["status"] != "failed":
                return cache[rank].copy()
            if self.busy():
                raise ValueError("Wait for the current inference or explanation to finish.")
            if len(cache) >= 32:
                cache.pop(next(iter(cache)))
            entry = dict(status="queued", candidate_rank=rank)
            cache[rank] = entry
        self.pool.submit(self.run_explanation, job, entry, rank)
        return entry.copy()

    def run_explanation(self, job, entry, rank):
        with self.lock:
            entry["status"] = "running"
        try:
            result = self.backend.explain(job["_structure"], job["request"], job["result"]["candidates"][rank-1])
            json.dumps(result, allow_nan=False)
            with self.lock:
                entry.update(status="completed", result=result)
        except Exception as error:
            traceback.print_exc()
            with self.lock:
                entry.update(status="failed", error=str(error))

    def start_atom(self, payload):
        self.backend.require_engine()
        with self.lock:
            if self.busy():
                raise ValueError("Wait for the current inference or explanation to finish.")
            structure = self.structures.get(payload.get("structure_id"))
            if structure is None:
                raise ValueError("Upload the structure again; this local session has expired.")
            residue = next((r for r in structure["residues"] if r["id"] == payload.get("residue_id")), None)
            mutant = payload.get("mutant")
            if not residue or not residue["mutable"] or not isinstance(mutant, str) or len(mutant) != 1 or mutant not in AA or mutant == residue["aa"]:
                raise ValueError("Choose a non-native amino acid at a complete residue.")
            valid = validate_search(structure, dict(task="ppi", mutation_count=1, left=payload.get("left"),
                right=payload.get("right"), region="selected", selected=[residue["id"]], alphabet=mutant))
            request = dict(left=valid["left"], right=valid["right"], residue_id=residue["id"], mutant=mutant)
            if len(self.atom_jobs) >= 12:
                self.atom_jobs.pop(next(iter(self.atom_jobs)))
            job = dict(id=secrets.token_hex(12), status="queued", created=time.time())
            self.atom_jobs[job["id"]] = job
        self.pool.submit(self.run_atom, job, structure, request)
        return job.copy()

    def run_atom(self, job, structure, request):
        with self.lock:
            job["status"] = "running"
        try:
            result = self.backend.atom_explanation(structure, request)
            json.dumps(result, allow_nan=False)
            with self.lock:
                job.update(status="completed", result=result, completed=time.time())
        except Exception as error:
            traceback.print_exc()
            with self.lock:
                job.update(status="failed", error=str(error), completed=time.time())

    def run(self, job, structure, request):
        with self.lock:
            job["status"] = "running"
        try:
            if request["task"] in ("ddg", "ppi"):
                def progress(**updates):
                    with self.lock:
                        job.update(updates)
                result = self.backend.search(structure, request, progress, job["_cancel"].is_set)
                if job["_cancel"].is_set():
                    raise Cancelled()
            else:
                result = self.backend.score(structure["pdb"], request)
            # Reject non-JSON/non-finite backend output before marking a run complete.
            json.dumps(result, allow_nan=False)
            with self.lock:
                job.update(status="completed", result=result, completed=time.time(), phase="Screen complete",
                           done=job.get("total", 1))
        except Cancelled:
            with self.lock:
                job.update(status="cancelled", phase="Screen cancelled", completed=time.time())
        except Exception as error:
            traceback.print_exc()
            with self.lock:
                job.update(status="failed", error=str(error), completed=time.time())


class Handler(BaseHTTPRequestHandler):
    server_version = "NecTo-BB150k/0.1"

    def log_message(self, *_):
        pass

    @property
    def app(self):
        return self.server.app

    def send(self, value, status=200, kind="application/json", filename=None):
        if kind == "application/json":
            value = json.dumps(value, allow_nan=False).encode()
        elif isinstance(value, str):
            value = value.encode()
        self.send_response(status)
        for key, val in {"Content-Type": kind, "Content-Length": str(len(value)),
                "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY",
                "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'"}.items():
            self.send_header(key, val)
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        try:
            self.wfile.write(value)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def allowed(self):
        return self.headers.get("Host", "").split(":")[0] in ("localhost", "127.0.0.1")

    def do_GET(self):
        if not self.allowed():
            return self.send({"error": "Use localhost or 127.0.0.1."}, 403)
        path = urlsplit(self.path).path
        try:
            if path in ("/api/status", "/healthz"):
                status = self.app.backend.health()
                if path == "/api/status":
                    status["token"] = self.app.token
                return self.send(status, 200 if path == "/api/status" or status["ready"] else 503)
            if path.startswith("/api/atom-explanations/"):
                with self.app.lock:
                    job = self.app.atom_jobs.get(path.removeprefix("/api/atom-explanations/"))
                    job = self.app.public(job) if job is not None else None
                return self.send(job) if job is not None else self.send({"error":"Atom explanation not found."}, 404)
            if path.startswith("/api/jobs/"):
                parts = path.split("/")
                with self.app.lock:
                    job = self.app.jobs.get(parts[3])
                    job = self.app.public(job) if job is not None else None
                if job is None:
                    return self.send({"error": "Job not found."}, 404)
                if len(parts) >= 6 and parts[4] == "explanations":
                    rank = int(parts[5])
                    with self.app.lock:
                        entry = self.app.jobs[parts[3]].get("_explanations", {}).get(rank)
                        entry = entry.copy() if entry is not None else None
                    if entry is None:
                        return self.send({"error":"Explanation not found; select Explain first."}, 404)
                    if len(parts) == 6:
                        return self.send(entry)
                    if len(parts) != 7 or parts[6] not in ("json", "csv"):
                        return self.send({"error":"Not found."}, 404)
                    if entry["status"] != "completed":
                        return self.send({"error":"Explanation is not ready."}, 409)
                    if parts[6] == "json":
                        return self.send(entry["result"], filename="NecTo-explanation.json")
                    stream = io.StringIO()
                    fields = ["residue_id", "chain", "number", "insertion", "residue", "mutated", "mutant",
                              "atom_terms", "masked_pair_terms", "total", "objective_contribution"]
                    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
                    writer.writeheader(); writer.writerows(entry["result"]["residues"])
                    return self.send(stream.getvalue(), kind="text/csv; charset=utf-8", filename="NecTo-residue-contributions.csv")
                if len(parts) == 4:
                    return self.send(job)
                if len(parts) != 5 or parts[4] not in ("json", "csv"):
                    return self.send({"error": "Not found."}, 404)
                if job["status"] != "completed":
                    return self.send({"error": "This inference has not completed."}, 409)
                if parts[4] == "json":
                    if "candidates" in job["result"]:
                        with self.app.lock:
                            explanations = {str(rank):entry["result"] for rank, entry in
                                self.app.jobs[parts[3]].get("_explanations", {}).items() if entry["status"] == "completed"}
                        return self.send(dict(job["result"], explanations=explanations), filename="NecTo-results.json")
                    return self.send(job, filename="NecTo-result.json")
                result = job["result"]
                stream = io.StringIO()
                writer = csv.writer(stream)
                if "candidates" in result:
                    writer.writerow(["rank", "mutation", "score", "task", "scoring_mode", "checkpoint_sha256",
                                     "search_method", "global_optimum_verified"])
                    for row in result["candidates"]:
                        writer.writerow([row["rank"], row["mutation"], row["score"], result["request"]["task"],
                            result["scoring_mode"], result["identity"]["checkpoint_sha256"],
                            result["search_method"], result["global_optimum_verified"]])
                    return self.send(stream.getvalue(), kind="text/csv; charset=utf-8", filename="NecTo-candidates.csv")
                writer.writerow(["model_id", "checkpoint_sha256", "task", "readout", "score", "input_sha256", "mutations"])
                writer.writerow([result.get("model_id"), result.get("checkpoint_sha256"), job["request"]["task"],
                                 result.get("readout"), result.get("score"), job["input_sha256"], json.dumps(job["request"]["mutations"])])
                return self.send(stream.getvalue(), kind="text/csv; charset=utf-8", filename="NecTo-result.csv")
            if path in ("/examples/1UBQ.pdb", "/examples/2PTC.pdb", "/examples/7KQ1.pdb"):
                return self.send((ROOT / path.removeprefix("/")).read_bytes(), kind="text/plain")
            rel = "index.html" if path == "/" else path.removeprefix("/static/")
            target = (ROOT / "static" / rel).resolve()
            if not target.is_relative_to((ROOT / "static").resolve()) or not target.is_file():
                return self.send({"error": "Not found."}, 404)
            return self.send(target.read_bytes(), kind=mimetypes.guess_type(target.name)[0] or "application/octet-stream")
        except Exception as error:
            return self.send({"error": str(error)}, 400)

    def do_POST(self):
        if not self.allowed() or not secrets.compare_digest(self.headers.get("X-NecTo-Token", ""), self.app.token):
            return self.send({"error": "Refresh the page to start a local session."}, 403)
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            return self.send({"error": "Cross-origin request rejected."}, 403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 12_000_000:
                raise ValueError("Upload limit is 12 MB per request.")
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object.")
            path = urlsplit(self.path).path
            if path == "/api/structures":
                return self.send(self.app.upload(payload.get("pdb"), payload.get("name", "Uploaded.pdb")))
            if path == "/api/jobs":
                return self.send(self.app.start(payload), 202)
            if path == "/api/atom-explanations":
                return self.send(self.app.start_atom(payload), 202)
            if path.startswith("/api/jobs/") and path.endswith("/explanations"):
                return self.send(self.app.explanation(path.split("/")[3], payload.get("rank")), 202)
            if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                with self.app.lock:
                    job = self.app.jobs.get(path.split("/")[3])
                    if job is None:
                        return self.send({"error":"Job not found."}, 404)
                    if "_cancel" not in job:
                        return self.send({"error":"This direct inference cannot be cancelled mid-forward."}, 409)
                    job["_cancel"].set()
                return self.send({"ok":True})
            return self.send({"error": "Not found."}, 404)
        except (ValueError, TypeError, KeyError) as error:
            return self.send({"error": str(error)}, 400)
        except RuntimeError as error:
            return self.send({"error": str(error)}, 503)
        except Exception:
            traceback.print_exc()
            return self.send({"error": "Server error; inspect the terminal log."}, 500)


def process_receipt(path):
    receipt = dict(pid=os.getpid(), argv=__import__("sys").argv, process="NecTo-Web")
    if os.name == "posix" and Path("/proc/self/stat").is_file():
        import ctypes
        ctypes.CDLL(None).prctl(15, b"NecTo-Web", 0, 0, 0)
        receipt.update(comm=Path("/proc/self/comm").read_text().strip(),
            argv=Path("/proc/self/cmdline").read_bytes().decode().rstrip("\0").split("\0"),
            start_ticks=int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]))
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")


def main():
    from .process import establish_identity
    establish_identity()
    parser = argparse.ArgumentParser(description="NecTo BB150k local inference website", allow_abbrev=False)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", choices=("127.0.0.1", "0.0.0.0"), default="127.0.0.1")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    process_receipt(args.receipt)
    app = Application(args.checkpoint, args.device, args.data_root)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.app = app
    print(f"NecTo website: http://127.0.0.1:{server.server_port} | {json.dumps(app.backend.health())}", flush=True)
    if not args.no_browser:
        threading.Timer(.4, lambda: webbrowser.open(f"http://127.0.0.1:{server.server_port}")).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for job in app.jobs.values():
            if "_cancel" in job:
                job["_cancel"].set()
        server.server_close()
        app.pool.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()
