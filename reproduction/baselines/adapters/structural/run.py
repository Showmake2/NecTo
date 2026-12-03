"""Run real structural baseline forwards on normalized, label-free JSONL requests."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import sys
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT/"code/src")]
from runtime import establish_identity
from common import MissingAsset, Unsupported, sha


def main():
    process = establish_identity("NecTo-Struct", __file__)
    os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--method", required=True, choices=("ProteinMPNN", "PottsMPNN", "COORDinator", "Caliby"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(ROOT/"data"):
        parser.error("Keep regenerated predictions outside frozen data.")
    cache = Path(os.environ.get("NECTO_BASELINE_CACHE_DIR", str(args.output.resolve().parent/".NecTo-structural-cache")))
    for env_name, child in (("TMPDIR", "tmp"), ("TORCHINDUCTOR_CACHE_DIR", "torchinductor"), ("TRITON_CACHE_DIR", "triton")):
        target = cache/child; target.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(env_name, str(target))
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    config = config.get("methods", config).get(args.method, config)
    # Relative asset paths are relative to the configuration file, not the CWD.
    for key in ("source_dir", "checkpoint", "model_hparams"):
        if key in config and not Path(config[key]).is_absolute():
            config[key] = str((args.config.resolve().parent/config[key]).resolve())
    model, load_error, load_status = None, None, None
    if not isinstance(config, dict) or not all(config.get(key) for key in ("source_dir", "checkpoint")):
        load_error, load_status = "Configure source_dir and checkpoint for "+args.method+" using config.example.json.", "missing_asset"
    adapter_pins = {name:sha(HERE/name) for name in ("run.py", "models.py", "common.py", "native_helpers.py", "source_provenance.json")}
    counts = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(args.output.name+f".{os.getpid()}.partial")
    seen = set()
    with args.input.open(encoding="utf-8") as source, temp.open("w", encoding="utf-8") as output:
        for line in source:
            if not line.strip(): continue
            request = json.loads(line)
            identifier = request["id"]
            if identifier in seen:
                raise ValueError("Duplicate request ID: "+str(identifier))
            seen.add(identifier)
            result = dict(id=identifier, method=args.method, status="error", score=None,
                protocol_id=None, input_sha256=request.get("input_sha256"), model_forward=False, reason=None,
                metadata=dict(process=process, python=sys.version, platform=platform.platform(),
                    adapter_sha256=adapter_pins["run.py"], adapter_sources=adapter_pins,
                    model_forward_source="native_model_not_archived_predictions"))
            before = 0
            try:
                if model is None and load_error is None:
                    from models import Model
                    try:
                        model = Model(args.method, config, args.device)
                    except MissingAsset as error:
                        load_error, load_status = str(error), "missing_asset"
                    except Exception as error:
                        load_error, load_status = type(error).__name__+": "+str(error), "error"
                if load_error:
                    result.update(status=load_status, reason=load_error)
                else:
                    before = model.calls
                    result["protocol_id"] = model.protocol(request["task"])
                    result["metadata"].update(model.metadata)
                    value, proof = model.predict(request)
                    if not math.isfinite(value): raise RuntimeError("The native method returned a non-finite score.")
                    noop = all(row["wt"] == row["mutant"] for row in request["mutations"])
                    if noop and value != 0.: raise RuntimeError("A WT identity variant did not return exact zero.")
                    result.update(score=float(value), status="noop" if noop else "scored", raw_score=proof)
                    result["metadata"].update(native_forward_calls_in_session=model.calls,
                        request_forward_calls=model.calls-before, frozen_table_reused=model.calls == before)
            except Unsupported as error:
                result.update(status="unsupported", reason=str(error))
            except MissingAsset as error:
                result.update(status="missing_asset", reason=str(error))
            except Exception as error:
                traceback.print_exc()
                result.update(status="error", reason=type(error).__name__+": "+str(error))
            if model is not None:
                result["model_forward"] = model.calls > before
            output.write(json.dumps(result, allow_nan=False)+"\n")
            output.flush()
            counts[result["status"]] = counts.get(result["status"], 0)+1
        os.fsync(output.fileno())
    os.replace(temp, args.output)
    receipt = dict(method=args.method, request_count=len(seen), counts=counts, input_sha256=sha(args.input),
        config_sha256=sha(args.config), output_sha256=sha(args.output), process=process,
        model_forward_source="native_model_forward_and_exact_native_tables", archived_predictions_read=False,
        full_benchmark_rerun_claimed=False)
    args.output.with_name(args.output.name+".receipt.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
