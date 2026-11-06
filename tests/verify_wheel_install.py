"""Validate a wheel installed with pip --target, outside the source checkout.

python tests/verify_wheel_install.py --target /tmp/necto-target --checkpoint weights/necto.pt
Uses the current interpreter's installed torch/numpy, and imports NecTo solely
from the supplied target. Produces JSON evidence and exits nonzero on failure.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

CHECK = r'''
import csv,json,pathlib,sys
import necto,necto_web,proteinpotts,pottsenergy
from necto.identity import VENDORED_MPNN
from pottsenergy.core import official_proteinmpnn_module
target=pathlib.Path(sys.argv[1]).resolve()
modules={m.__name__:str(pathlib.Path(m.__file__).resolve()) for m in (necto,necto_web,proteinpotts,pottsenergy)}
assert all(pathlib.Path(p).is_relative_to(target) for p in modules.values()),modules
assert pathlib.Path(official_proteinmpnn_module().__file__).is_relative_to(target)
web=pathlib.Path(necto_web.__file__).parent
for relative in ('static/index.html','static/app.js','static/vendor/3Dmol-min.js','examples/1UBQ.pdb','examples/2PTC.pdb'):
    assert (web/relative).is_file(),relative
print(json.dumps(dict(modules=modules,pdb=str(web/'examples/1UBQ.pdb'),vendored_mpnn=str(VENDORED_MPNN))))
'''

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    target, checkpoint = args.target.resolve(), args.checkpoint.resolve()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(target)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("NECTO_CHECKPOINT", None)
    with tempfile.TemporaryDirectory(prefix="necto-wheel-verify-") as directory:
        evidence = json.loads(subprocess.check_output([sys.executable, "-c", CHECK, str(target)], env=env, cwd=directory, text=True))
        work = Path(directory)
        variants = work / "variants.csv"
        variants.write_text("id,mutations\nsingle,A:K27R\nWT,\nnoop,A:K27K\ninvalid,A:A27R\n", encoding="utf-8")
        output = work / "predictions.csv"
        result = subprocess.run([sys.executable, "-m", "necto", "predict", "--pdb", evidence["pdb"],
                                 "--left", "A", "--input", str(variants), "--output", str(output),
                                 "--device", "cpu", "--checkpoint", str(checkpoint)],
                                cwd=directory, env=env, text=True, capture_output=True, timeout=180)
        assert result.returncode == 2, (result.returncode, result.stdout, result.stderr)
        with output.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [row["status"] for row in rows] == ["scored", "noop", "noop", "NA"], rows
        assert rows[1]["score"] == rows[2]["score"] == "0.0", rows
        metadata = json.loads(output.with_suffix(".json").read_text())
        assert metadata["model"]["inference_checkpoint_sha256"] == "459726958d73ef27e472ae8046c1d94c9e03d4095d21376b1eac9d23fb282434"
        assert metadata["counts"] == {"scored": 1, "noop": 2, "NA": 1}
        assert output.with_suffix(".mapping.csv").is_file()
        evidence.update(passed=True, checkpoint=str(checkpoint), cli_exit_code=result.returncode,
                        row_status=[row["status"] for row in rows], counts=metadata["counts"],
                        model=metadata["model"], cwd_outside_checkout=True)
        print(json.dumps(evidence, indent=2))

if __name__ == "__main__":
    main()
