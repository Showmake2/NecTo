"""Explicit own-model auxiliary inference; external comparison models are separate."""
import argparse
import csv
import ctypes
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"code/src"))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=["filtered","node","none"],required=True)
    p.add_argument("--step",type=int,default=150000);p.add_argument("--device",default="cpu")
    p.add_argument("--data-root",type=Path,default=ROOT/"data")
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("inspect")
    predict=sub.add_parser("predict");predict.add_argument("--pdb",type=Path,required=True)
    predict.add_argument("--input",type=Path,required=True);predict.add_argument("--output",type=Path,required=True)
    predict.add_argument("--task",choices=["stability","binding"],default="stability")
    predict.add_argument("--left",default="A");predict.add_argument("--right",default="");predict.add_argument("--protocol")
    for name in ("batch-stability","batch-binding"):
        parser=sub.add_parser(name);parser.add_argument("--manifest",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
        parser.add_argument("--max-jobs",type=int)
    curve=sub.add_parser("curve",help="Infer the published benchmark inputs at selected own-model checkpoints")
    curve.add_argument("--steps",default="all",help="all = 10k,...,150k; or comma-separated steps including 0 if needed")
    curve.add_argument("--task",choices=["stability","binding","both"],default="both")
    curve.add_argument("--max-jobs",type=int);curve.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if hasattr(args,"output"):
        args.output=args.output.resolve()
        if args.output.is_relative_to(ROOT/"code") or args.output.is_relative_to(args.data_root.resolve()):
            raise ValueError("Keep generated outputs separate from code and frozen data")
    from loader import load_engine
    engine=load_engine(args.model,args.step,args.device,args.data_root)
    if args.command=="inspect":print(json.dumps(engine.identity));return
    if args.command=="curve":
        from loader import inventory,sha
        from necto.batch import run_stability,run_binding
        import torch
        table={r["step"]:r for r in inventory()["models"][args.model]["checkpoints"]}
        steps=list(range(10000,150001,10000)) if args.steps=="all" else [int(v) for v in args.steps.split(",")]
        if not steps or len(set(steps))!=len(steps) or any(v not in table for v in steps):raise ValueError("Steps must be distinct registered checkpoints")
        args.output.mkdir(parents=True,exist_ok=False)
        receipt=dict(model=args.model,training_repeated=False,steps=[])
        for step in steps:
            info=table[step];path=args.data_root/info["path"]
            if sha(path)!=info["sha256"]:raise ValueError("Auxiliary trajectory checkpoint differs")
            payload=torch.load(path,map_location="cpu",weights_only=False)
            if (payload["step"],payload["seed"],payload["variant"])!=(step,42,engine.identity["variant"]):raise ValueError("Auxiliary trajectory identity differs")
            engine.model.load_state_dict(payload["model"],strict=True);engine._table_cache=None
            engine.identity.update(model_id=f"NecTo_{args.model}_seed42_step{step:06d}",step=step,
                checkpoint=str(path),checkpoint_sha256=info["sha256"],inference_checkpoint_sha256=info["sha256"])
            row=dict(step=step,checkpoint_sha256=info["sha256"],tasks={})
            for task in (["stability","binding"] if args.task=="both" else [args.task]):
                source=args.data_root/f"paper/result_02/inference/{task}/scoring_manifest.json.gz"
                output=args.output/f"step{step:06d}"/task
                value=run_stability(engine,source,output,args.max_jobs) if task=="stability" else run_binding(engine,source,output,args.max_jobs,"frozen","x0",False,"I")
                row["tasks"][task]=dict(predictions=value["prediction_count"],jobs=value["jobs_completed"],full_cohort=value["full_cohort_complete"])
            receipt["steps"].append(row)
            (args.output/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
        return
    if args.command.startswith("batch-"):
        from necto.batch import run_stability,run_binding
        if args.command=="batch-stability":run_stability(engine,args.manifest,args.output,args.max_jobs)
        else:run_binding(engine,args.manifest,args.output,args.max_jobs,"frozen","x0",False,"I")
        return
    from necto.cli import mutations
    rows=[];details=[]
    with args.input.open(newline="",encoding="utf-8-sig") as stream:inputs=list(csv.DictReader(stream))
    if not inputs:raise ValueError("Input CSV has no variants")
    for number,row in enumerate(inputs,1):
        result=dict(id=row.get("id",str(number)),mutations=row.get("mutations",""),score="NA",status="NA",error="")
        try:
            value=engine.score(args.pdb,mutations(row["mutations"]),task=args.task,
                left=args.left.split(","),right=args.right.split(",") if args.right else [],protocol=args.protocol)
            result.update(score=value["score"],status=value["status"]);details.append(dict(id=result["id"],**value))
        except (ValueError,RuntimeError,KeyError) as exc:result["error"]=f"{type(exc).__name__}: {exc}"
        rows.append(result)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=["id","mutations","score","status","error"]);writer.writeheader();writer.writerows(rows)
    args.output.with_suffix(".json").write_text(json.dumps(dict(identity=engine.identity,predictions=details),indent=2,allow_nan=False)+"\n")
    if any(r["status"]=="NA" for r in rows):raise SystemExit(2)

if __name__=="__main__":
    if sys.platform.startswith("linux"):
        label="NecToAuxInfer"
        actual=Path("/proc/self/cmdline").read_bytes().split(b"\0")[0].decode()
        if not Path(actual).name.startswith("NecTo"):
            from necto.process import establish_cli_identity
            # The generic core helper re-enters necto. Auxiliary dispatch instead
            # keeps this script and the current environment's resolved paths.
            runtime=Path(os.environ.get("NECTO_RUNTIME_DIR",str(ROOT/".NecTo-runtime"))).resolve()
            binary=runtime/"bin"/label;binary.parent.mkdir(parents=True,exist_ok=True)
            import shutil
            from loader import sha
            source=Path(sys.executable).resolve()
            if not binary.exists() or sha(binary)!=sha(source):
                pending=binary.with_name(binary.name+f".{os.getpid()}.pending")
                shutil.copyfile(source,pending);pending.chmod(0o755);os.replace(pending,binary)
            env=dict(os.environ,PYTHONPATH=os.pathsep.join(str(Path(v or os.getcwd()).resolve()) for v in sys.path),PYTHONHOME=sys.base_prefix)
            os.execve(binary,[str(binary),str(Path(__file__).resolve()),*sys.argv[1:]],env)
        from necto.process import establish_cli_identity
        establish_cli_identity(label)
    main()
