"""NecTo inspect/predict/batch entrypoints; JSON receipts retain failures."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import re
import sys

TOKEN=re.compile(r"^([^:]):([ACDEFGHIKLMNPQRSTVWY])(-?\d+)([A-Za-z]?)([ACDEFGHIKLMNPQRSTVWY])$")

def mutations(text):
    result=[]
    for token in text.split(";"):
        m=TOKEN.fullmatch(token.strip())
        if not m:raise ValueError("Use A:D55G;A:N56A (PDB author numbering).")
        chain,wt,number,insertion,mutant=m.groups()
        result.append(dict(chain=" " if chain=="_" else chain,wt=wt,number=int(number),insertion=insertion,mutant=mutant))
    return result

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def main(argv=None):
    from .process import establish_cli_identity
    establish_cli_identity()
    p=argparse.ArgumentParser(description="NecTo frozen BB150k inference")
    sub=p.add_subparsers(dest="command",required=True)
    inspect=sub.add_parser("inspect",help="Load and verify frozen model identity")
    inspect.add_argument("--checkpoint",type=Path);inspect.add_argument("--device",default="cpu")
    infer=sub.add_parser("predict",help="Score PDB-author mutations from CSV")
    infer.add_argument("--pdb",type=Path,required=True);infer.add_argument("--input",type=Path,required=True)
    infer.add_argument("--output",type=Path,required=True);infer.add_argument("--task",choices=["stability","binding"],default="stability")
    infer.add_argument("--left",default="A");infer.add_argument("--right",default="")
    infer.add_argument("--protocol");infer.add_argument("--checkpoint",type=Path);infer.add_argument("--device",default="cpu")
    batch=sub.add_parser("batch-stability",help="Original frozen source-row manifest to new predictions")
    batch.add_argument("--manifest",type=Path,required=True);batch.add_argument("--output",type=Path,required=True)
    batch.add_argument("--checkpoint",type=Path);batch.add_argument("--device",default="cpu")
    batch.add_argument("--max-jobs",type=int);batch.add_argument("--batch-size",type=int,default=1024)
    binding=sub.add_parser("batch-binding",help="Frozen canonical PPI jobs and fixed graph to current scores")
    binding.add_argument("--manifest",type=Path,required=True);binding.add_argument("--output",type=Path,required=True)
    binding.add_argument("--checkpoint",type=Path);binding.add_argument("--device",default="cpu")
    binding.add_argument("--max-jobs",type=int);binding.add_argument("--export-tables",action="store_true")
    binding.add_argument("--protocol",choices=["I","full","single_I_multi_Full"],default="I")
    binding.add_argument("--graph-view",choices=["frozen","native_pdb","x0","x1"],default="frozen",
                         help="Use the graph source specified in the manuscript task contract.")
    binding.add_argument("--coordinate-view",choices=["native_pdb","x0","x1"],default="x0")
    args=p.parse_args(argv)
    from .api import Engine
    engine=Engine(args.checkpoint,args.device)
    if args.command=="inspect":print(json.dumps(engine.identity));return
    if args.command=="batch-stability":
        from .batch import run_stability
        run_stability(engine,args.manifest,args.output,args.max_jobs,args.batch_size);return
    if args.command=="batch-binding":
        from .batch import run_binding
        run_binding(engine,args.manifest,args.output,args.max_jobs,args.graph_view,args.coordinate_view,args.export_tables,args.protocol);return
    with args.input.open(newline="",encoding="utf-8-sig") as stream:inputs=list(csv.DictReader(stream))
    rows=[];details=[]
    for i,row in enumerate(inputs):
        result=dict(id=row.get("id",str(i+1)),mutations=row.get("mutations",""),score="NA",status="NA",error="")
        try:
            value=engine.score(args.pdb,mutations(row["mutations"]),args.task,
                left=args.left.split(","),right=args.right.split(",") if args.right else [],protocol=args.protocol)
            result.update(score=value["score"],status=value["status"]);details.append(dict(id=result["id"],**value))
        except (ValueError,KeyError,RuntimeError) as exc:result["error"]=f"{type(exc).__name__}: {exc}"
        rows.append(result)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("w",newline="",encoding="utf-8") as stream:
        w=csv.DictWriter(stream,fieldnames=["id","mutations","score","status","error"]);w.writeheader();w.writerows(rows)
    write(args.output.with_suffix(".json"),dict(identity=engine.identity,predictions=details,counts={k:sum(r["status"]==k for r in rows) for k in ("scored","noop","NA")}))
    if any(r["status"]=="NA" for r in rows):raise SystemExit(2)

if __name__=="__main__":main()
