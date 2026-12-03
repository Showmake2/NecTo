"""Fresh BB150k inference for current Figure 5 a/b/c and atom rankings.

Panel a uses the isolated 7KQ1 A/B context. Panel b uses CI2 D55G with the
interaction-only stability protocol. Panel c scores the joint T145R/S146R
variant in separate ACE/B and ACE/D full-trimer contexts and averages the two
copies. Scores and every returned WT/mutant atom channel are compared with the
frozen source tables; experimental measurements are not repeated.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/paper/result_05"
THREE=dict(zip("ACDEFGHIKLMNPQRSTVWY","Ala Cys Asp Glu Phe Gly His Ile Lys Leu Met Asn Pro Gln Arg Ser Thr Val Trp Tyr".split()))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def csv_out(path,rows):
    with Path(path).open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def identity():
    result=dict(host=socket.gethostname(),pid=os.getpid(),argv=sys.argv)
    if sys.platform.startswith("linux"):
        ctypes.CDLL(None).prctl(15,b"NecTo-R5",0,0,0)
        p=Path("/proc/self")
        result.update(comm=(p/"comm").read_text().strip(),argv=(p/"cmdline").read_bytes().decode().rstrip("\0").split("\0"),start_ticks=int((p/"stat").read_text().rsplit(")",1)[1].split()[19]))
    return result


def compare_atoms(actual,expected,key,tolerance):
    new={key(row):row for row in actual};old={key(row):row for row in expected}
    if len(new)!=len(actual) or len(old)!=len(expected) or new.keys()!=old.keys():
        raise ValueError(f"Atom identity coverage differs: new {len(new)}, expected {len(old)}; missing {list(old.keys()-new.keys())[:3]}, extra {list(new.keys()-old.keys())[:3]}")
    error=max((abs(float(new[k][field])-float(old[k][field])) for k in new for field in ("wt","mutant","contribution")),default=0.)
    return dict(atoms=len(new),max_abs_error=error,atol=tolerance,passed=error<=tolerance)


def prepared_score(engine,path,left,right,mutations):
    from reproduction.infer_result03 import load_deposited
    from necto.api import AA
    item,metadata=load_deposited(path,[left,right])
    indices={tuple(key):i for i,key in enumerate(metadata.residue_ids)}
    changes={indices[(row["chain"],row["number"],"")]:AA.index(row["mutant"]) for row in mutations}
    for row in mutations:
        if metadata.sequence[indices[(row["chain"],row["number"],"")]]!=row["wt"]:
            raise ValueError("Figure 5 WT mutation identity differs.")
    result=engine.score_prepared(item,changes,metadata=metadata,task="binding",protocol="I")
    target_map={indices[(row["chain"],row["number"],"")]:f"{row['wt']}{row['number']}{row['mutant']}" for row in mutations}
    return result,target_map


def run(engine,output,tolerance):
    checks={};reference=json.loads((DATA/"web/native_result.json").read_text(encoding="utf-8-sig"))["report"]
    # The webpage example was scored with A/B only, independently of panel c.
    web,_=prepared_score(engine,DATA/"pcna/7KQ1.pdb","A","B",[dict(chain="B",number=146,wt="S",mutant="R")])
    web_expected=[dict(row,contribution=row["delta"]) for row in reference["rows"]]
    key=lambda row:(row["chain"],int(row["number"]),row.get("insertion",""),row["atom_name"])
    checks["website_AB_atoms"]=compare_atoms(web["atoms"],web_expected,key,tolerance)
    checks["website_AB_score"]=dict(expected=reference["score"],observed=web["score"],passed=abs(web["score"]-reference["score"])<=tolerance)
    h44=next(row for row in web["atoms"] if row["chain"]=="A" and row["number"]==44 and row["atom_name"]=="O")
    dump(output/"website_AB_S146R.json",web)
    checks["website_His44_O"]=dict(wt=h44["wt"],mutant=h44["mutant"],contribution=h44["contribution"],expected_delta=next(row["delta"] for row in reference["rows"] if row["chain"]=="A" and row["number"]==44 and row["atom_name"]=="O"))
    checks["website_His44_O"]["passed"]=abs(checks["website_His44_O"]["contribution"]-checks["website_His44_O"]["expected_delta"])<=tolerance
    ci2=engine.score(DATA/"ci2/7A1H.pdb",[dict(chain="A",number=55,insertion="",wt="D",mutant="G")],task="stability",left=["A"],right=[],protocol="interaction_only")
    expected=[row for row in read_csv(DATA/"ci2/folding_atoms.csv") if row["variant"]=="D55G"]
    checks["ci2_D55G_atoms"]=compare_atoms(ci2["atoms"],expected,key,tolerance)
    ci2_expected=next(float(row["score"]) for row in read_csv(DATA/"ci2/folding_scores.csv") if row["variant"]=="D55G")
    checks["ci2_D55G_score"]=dict(expected=ci2_expected,observed=ci2["score"],passed=abs(ci2["score"]-ci2_expected)<=tolerance)
    dump(output/"ci2_D55G.json",ci2)
    csv_out(output/"ci2_D55G_atoms.csv",ci2["atoms"])
    pcna_rows=[];pcna_scores={}
    expected_all=read_csv(DATA/"pcna/partner_atoms.csv")
    expected_score=next(row for row in read_csv(DATA/"pcna/score_by_variant.csv") if row["name"]=="TS145/146RR")
    for copy,partner_chain in (("B","A"),("D","C")):
        mutations=[dict(chain=copy,number=145,wt="T",mutant="R"),dict(chain=copy,number=146,wt="S",mutant="R")]
        result,target_map=prepared_score(engine,DATA/"pcna/7KQ1.pdb","ACE",copy,mutations)
        # The manuscript panel displays the contacting PCNA copy, while the
        # model input and 48-neighbor graph retain the complete ACE trimer.
        rows=[dict(name="TS145/146RR",copy=copy,target_substitution=target_map[row["target_position"]],
            partner_chain=row["chain"],partner_number=row["number"],partner_insertion=row["insertion"],
            partner_res=row["residue"],atom_name=row["atom_name"],wt=row["wt"],mutant=row["mutant"],contribution=row["contribution"])
            for row in result["atoms"] if row["chain"]==partner_chain]
        expected=[row for row in expected_all if row["name"]=="TS145/146RR" and row["copy"]==copy]
        atom_key=lambda row:(row["copy"],row["target_substitution"],row["partner_chain"],int(row["partner_number"]),row["partner_insertion"],row["atom_name"])
        checks[f"pcna_copy_{copy}_atoms"]=compare_atoms(rows,expected,atom_key,tolerance)
        score=math.fsum(row["contribution"] for row in rows)
        pcna_scores[copy]=score
        expected_value=float(expected_score["score_"+copy])
        checks[f"pcna_copy_{copy}_score"]=dict(expected=expected_value,observed=score,passed=abs(score-expected_value)<=tolerance)
        if abs(score-result["score"])>tolerance:
            raise ValueError("Panel c unexpectedly omits a non-contacting PCNA atom contribution.")
        dump(output/f"pcna_{copy}_joint_RR.json",result)
        pcna_rows.extend(rows)
    csv_out(output/"pcna_joint_RR_atoms.csv",pcna_rows)
    checks["pcna_copy_mean"]=dict(observed=math.fsum(pcna_scores.values())/2,expected=float(expected_score["score_mean"]))
    checks["pcna_copy_mean"]["passed"]=abs(checks["pcna_copy_mean"]["observed"]-checks["pcna_copy_mean"]["expected"])<=tolerance
    groups=defaultdict(lambda:dict(wt=[],mutant=[],contribution=[]))
    for row in ci2["atoms"]:
        group=groups[("b",THREE[row["residue"]]+str(row["number"]),row["atom_name"])]
        for field in group:group[field].append(row[field])
    for row in pcna_rows:
        group=groups[("c",THREE[row["partner_res"]]+str(row["partner_number"]),row["atom_name"])]
        for field in group:group[field].append(row[field]/2)
    ranking=[dict(case=key[0],residue=key[1],atom=key[2],wt=math.fsum(value["wt"]),mutant=math.fsum(value["mutant"]),wt_minus_mutant=math.fsum(value["contribution"])) for key,value in groups.items()]
    expected_ranking=read_csv(DATA/"expected_atom_ranking.csv")
    old={(r["case"],r["residue"],r["atom"]):r for r in expected_ranking}
    new={(r["case"],r["residue"],r["atom"]):r for r in ranking}
    if new.keys()!=old.keys():raise ValueError("Panel b/c atom ranking identities differ.")
    error=max(abs(float(new[k][f])-float(old[k][f])) for k in new for f in ("wt","mutant","wt_minus_mutant"))
    checks["current_atom_ranking"]=dict(rows=len(ranking),max_abs_error=error,atol=tolerance,passed=error<=tolerance)
    ranking.sort(key=lambda row:(row["case"],-row["wt_minus_mutant"]))
    csv_out(output/"atom_ranking.csv",ranking)
    return dict(checks=checks,all_passed=all(check["passed"] for check in checks.values()))


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--device",default="cpu");parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--output",type=Path,required=True);parser.add_argument("--atol",type=float,default=3e-5)
    args=parser.parse_args();args.output=args.output.resolve()
    if args.output.is_relative_to(ROOT/"data"):raise ValueError("Outputs must remain separate from frozen data")
    args.output.mkdir(parents=True,exist_ok=False)
    process=identity();dump(args.output/"startup.json",process)
    sys.path.insert(0,str(ROOT/"code/src"));sys.path.insert(0,str(ROOT))
    import torch
    from necto.api import Engine
    torch.use_deterministic_algorithms(True)
    started=time.monotonic();engine=Engine(args.checkpoint,args.device)
    if str(args.device).startswith("cuda") and sys.platform.startswith("linux"):
        import subprocess
        observed=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,process_name","--format=csv,noheader,nounits"],text=True)
        rows=[line for line in observed.splitlines() if line.split(",",1)[0].strip()==str(os.getpid())]
        if not rows or not all(Path(line.split(",",1)[1].strip()).name.startswith("NecTo") for line in rows):
            raise RuntimeError("Actual GPU process lacks the required NecTo identity")
        process["gpu_process_rows"]=rows;dump(args.output/"startup.json",process)
    with torch.inference_mode():result=run(engine,args.output,args.atol)
    receipt=dict(schema="NecTo-Result5-forward-v1",new_model_forwards=True,model=engine.identity,process=process,
        source_inputs={name:sha(DATA/name) for name in ["ci2/7A1H.pdb","pcna/7KQ1.pdb","web/native_result.json"]},
        contexts=dict(a="A/B only",b="7A1H A, D55G interaction-only",c="ACE/B and ACE/D, joint RR raw I, equal-copy mean"),
        experimental_assays_repeated=False,elapsed_seconds=time.monotonic()-started,**result)
    dump(args.output/"receipt.json",receipt);print(json.dumps(receipt),flush=True)
    return 0 if result["all_passed"] else 1


if __name__=="__main__":
    if sys.platform.startswith("linux") and not os.environ.get("NECTO_R5_PROCESS_NAMED"):
        environment=dict(os.environ,NECTO_R5_PROCESS_NAMED="1",NECTO_R5_PYTHON=sys.executable)
        search=[str(ROOT),str(ROOT/"code/src")]+[str(Path(p).resolve()) for p in sys.path if p]
        environment["PYTHONPATH"]=os.pathsep.join(dict.fromkeys(search))
        os.execve(sys.executable,["NecTo-R5","-m","reproduction.infer_result05",*sys.argv[1:]],environment)
    if os.environ.get("NECTO_R5_PYTHON"):sys.executable=os.environ["NECTO_R5_PYTHON"]
    raise SystemExit(main())
