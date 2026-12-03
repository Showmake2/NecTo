# Original SHA256: 627d34120a62d5c8844ccb0ca4200e380658bd76f071fc9e195a7b32681d6abc
"""Reconstruct article panels a/b/c from contact and control rows and audit two frozen baselines."""
import argparse
import ast
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
NEW=OUT.parent
OLD=NEW.parent/"2026-11-27_Figure3_supplementary"
CATS=["sc_sc_hbond","salt_bridge","sc_bb_hbond","nonpolar","t_pi_pi","cation_pi"]
METRICS=[("a",None,"delta_score","delta_score"),("b",2,"matched_gain_2A","matched_delta"),
         ("c",2,"local_magnitude_win_2A","win_pct"),("b",1,"matched_gain_1A","strict_background_gain"),
         ("c",1,"local_magnitude_win_1A","strict_local_magnitude_win")]

def parsed(path):
    return json.loads(path.read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def open_text(path, mode):
    handler=gzip.open if path.suffix==".gz" else open
    return handler(path, mode, newline="",encoding="utf-8-sig" if "r" in mode else "utf-8")

def rows(path):
    with open_text(path,"rt") as f:yield from csv.DictReader(f)

def csvout(path, members):
    temp=path.with_name(".tmp_"+path.name)
    with open_text(temp,"wt") as stream:
        w=csv.DictWriter(stream,fieldnames=members[0]);w.writeheader();w.writerows(members)
    if path.exists():
        with open_text(temp,"rt") as a,open_text(path,"rt") as b:
            identical=a.read()==b.read()
        if identical:
            temp.unlink()
            return
    temp.replace(path)

def number(value):
    if value is None or value in ("","nan","None","NA"):return None
    x=float(value)
    assert math.isfinite(x)
    return x

def get(row,*fields):
    for key in fields:
        if key in row:return row[key]
    raise ValueError(("Missing column",fields,list(row)))

def compare(a,b,tolerance=2e-12):
    if a is None or b is None:
        assert a is None and b is None,(a,b)
        return 0.
    error=abs(a-b)
    assert error<=tolerance,(a,b,error)
    return error

def mean(values):
    return fmean(values) if values else None

def win(a,b):
    return float(abs(a)>abs(b))+.5*float(abs(a)==abs(b))

def make_rows(pos,ctrl_by_id,grouping,species):
    used=set(); measure=[]
    for r in pos:
        cid=r["contact_id"]; cat=r["class_id"];pdb=get(r,"structure_id","pdb")
        assert cid not in used and cid.startswith(pdb+":") and cat in CATS
        used.add(cid)
        d=number(get(r,"delta_score","contact_delta"))
        data=dict(contact_id=cid,class_id=cat,structure_id=pdb,cluster_id=grouping[pdb],species=species.get(pdb,"original"),delta_score=d)
        controls=ctrl_by_id.get(cid,[])
        for limit in (2,1):
            valid=[x for x in controls if x[1]<=limit and x[2] is not None]
            local=[x[2] for x in valid if x[0]=="same_target"]
            bg=[x[2] for x in valid if x[0]=="other_target_same_structure"]
            avg=mean(bg)
            data.update({f"mean_background_{limit}A":avg,f"matched_gain_{limit}A":None if d is None or avg is None else d-avg,
                         f"local_magnitude_win_{limit}A":mean([win(d,x) for x in local]) if d is not None else None,
                         f"n_local_{limit}A":len(local),f"n_background_{limit}A":len(bg)})
        for source,column in [("local_magnitude_win","local_magnitude_win_2A"),("strict_local_magnitude_win","local_magnitude_win_1A"),
                              ("background_control_delta_score","mean_background_2A"),("strict_background_control_delta_score","mean_background_1A")]:
            if source in r:compare(number(r[source]),data[column])
        measure.append(data)
    assert set(ctrl_by_id)<=used
    assert {r["class_id"] for r in measure}==set(CATS)
    return measure

def old_rows(grouping):
    controls=defaultdict(list)
    for r in rows(OLD/"combined/matched_controls.csv"):
        controls[r["contact_id"]].append((r["kind"],abs(float(r["diff_distance_A"])),number(r["delta_score"])))
    return make_rows(rows(OLD/"combined/contact_plot.csv"),controls,grouping,{})

def new_rows(grouping,pos_file,local_file,bg_file):
    selected={x["pdb"]:x["species"] for x in parsed(NEW/"selection/deposits.json")}
    controls=defaultdict(list); individual={}; lengths=defaultdict(int); newkeys=set()
    for kind,source in [("same_target",local_file),("other_target_same_structure",bg_file)]:
        for r in rows(source):
            cid=r["contact_id"]
            diff=abs(float(get(r,"distance_difference_A","diff_distance_A")))
            assert diff<=2,(kind,cid,diff)
            d=number(get(r,"control_delta","delta_score","control_delta_score"))
            index=int(get(r,"control_index","index"))
            key=(cid,kind,index)
            assert key not in newkeys,key
            newkeys.add(key); lengths[kind]+=1
            controls[cid].append((kind,diff,d))
            if kind=="same_target":individual[cid,index]=(d,diff)
    result=make_rows(rows(pos_file),controls,grouping,selected)
    measured={x["contact_id"]:x for x in result}
    assert {r["structure_id"] for r in result}==set(selected)
    geometry={r["class_id"]:r for r in rows(NEW/"geometry/coverage_new_clusters_only.csv")}
    background={r["class_id"]:r for r in rows(NEW/"background/coverage_new_clusters_only.csv")}
    for cat in CATS:
        subset=[r for r in result if r["class_id"]==cat]
        assert len(subset)==int(geometry[cat]["registered"])==int(background[cat]["registered_contacts"])
        for kind,record in [("same_target",geometry[cat]),("other_target_same_structure",background[cat])]:
            for window in (2,1):
                size=sum(any(k==kind and d<=window for k,d,score in controls.get(r["contact_id"],[])) for r in subset)
                expected=record[f"within_{window}A"] if kind=="same_target" else record[f"with_match_{window}A_contacts"]
                assert size==int(expected),(kind,cat,window,size,expected)
    checks=0
    for r in rows(NEW/"model_check/new_four_class_control_rows.csv"):
        key=(r["contact_id"],int(r["control_index"]))
        d,dist=individual[key]
        compare(d,number(r["control_delta"]))
        compare(dist,float(r["distance_difference_A"]))
        compare(measured[r["contact_id"]]["delta_score"],number(r["contact_delta"]))
        checks+=1
    assert checks==sum(measured[cid]["class_id"] in ("sc_sc_hbond","salt_bridge","t_pi_pi","cation_pi") for cid,index in individual)
    return result,dict(raw_control_counts=dict(lengths),matched_four_class_raw_controls=checks)

def archived_functions():
    path=OLD/"contact/NecTo_plot_contacts.py"
    mod=ast.parse(path.read_text(encoding="utf-8-sig"))
    funcs=[n for n in mod.body if isinstance(n,ast.FunctionDef) and n.name in ("structure_means","estimate")]
    assert len(funcs)==2
    ns={"np":np,"pd":pd}
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(path),"exec"),ns)
    return ns["structure_means"],ns["estimate"]

def summ(members,label,functions):
    structure_means,estimate=functions
    df=pd.DataFrame(members);out=[]
    for cat in CATS:
        part=df.loc[df.class_id==cat]
        for panel,window,field,ref in METRICS:
            vals=structure_means(part,field)
            seed=int.from_bytes(hashlib.sha256((cat+ref).encode()).digest()[:4],"big") if window!=1 else 21688
            m,lo,hi=estimate(vals,np.random.default_rng(seed))
            as_num=lambda x:None if np.isnan(x) else float(x)
            used=part.loc[part[field].notna()]
            out.append(dict(cohort=label,panel=panel,max_distance_diff_A=window,class_id=cat,metric=field,
                         unit="proportion" if panel=="c" else "model_score",registered=len(part),n_contacts=len(used),
                         n_structures=used.structure_id.nunique(),n_clusters=len(vals),estimate=as_num(m),ci_low=as_num(lo),
                         ci_high=as_num(hi),bootstrap_seed=seed))
    return out

def verify_old(old_stats):
    archived={ (r["class_id"],r["metric"]):r for r in rows(OLD/"combined/contact_figure_statistics.csv") }
    strict={ (r["class_id"],r["metric"]):r for r in rows(OLD/"combined/coverage_and_sensitivity.csv") if r["cohort"]=="combined" }
    errors=[]
    for r in old_stats:
        cat,metric,window=r["class_id"],r["metric"],r["max_distance_diff_A"]
        ref=next(z[3] for z in METRICS if z[2]==metric)
        if window!=1:
            orig=archived[cat,ref]
            assert r["n_contacts"]==int(orig["rows"]) and r["n_clusters"]==int(orig["clusters"]) and r["n_structures"]==int(orig["structures"])
            factor=100 if ref=="win_pct" else 1
            fields=["mean","ci_low","ci_high"]
        else:
            orig=strict[cat,ref];factor=1
            assert r["n_contacts"]==int(orig["scored"]) and r["n_clusters"]==int(orig["clusters"]) and r["n_structures"]==int(orig["structures"])
            fields=["estimate","ci95_low","ci95_high"]
        for key,orig_key in zip(["estimate","ci_low","ci_high"],fields):
            val=number(orig[orig_key]);errors.append(compare(r[key],None if val is None else val/factor))
    return max(errors)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--old-only",action="store_true")
    ap.add_argument("--positive",type=Path,default=NEW/"full_scores/contact_plot.csv")
    ap.add_argument("--local",type=Path,default=NEW/"full_scores/local_controls.csv.gz")
    ap.add_argument("--background",type=Path,default=NEW/"full_background/controls.csv.gz")
    args=ap.parse_args()
    cluster_file=NEW/"geometry/actual_sequence_clusters.csv"
    groups={r["pdb"]:r["sequence_cluster"] for r in rows(cluster_file)}
    assert len(groups)==198 and len(set(groups.values()))==196
    functions=archived_functions()
    orig=old_rows(groups)
    os=summ(orig,"old66",functions)
    err=verify_old(os)
    print("old frozen audit",len(os),err,flush=True)
    if args.old_only:return
    fresh,check=new_rows(groups,args.positive,args.local,args.background)
    ns=summ(fresh,"new132",functions);allres=summ(orig+fresh,"pooled198",functions)
    assert not {x["contact_id"] for x in orig}&{x["contact_id"] for x in fresh}
    fast={(x["class_id"],int(x["max_distance_diff_A"])):x for x in rows(NEW/"model_check/new_four_class_summary.csv")}
    differences=[]
    for r in ns:
        k=(r["class_id"],r["max_distance_diff_A"])
        if r["panel"]!="c" or k not in fast:continue
        sub=fast[k]
        for key in ("n_contacts","n_structures","n_clusters"):assert r[key]==int(sub[key]),(k,key)
        for a,b in [("estimate","proportion"),("ci_low","ci_low"),("ci_high","ci_high")]:
            differences.append(compare(r[a],number(sub[b])))
    assert len(differences)==24
    gain_check=NEW/"full_background/paired_gain_check.csv"
    gain_ref={(r["class_id"],int(r["max_distance_diff_A"])):r for r in rows(gain_check)}
    gain_errors=[]
    for r in ns:
        if r["panel"]!="b":continue
        ref=gain_ref[r["class_id"],r["max_distance_diff_A"]]
        for key in ("n_contacts","n_structures","n_clusters"):assert r[key]==int(ref[key])
        gain_errors.append(compare(r["estimate"],number(ref["mean_contact_minus_background"])))
    assert len(gain_errors)==12
    for filename,data in [("new_contact_measures.csv.gz",fresh),("new_six_class_results.csv",ns),
                          ("pooled_six_class_results.csv",allres),("old_six_class_results.csv",os)]:
        csvout(OUT/filename,data)
    files=[args.positive,args.local,args.background,cluster_file,gain_check,OLD/"contact/NecTo_plot_contacts.py",OLD/"combined/contact_plot.csv",
           OLD/"combined/matched_controls.csv",NEW/"model_check/new_four_class_summary.csv",Path(__file__)]
    receipt=dict(**check,old_recomputed=len(os),old_reference_max_abs_error=err,quickcheck_recomputed=8,
                 quickcheck_max_abs_error=max(differences),independent_new_background_checks=12,independent_background_max_abs_error=max(gain_errors),
                 old_contacts=len(orig),new_contacts=len(fresh),
                 pooled_contacts=len(fresh)+len(orig),input_sha256={str(x):sha(x) for x in files})
    (OUT/"verification.json").write_text(json.dumps(receipt,indent=2,ensure_ascii=False),encoding="utf-8")
    print("verified all",len(fresh),len(ns),len(allres),flush=True)

if __name__=="__main__":
    main()
