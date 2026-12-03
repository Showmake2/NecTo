"""Portable invocation of the frozen manuscript stability batch scorer."""
import gzip
import json
from pathlib import Path

def run_stability(engine,manifest_path,output,max_jobs=None,batch_size=1024):
    import torch
    from proteinpotts import atoms
    from evaluation import r1_scoring_v2
    from . import stability_reference
    from .bb150k.scoring import scoring
    from .identity import sha256
    source=Path(manifest_path).resolve()
    opener=gzip.open if source.suffix==".gz" else open
    with opener(source,"rt",encoding="utf-8-sig") as stream:manifest=json.load(stream)
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    jobs=manifest["jobs"][:max_jobs] if max_jobs else manifest["jobs"]
    predictions=[];receipts=[]
    for number,job in enumerate(jobs,1):
        item_ref=dict(job["input"])
        path=(source.parent/item_ref["path"]).resolve()
        if not path.is_relative_to(source.parent):raise ValueError("Input escapes the extracted dataset directory")
        item_ref["path"]=str(path)
        item,sequence=stability_reference.load_item(item_ref,atoms,torch)
        rows,receipt=stability_reference.score_job(engine.model,item,sequence,job["rows"],
            r1_scoring_v2,scoring,engine.elements,torch,engine.device,batch_size,1e-8,lambda value:None)
        for row in rows:
            row["score_full"]=row["score"];row["score"]=row["S_atom"]+row["S_HH"]
            row["prediction"]=row["score"];row["scoring_mode"]="interaction_only";row["job_id"]=job["job_id"]
        predictions.extend(rows);receipts.append(dict(job_id=job["job_id"],**receipt))
        print(json.dumps(dict(job=number,total=len(jobs),predictions=len(predictions))),flush=True)
    with gzip.open(output/"source_predictions.jsonl.gz","wt",encoding="utf-8") as stream:
        for row in predictions:stream.write(json.dumps(row,allow_nan=False)+"\n")
    receipt=dict(identity=engine.identity,source_manifest_sha256=sha256(source),jobs_completed=len(jobs),
        jobs_total=len(manifest["jobs"]),full_cohort_complete=len(jobs)==len(manifest["jobs"]),
        inference_forwards=sum(r["forward_calls"] for r in receipts),prediction_count=len(predictions),
        protocol="S_atom + S_HH; declared joint mask including noops; owning WT48 no-refill",jobs=receipts)
    (output/"receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return receipt

def run_binding(engine,manifest_path,output,max_jobs,graph_view="frozen",coordinate_view="x0",export_tables=False,protocol="I"):
    """Use canonical indices from frozen jobs; never remap benchmark mutations."""
    import torch
    from .pdb_reference import load_complex_item
    from .identity import sha256,CHECKPOINT_SHA256
    from .api import AA
    source=Path(manifest_path).resolve()
    opener=gzip.open if source.suffix==".gz" else open
    with opener(source,"rt",encoding="utf-8-sig") as stream:manifest=json.load(stream)
    if manifest["checkpoint_sha256"]!=CHECKPOINT_SHA256:raise ValueError("Binding manifest model differs")
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    jobs=manifest["jobs"][:max_jobs] if max_jobs else manifest["jobs"]
    predictions=[];contexts=[]
    for number,job in enumerate(jobs,1):
        def load(view):
            path=(source.parent/job[view]).resolve()
            if not path.is_relative_to(source.parent) or sha256(path)!=job[view+"_sha256"]:
                raise ValueError("Frozen PPI structural input differs")
            item,metadata=load_complex_item(path,"".join(job["partner_groups"]["left"]),"".join(job["partner_groups"]["right"]))
            if metadata.sequence!=job["sequence"] or [list(v) for v in metadata.residue_ids]!=job["residue_keys"]:
                raise ValueError("Frozen canonical PPI residue mapping differs")
            return item,metadata
        if graph_view=="frozen":
            from types import SimpleNamespace
            path=(source.parent/job["prepared_path"]).resolve()
            if not path.is_relative_to(source.parent) or sha256(path)!=job["prepared_sha256"]:
                raise ValueError("Frozen prepared RF14/common-g1 pack differs")
            payload=torch.load(path,map_location="cpu",weights_only=False)
            if payload["context"]!=job["reference_context_id"] or set(payload["prediction_ids"])!={r["prediction_id"] for r in job["rows"]}:
                raise ValueError("Prepared prediction identity differs")
            if coordinate_view!="x0":raise ValueError("Frozen prepared pack is x0 coordinates; choose graph x1 explicitly for other views")
            item,graph=payload["x0"],payload["common_g1"].to(engine.device)
            metadata=SimpleNamespace(sequence=job["sequence"],residue_ids=tuple(tuple(v) for v in job["residue_keys"]))
            native=[AA[int(v)] if int(v)<20 else "X" for v in item["S"]]
            if "".join(native)!=metadata.sequence:raise ValueError("Prepared sequence differs")
            frozen_changes={pid:{int(p):int(a) for p,a in change.items()} for pid,change in zip(payload["prediction_ids"],payload["changes"])}
            for row in job["rows"]:
                if frozen_changes[row["prediction_id"]]!={int(p):AA.index(a) for p,a in row["changes"]}:
                    raise ValueError("Prepared canonical mutation differs")
        else:
            item,metadata=load(coordinate_view)
            reference,_=load("native_pdb")
            for key in ("S","mask","partner","residue_idx","chain_idx"):
                if not torch.equal(item[key],reference[key]):raise ValueError("Prepared geometry support/topology differs")
            graph_item,_=load(graph_view)
            _,graph=engine.model.base.features._dist(graph_item["X"][None,:,1].to(engine.device),
                                                   graph_item["mask"][None].float().to(engine.device))
        count=0
        for row in sorted(job["rows"],key=lambda r:tuple(sorted(int(p) for p,a in r["changes"]))):
            if row.get("input_issue"):raise ValueError("Frozen row has an unresolved input issue")
            changes={int(p):AA.index(a) for p,a in row["changes"]}
            value=engine.score_prepared(item,changes,metadata=metadata,task="binding",protocol=protocol,graph=graph,
                                       export_tables=export_tables,reuse_tables=True)
            value.update(id=row["prediction_id"],context=job["reference_context_id"],coordinate_view=coordinate_view,graph_view=graph_view)
            if export_tables:
                with gzip.open(output/(row["prediction_id"].replace(":","_")+".json.gz"),"wt",encoding="utf-8") as stream:json.dump(value,stream,allow_nan=False)
            predictions.append({k:v for k,v in value.items() if k not in ("raw_tables","atoms","residues","masked_pairs")});count+=1
        contexts.append(dict(context=job["reference_context_id"],predictions=count,graph_view=graph_view,coordinate_view=coordinate_view))
        print(json.dumps(dict(context=number,total=len(jobs),predictions=len(predictions))),flush=True)
    with gzip.open(output/"source_predictions.jsonl.gz","wt",encoding="utf-8") as stream:
        for row in predictions:stream.write(json.dumps(row,allow_nan=False)+"\n")
    receipt=dict(identity=engine.identity,source_manifest_sha256=sha256(source),jobs_completed=len(jobs),
        jobs_total=len(manifest["jobs"]),full_cohort_complete=len(jobs)==len(manifest["jobs"]),
        prediction_count=len(predictions),coordinate_view=coordinate_view,graph_view=graph_view,
        protocol=protocol+"; effective joint mask; explicit common48 no-refill",contexts=contexts)
    (output/"receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return receipt
