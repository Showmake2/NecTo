"""Recover D0 population records outside the frozen replay export index.

Original pool/index/packs are read-only. Missing original serialized blobs are
hash-checked, normalized only for validation, and copied byte-for-byte into a
separate pack. The frozen replay index and draw schedule are never changed.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys

from build_data_packages import atomic,digest,stream_part

AA="ACDEFGHIKLMNPQRSTVWY"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inventory",type=Path,default=Path(__file__).with_name("training_assets.json"))
    p.add_argument("--portable-replay-index",type=Path,required=True)
    p.add_argument("--legacy",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args();inv=json.loads(args.inventory.read_text());paths={r["role"]:Path(r["path"]) for r in inv["assets"]}
    expected_metadata={"D0_manifest":"b135e355fe85280c24d02c62eb435a63ab3612857728a51a1f88328674d1c2d0",
        "pool":"9ddfdc195858a3a3c52fe3a1ac1644437dcdf644edcace79f9887eae6ef50871",
        "draw_index":"92cfadb25f9d714fe63ee6f8e4ff5b8a424f18c0db888550402742943d08a7ef"}
    for role,expected in expected_metadata.items():
        if digest(paths[role])!=expected:raise ValueError("Frozen metadata differs: "+role)
    if digest(args.legacy)!="cb0cc1676db2e5369aab016cf760ba53dac98642e65ba14c0330f7217cb32b34":raise ValueError("Original normalizer differs")
    import torch
    torch.set_num_threads(2)
    spec=importlib.util.spec_from_file_location("NecToComplementLegacy",args.legacy);legacy=importlib.util.module_from_spec(spec);sys.modules[spec.name]=legacy;spec.loader.exec_module(legacy)
    db=sqlite3.connect(":memory:",uri=True);db.row_factory=sqlite3.Row;db.execute("pragma temp_store=memory")
    for name,role in (("d0","D0_manifest"),("pool","pool"),("idx","draw_index")):
        db.execute("attach database ? as "+name,(paths[role].as_uri()+"?mode=ro&immutable=1",))
    rows=list(db.execute("select p.* from d0.samples d join pool.samples p using(id) left join idx.samples i using(id) where d.split='train' and i.id is null order by p.path,p.offset,p.id"))
    if len(rows)!=29300:raise ValueError("Population complement count differs from audited 29300")
    selected=hashlib.sha256()
    for row in rows:selected.update((json.dumps(dict(row),sort_keys=True,separators=(",",":"))+"\n").encode())
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/".writer.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=dict(schema="NecTo_training_population_complement_v1",source_inventory_sha256=digest(args.inventory),
        replay_index_sha256=digest(paths["draw_index"]),portable_replay_index_sha256=digest(args.portable_replay_index),
        selected_ordered_rows_sha256=selected.hexdigest(),frozen_metadata_sha256=expected_metadata,
        records=len(rows),selected_bytes=sum(r["nbytes"] for r in rows),source_normalizer_sha256=digest(args.legacy),
        replay_index_modified=False,draws_modified=False)
    if (out/"plan.json").exists():
        if not args.resume or json.loads((out/"plan.json").read_text())!=plan:raise ValueError("Existing complement plan differs or --resume missing")
    else:atomic(out/"plan.json",plan)
    if (out/"manifest.json").exists():
        result=json.loads((out/"manifest.json").read_text())
        if result.get("state")!="complete":raise ValueError("Existing complement manifest is incomplete")
        for archive in result["archives"]:
            path=out/archive["path"]
            if not path.is_file() or path.stat().st_size!=archive["bytes"] or digest(path)!=archive["sha256"]:
                raise ValueError("Completed complement archive absent or corrupted")
        print(json.dumps(dict(state="already_complete",manifest=str(out/"manifest.json"))),flush=True)
        return
    files=out/"files";files.mkdir(exist_ok=True);pack=files/"inputs.pack";index=files/"index.sqlite";state_path=out/"progress.json"
    export=sqlite3.connect(index)
    schema=db.execute("select sql from idx.sqlite_master where type='table' and name='samples'").fetchone()[0]
    if not export.execute("select count(*) from sqlite_master where type='table' and name='samples'").fetchone()[0]:export.execute(schema)
    columns=[r[1] for r in export.execute("pragma table_info(samples)")]
    state=json.loads(state_path.read_text()) if state_path.exists() else dict(records=0,pack_bytes=0,phase="copying")
    if state.get("phase")!="complete":
        handle=pack.open("r+b" if pack.exists() else "w+b");handle.truncate(state["pack_bytes"]);handle.seek(state["pack_bytes"])
        export.execute("delete from samples where offset>=?",(state["pack_bytes"],));export.commit()
        if export.execute("select count(*) from samples").fetchone()[0]!=state["records"]:raise ValueError("Committed complement prefix differs")
        try:
            for number,row in enumerate(rows[state["records"]:],state["records"]+1):
                source=Path(row["path"]);before=source.stat()
                if row["offset"]<0 or not 0<row["nbytes"]<=128*1024**2 or row["offset"]+row["nbytes"]>before.st_size:raise ValueError("Source locator outside file")
                with source.open("rb") as src:src.seek(row["offset"]);raw=src.read(row["nbytes"])
                after=source.stat()
                if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):raise ValueError("Source changed during record read")
                if hashlib.sha256(raw).hexdigest()!=row["blob_sha"]:raise ValueError("Original blob hash differs")
                payload=legacy.normalize(torch.load(io.BytesIO(raw),map_location="cpu",weights_only=False))
                if legacy.content_hash(payload)!=row["content_sha"] or len(payload["seq"])!=row["length"] or int(payload["mask"][:,:4].all(-1).sum())!=row["valid_residues"]:
                    raise ValueError("Normalized content/length/backbone count differs")
                start=handle.tell();handle.write(raw)
                value=dict(row);value.update(original_path=row["path"],original_offset=row["offset"],offset=start,pack_path="population-complement/inputs.pack")
                export.execute("insert into samples ("+",".join(columns)+") values ("+",".join("?" for _ in columns)+")",[value[k] for k in columns])
                if number%500==0 or number==len(rows):
                    handle.flush();os.fsync(handle.fileno());export.commit()
                    atomic(state_path,dict(phase="copying",records=number,total_records=len(rows),pack_bytes=handle.tell()))
                    print(json.dumps(dict(records=number,total=len(rows),pack_bytes=handle.tell())),flush=True)
                del raw,payload
        finally:handle.close()
        export.commit()
    if export.execute("select count(*) from samples").fetchone()[0]!=29300:raise ValueError("Complement incomplete")
    population=files/"population_index.sqlite";shutil.copyfile(args.portable_replay_index,population)
    if digest(population)!=plan["portable_replay_index_sha256"]:raise ValueError("Portable replay index copy differs")
    merged=sqlite3.connect(population);merged.execute("attach database ? as complement",(index.as_uri()+"?mode=ro&immutable=1",))
    merged.execute("insert into samples select * from complement.samples");merged.commit()
    counts=dict(merged.execute("select split,count(*) from samples group by split"))
    if counts!={"train":1281209,"monitor":1280}:raise ValueError("Full population/monitor union count differs")
    merged.close();export.close();db.close()
    provenance=dict(**plan,full_population_counts=counts,normalized_content_checks=29300,blob_SHA256_checks=29300,
        path_resolution="All pack_path values are relative to NecTo-main/data/training",population_index_is_additional=True,
        original_replay_index_unchanged=True)
    atomic(files/"provenance.json",provenance)
    name="NecTo-training-population-complement.tar";archive=out/name
    result=stream_part(archive,[(files/n,"NecTo-main/data/training/population-complement/"+n) for n in
        ("inputs.pack","index.sqlite","population_index.sqlite","provenance.json")],journal=out/"archive.prepared.json")
    atomic(out/"manifest.json",dict(state="complete",archives=[result],**provenance))
    atomic(state_path,dict(phase="complete",records=29300,pack_bytes=pack.stat().st_size,archive_bytes=result["bytes"]))
    print(json.dumps(dict(state="complete",archive=str(archive),bytes=result["bytes"],sha256=result["sha256"])),flush=True)

if __name__=="__main__":main()
