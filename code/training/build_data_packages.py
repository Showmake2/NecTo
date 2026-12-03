"""Stream inventoried BB150k training assets into resumable tar parts.

No model is run. Source packs are read once; source and archive SHA256 values
are accumulated during streaming. Every completed part has a durable receipt.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tarfile
import time

ROOT="NecTo-main/data/training"

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def atomic(path,value):
    path=Path(path);pending=path.with_name(path.name+".pending")
    with pending.open("w",encoding="utf-8") as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write("\n");stream.flush();os.fsync(stream.fileno())
    os.replace(pending,path)

def stat(path):
    s=Path(path).stat()
    return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,device=s.st_dev,inode=s.st_ino)

class Reader:
    def __init__(self,stream):self.stream=stream;self.hash=hashlib.sha256();self.bytes=0
    def read(self,n=-1):
        data=self.stream.read(n);self.hash.update(data);self.bytes+=len(data);return data

class Writer:
    def __init__(self,stream):self.stream=stream;self.hash=hashlib.sha256();self.bytes=0
    def write(self,data):
        self.hash.update(data);self.bytes+=len(data);return self.stream.write(data)
    def tell(self):return self.bytes
    def flush(self):return self.stream.flush()

def stream_part(archive,files,*,journal=None,extra=None):
    """Atomically publish one tar, hashing both each source and outgoing tar bytes."""
    archive=Path(archive);pending=archive.with_name(archive.name+".partial");refs=[]
    with pending.open("wb") as raw:
        writer=Writer(raw)
        with tarfile.open(fileobj=writer,mode="w|",dereference=True) as tar:
            for source,name in files:
                source=Path(source);before=stat(source)
                info=tar.gettarinfo(str(source),arcname=name)
                if not info.isfile():raise ValueError("Input is not a regular file: "+str(source))
                with source.open("rb") as handle:
                    reader=Reader(handle);tar.addfile(info,reader)
                after=stat(source)
                if before!=after or reader.bytes!=before["bytes"]:raise RuntimeError("Source changed: "+str(source))
                refs.append(dict(source_path=str(source),path=name,bytes=reader.bytes,
                    sha256=reader.hash.hexdigest(),stat_before=before,stat_after=after))
        raw.flush();os.fsync(raw.fileno())
        result=dict(path=archive.name,bytes=writer.bytes,sha256=writer.hash.hexdigest(),files=refs)
        if extra:result.update(extra)
    if journal is not None:atomic(journal,result)
    os.replace(pending,archive)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inventory",type=Path,default=Path(__file__).with_name("training_assets.json"))
    p.add_argument("--output",type=Path,required=True);p.add_argument("--build",action="store_true")
    p.add_argument("--resume",action="store_true")
    args=p.parse_args();inventory=json.loads(args.inventory.read_text(encoding="utf-8-sig"));inventory_sha=digest(args.inventory)
    inputs=[(Path(a["path"]),a["bytes"]) for a in inventory["assets"]]
    inputs += [(Path(a["pack_path"]),a["bytes"]) for a in inventory["packs"]]
    for f,size in inputs:
        if not f.is_file() or f.stat().st_size!=size:raise ValueError("Inventoried input absent or size differs: "+str(f))
    total=sum(size for _,size in inputs);out=args.output.resolve()
    plan=dict(schema="NecTo_BB150k_training_package_plan_v2",source_inventory_sha256=inventory_sha,
        archive_root=ROOT,input_files=len(inputs),input_bytes=total,pack_count=len(inventory["packs"]),
        output=str(out),source_mutation=False,training_run=False)
    print(json.dumps(dict(**plan,mode="build" if args.build else "plan")),flush=True)
    if not args.build:return
    out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/".writer.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan_path=out/"plan.json"
    if plan_path.exists():
        if not args.resume:raise FileExistsError("Use --resume for this existing package output")
        if json.loads(plan_path.read_text())!=plan:raise ValueError("Existing package plan differs")
    else:atomic(plan_path,plan)
    receipts=out/"receipts";receipts.mkdir(exist_ok=True)
    stage=out/"metadata-stage";stage.mkdir(exist_ok=True)
    archives=[]
    def completed(name):
        path=receipts/(name+".json")
        journal=receipts/(name+".prepared.json")
        if not path.exists() and journal.exists():
            value=json.loads(journal.read_text())
            if value["source_inventory_sha256"]!=inventory_sha:raise ValueError("Interrupted part inventory differs")
            for item in value["files"]:
                if stat(item["source_path"])!=item["stat_after"]:raise ValueError("Interrupted part source changed")
            archive=out/name;pending=archive.with_name(archive.name+".partial")
            if not archive.exists():
                if not pending.exists() or pending.stat().st_size!=value["bytes"]:raise ValueError("Interrupted sealed part absent or size differs")
                os.replace(pending,archive)
            if archive.stat().st_size!=value["bytes"]:raise ValueError("Interrupted sealed archive size differs")
            atomic(path,value)
        if not path.exists():return None
        value=json.loads(path.read_text())
        if value["source_inventory_sha256"]!=inventory_sha:raise ValueError("Receipt inventory differs")
        archive=out/value["path"]
        if not archive.is_file() or archive.stat().st_size!=value["bytes"]:raise ValueError("Completed archive missing or size differs")
        for item in value["files"]:
            if stat(item["source_path"])!=item["stat_after"]:raise ValueError("Completed source changed")
        return value
    for number,a in enumerate(inventory["packs"]):
        name=f"NecTo-training-raw-{number:03d}.tar";value=completed(name)
        if value is None:
            if (out/name).exists():raise FileExistsError("Archive without receipt; inspect before resuming: "+name)
            value=stream_part(out/name,[(a["pack_path"],f"{ROOT}/raw/packs/{number:03d}/input.pack")],
                journal=receipts/(name+".prepared.json"),extra=dict(source_inventory_sha256=inventory_sha,
                indexed_rows=a["rows"],completed_unix=time.time()))
            atomic(receipts/(name+".json"),value)
        archives.append(value)
        atomic(out/"progress.json",dict(state="packing",completed_raw_parts=number+1,total_raw_parts=len(inventory["packs"]),
            bytes_written=sum(r["bytes"] for r in archives),latest=name))
        print(json.dumps(dict(pack=number+1,total=len(inventory["packs"]),archive=name,sha256=value["sha256"])),flush=True)
    name="NecTo-training-metadata.tar";metadata=completed(name)
    if metadata is None:
        if (out/name).exists():raise FileExistsError("Metadata archive without receipt")
        original=next(a for a in inventory["assets"] if a["role"]=="draw_index");portable=stage/"portable_index.sqlite"
        shutil.copyfile(original["path"],portable)
        db=sqlite3.connect(portable)
        try:
            for number,a in enumerate(inventory["packs"]):
                db.execute("UPDATE samples SET pack_path=? WHERE pack_path=?",(f"raw/packs/{number:03d}/input.pack",a["pack_path"]))
            db.commit()
        finally:db.close()
        provenance=dict(source_inventory_sha256=inventory_sha,packs=[r["files"][0] for r in archives],
            portable_index=dict(path="metadata/portable_index.sqlite",sha256=digest(portable),
                remapped_fields=["samples.pack_path"],path_resolution="relative to NecTo-main/data/training"),original_databases_preserved=True)
        atomic(stage/"provenance.json",provenance)
        files=[(a["path"],f"{ROOT}/metadata/{a['role']}{Path(a['path']).suffix}") for a in inventory["assets"]]
        files += [(portable,f"{ROOT}/metadata/portable_index.sqlite"),(stage/"provenance.json",f"{ROOT}/metadata/provenance.json")]
        metadata=stream_part(out/name,files,journal=receipts/(name+".prepared.json"),
            extra=dict(source_inventory_sha256=inventory_sha,completed_unix=time.time()))
        atomic(receipts/(name+".json"),metadata)
    archives.append(metadata)
    manifest=dict(schema="NecTo_BB150k_training_data_packages_v2",state="complete",source_inventory_sha256=inventory_sha,
        archive_root=ROOT,archives=archives,original_paths_preserved_in_provenance=True,training_run=False,
        integrity="SHA256 accumulated during archive writes; source SHA256 in same stream; equal source before/after stat")
    atomic(out/"manifest.json",manifest)
    atomic(out/"progress.json",dict(state="complete",archives=len(archives),bytes_written=sum(r["bytes"] for r in archives)))
    print(json.dumps(dict(state="complete",manifest=str(out/"manifest.json"))),flush=True)

if __name__=="__main__":main()
