#!/usr/bin/env python3
"""NecTo D0 frozen-pool locator manifest and physical adapter QA. No repacking."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sqlite3
import time
import numpy as np
import torch
from d0_adapter import (D0Dataset, D0Error, dependencies, immutable_uri, qa, sha,
    LEGACY_SHA, ATOMS_SHA, SCHEMA)

DRAWS_SHA='517c5cc8a9568706ec2c6022b1485f6dc6886023f0fcae8317f1ac599ba1344e'
SCHEDULE_SHA='aa3fbdc5c4816ec24db11e8e94ddb019487400ee485518d4f2300049780904d5'


def dump(path,obj):
    temp=Path(path).with_suffix('.pending')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temp.replace(path)


def process_identity():
    import sys
    p=dict(pid=os.getpid(),argv=sys.argv)
    if os.name=='posix':
        import ctypes
        if ctypes.CDLL(None).prctl(15,b'NecTo_D0_QA',0,0,0)!=0: raise RuntimeError('NecTo comm failed')
        p.update(comm=Path('/proc/self/comm').read_text().strip(),
            start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])
        p['actual_argv']=[x.decode() for x in Path('/proc/self/cmdline').read_bytes().split(b'\0') if x]
        if not Path(p['actual_argv'][0]).name.startswith('NecTo'):
            raise RuntimeError('Actual argv0 executable must start NecTo')
    return p


def audit_overlap(db):
    """Original full pool, inherited groups only; no 30% homology claim."""
    results={}
    definitions={
        'parent':('parents','parent'), 'sequence':('chains','seqsha'),
        'c95':('chains','c95'), 'c90':('chains','c90'), 'c70':('chains','c70')}
    for name,(table,column) in definitions.items():
        query=f'''SELECT t.{column} AS token FROM {table} t JOIN samples s ON s.id=t.input_id
          WHERE s.split IN ('train','monitor') AND t.{column} IS NOT NULL
          GROUP BY t.{column} HAVING COUNT(DISTINCT s.split)>1'''
        count=0;examples=[]
        for row in db.execute(query):
            count+=1
            if len(examples)<100:examples.append(row[0])
        results[name]=dict(exact_shared_tokens=count,examples=examples)
    count=0;examples=[]
    for row in db.execute("SELECT old_group FROM samples WHERE split IN ('train','monitor') AND old_group IS NOT NULL GROUP BY old_group HAVING COUNT(DISTINCT split)>1"):
        count+=1
        if len(examples)<100:examples.append(row[0])
    results['old_group']=dict(exact_shared_tokens=count,examples=examples)
    return results


def build_manifest(args,out,data,draws):
    path=out/'D0_manifest.sqlite'
    db=sqlite3.connect(path,uri=True)
    db.execute('PRAGMA temp_store=MEMORY')
    db.execute('ATTACH DATABASE ? AS pool',(immutable_uri(args.pool),))
    db.execute('ATTACH DATABASE ? AS exported',(immutable_uri(args.draw_index),))
    db.executescript('''CREATE TABLE samples AS
       SELECT p.id,p.sample_id,p.source,p.split,p.length,p.valid_residues,p.chain_count,p.old_group,p.cell,
              p.path AS pool_path,p.offset AS pool_offset,p.nbytes,p.blob_sha,p.content_sha,
              e.pack_path AS exported_pack,e.offset AS exported_offset
       FROM pool.samples p LEFT JOIN exported.samples e ON p.id=e.id
       WHERE p.split IN ('train','monitor');
       CREATE UNIQUE INDEX sample_id_unique ON samples(sample_id);
       CREATE UNIQUE INDEX input_id_unique ON samples(id);
       CREATE INDEX split_lookup ON samples(split);
       CREATE TABLE drawn_ids(id INTEGER PRIMARY KEY);
       CREATE TABLE excluded(input_id INTEGER PRIMARY KEY,reason TEXT,shared_draw_remap_required INTEGER);
       CREATE TABLE contract(key TEXT PRIMARY KEY,value TEXT);''')
    bad=db.execute('''SELECT count(*) FROM pool.samples p JOIN exported.samples e ON e.id=p.id
       WHERE p.sample_id!=e.sample_id OR p.split!=e.split OR p.blob_sha!=e.blob_sha
       OR p.content_sha!=e.content_sha OR p.nbytes!=e.nbytes''').fetchone()[0]
    if bad: raise D0Error('Exported/pool identity mismatch rows: '+str(bad))
    unique=np.unique(draws)
    db.executemany('INSERT INTO drawn_ids VALUES(?)',((int(i),) for i in unique))
    missing=db.execute("SELECT count(*) FROM drawn_ids d LEFT JOIN samples s ON d.id=s.id WHERE s.id IS NULL OR s.split!='train'").fetchone()[0]
    if missing:raise D0Error('Frozen draws missing/nontrain in manifest: '+str(missing))
    counts={r[0]:r[1] for r in db.execute('SELECT split,count(*) FROM samples GROUP BY split')}
    if counts!={'train':1281209,'monitor':1280}:
        raise D0Error('D0 pool denominator mismatch: '+repr(counts))
    contract=dict(schema=SCHEMA,data_version='D0',pool=str(args.pool.resolve()),
        draw_index=str(args.draw_index.resolve()),draws=str(args.draws.resolve()),schedule=str(args.schedule.resolve()),
        original_split='train/monitor unchanged; monitor is original monitoring pool, not new validation/test',
        provenance='parents/chains/c95/c90/c70/aliases read from original readonly pool by input_id',
        default_remap='none; all original draws retained; any excluded input requires separately preregistered common remap')
    db.executemany('INSERT INTO contract VALUES(?,?)',((k,json.dumps(v,ensure_ascii=False)) for k,v in contract.items()))
    db.commit();db.close()
    return path,dict(pool_counts=counts,exported_index_count=data.index.execute('SELECT count(*) FROM samples').fetchone()[0],
        unique_frozen_draw_ids=len(unique),frozen_draw_count=len(draws),draw_missing=missing)


def run(args):
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    identity=process_identity()
    legacy,atoms=dependencies(args.legacy_module,args.atoms_module)
    for path,expected in ((args.draws,DRAWS_SHA),(args.schedule,SCHEDULE_SHA)):
        if sha(path)!=expected:raise D0Error('Frozen draw/schedule SHA mismatch')
    draws=np.load(args.draws,mmap_mode='r');schedule=np.load(args.schedule,mmap_mode='r')
    if draws.dtype!=np.int64 or draws.shape!=(2400000,) or schedule.shape!=(2400000,3) or schedule.dtype!=np.int64:
        raise D0Error('Frozen 150k draw/schedule shape or dtype mismatch')
    data=D0Dataset(args.pool,args.draw_index,legacy,atoms)
    report=dict(schema='NecTo_D0_manifest_adapter_QA_v1',state='running',data_version='D0',
        process=identity,no_repack=True,no_new_split=True,no_new_test=True,model_work=False,training=False,
        dataset_ready_for_training=False,draws_sha256=DRAWS_SHA,schedule_sha256=SCHEDULE_SHA,
        legacy_module_sha256=LEGACY_SHA,atoms_module_sha256=ATOMS_SHA,
        adapter_sha256=sha(Path(__file__).with_name('d0_adapter.py')),controller_sha256=sha(__file__),
        metadata_scope='Original pool provenance and 95/90/70 clusters; not new 30% isolation',
        qa={},failures=0,exclusions_require_shared_draw_remap=False)
    started=time.time()
    if not args.pilot:
        manifest,counts=build_manifest(args,out,data,draws)
        report.update(manifest=str(manifest),manifest_counts=counts)
        report['overlap_audit']=audit_overlap(data.pool)
        dump(out/'receipt.running.json',report)
    # Train selection follows original frozen draw order, unique IDs, never resampling.
    target_train=args.qa_train if not args.pilot else min(args.qa_train,args.pilot)
    target_monitor=1280 if not args.pilot else min(1280,args.pilot)
    train=[];seen=set()
    for value in draws:
        i=int(value)
        if i not in seen:
            seen.add(i);train.append(i)
        if len(train)==target_train:break
    monitor=[int(r[0]) for r in data.pool.execute("SELECT id FROM samples WHERE split='monitor' ORDER BY id")]
    if len(monitor)!=1280:raise D0Error('Original monitor count is not1280')
    with (out/'physical_QA.jsonl').open('w',encoding='utf-8') as records, (out/'exclusions.jsonl').open('w',encoding='utf-8') as exclusions:
        for split,ids in (('train',train),('monitor',monitor[:target_monitor])):
            count=Counter();sources=Counter()
            for input_id in ids:
                try:
                    payload,provenance=data.load(input_id)
                    checks=qa(payload,atoms)
                    count['physical_QA_passed']+=1
                    count['targets']+=checks['standard_AA_targets']
                    count['unknown_residues']+=checks['unknown_AA']
                    count['invalid_backbone_nodes']+=checks['invalid_backbone']
                    count['backbone_valid_but_not_eligible']+=checks['legacy_full_backbone_valid']-checks['standard_AA_targets']
                    count[provenance['selected_locator']['role']]+=1
                    sources[provenance['pool']['source']]+=1
                    records.write(json.dumps(dict(input_id=input_id,split=split,state='passed',checks=checks,
                        locator=provenance['selected_locator'],fallback_errors=provenance['fallback_errors']))+'\n')
                except Exception as exc:
                    count['failed']+=1;report['failures']+=1
                    if not args.pilot:
                        with sqlite3.connect(report['manifest']) as exclusion_db:
                            exclusion_db.execute('INSERT OR REPLACE INTO excluded VALUES(?,?,1)',
                                (input_id,type(exc).__name__+': '+str(exc)))
                    exclusions.write(json.dumps(dict(input_id=input_id,split=split,error=type(exc).__name__+': '+str(exc),
                        action='NO_SUBSTITUTION; common manifest exclusion and shared frozen-draw remap must be preregistered'))+'\n')
                    exclusions.flush()
                    report['exclusions_require_shared_draw_remap']=True
                if sum(count[k] for k in ('physical_QA_passed','failed'))%25==0:
                    print(json.dumps(dict(split=split,counts=dict(count),elapsed_s=round(time.time()-started,1))),flush=True)
            report['qa'][split]=dict(counts=dict(count),sources=dict(sources),requested=len(ids))
            dump(out/'receipt.running.json',report)
    gates=dict(no_physical_QA_failure=report['failures']==0,
        train_at_least1000=report['qa']['train']['counts'].get('physical_QA_passed',0)>=1000,
        all_original_monitor1280=report['qa']['monitor']['counts'].get('physical_QA_passed',0)==1280,
        full_pool_manifest=not bool(args.pilot))
    if not args.pilot:
        # Coarser c90/c70 shared clusters are disclosed, not retroactively new gates.
        gates['original_parent_sequence_c95_oldgroup_no_cross_split_exact']=all(
            report['overlap_audit'][k]['exact_shared_tokens']==0 for k in ('parent','sequence','c95','old_group'))
        report['manifest_sha256']=sha(report['manifest'])
        report['pool_sha256']=sha(args.pool)
        report['draw_index_sha256']=sha(args.draw_index)
    report['gates']=gates
    report['elapsed_seconds']=time.time()-started
    report['state']='pilot_partial' if args.pilot else ('complete_sampled_adapter_QA' if all(gates.values()) else 'failed')
    report['scope_limit']='Train QA sampled, monitor QA exhaustive; raw blob/content and eligibility revalidated at every training read; full model/optimization/PPI gates separate'
    dump(out/'receipt.json',report)
    data.close()
    return (2 if args.pilot and report['failures']==0 else (0 if all(gates.values()) else 1))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('pool','draw-index','draws','schedule','legacy-module','atoms-module','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--qa-train',type=int,default=1000)
    p.add_argument('--pilot',type=int,default=0,help='Positive count per split; no full manifest/SQL overlap audit and never PASS')
    a=p.parse_args()
    if a.qa_train<1000 or a.pilot<0:p.error('qa-train>=1000 and pilot>=0 required')
    return run(a)


if __name__=='__main__':
    raise SystemExit(main())
