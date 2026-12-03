#!/usr/bin/env python3
"""NecTo D1 v2 bounded spawn projection. Never imports/edits a running controller.

Workers only read SHA-verified raw records and run the unchanged v2 adapter/QA.
Coordinator alone owns manifest ordering, full source SHA, output and exact audit.
"""
from __future__ import annotations
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import socket
import signal
import sqlite3
import sys
import time

# Set before workers import NumPy; no scientific rule/precision change.
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'

_WORKER = {}


def write_json(path, obj):
    path=Path(path)
    pending=path.with_suffix('.pending')
    pending.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    pending.replace(path)


def process_identity(comm):
    result=dict(host=socket.gethostname(),pid=os.getpid(),argv=sys.argv)
    if os.name=='posix':
        import ctypes
        libc=ctypes.CDLL(None,use_errno=True)
        if libc.prctl(15,comm.encode(),0,0,0)!=0:
            raise RuntimeError('Cannot label NecTo process')
        result.update(comm=Path('/proc/self/comm').read_text().strip(),
            start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
            actual_argv=[x.decode(errors='replace') for x in Path('/proc/self/cmdline').read_bytes().split(b'\0') if x])
        if Path(result['actual_argv'][0]).name!='NecTo_integrate':
            raise RuntimeError('Actual argv0 must be NecTo_integrate, including spawn workers')
        if not result['comm'].startswith('NecTo'):
            raise RuntimeError('NecTo comm verification failed')
    return result


def array_digest(inputs):
    """Bitwise dtype/shape/key/data witness, no rounding or float reduction."""
    h=hashlib.sha256()
    for key in sorted(inputs):
        value=inputs[key]
        h.update(key.encode()+b'\0')
        h.update(str(value.dtype).encode()+b'\0')
        h.update(json.dumps(list(value.shape),separators=(',',':')).encode()+b'\0')
        h.update(value.tobytes(order='C'))
    return h.hexdigest()


def worker_init(reader_path,identity_dir):
    # First initializer action is the identity gate, before scientific imports/read.
    identity=process_identity('NecTo_D1worker')
    write_json(Path(identity_dir)/(str(identity['pid'])+'.json'),identity)
    import protein_adapter_v2 as adapter
    _WORKER.update(adapter=adapter,reader=adapter.load_reader(reader_path),loaders={},identity=identity)


def analyze_raw(adapter,sample,do_qa,need_masked=False):
    import numpy as np
    nodes,eligible,_=adapter.protein_nodes_and_eligible(sample)
    if not len(nodes) or not eligible.any():
        return dict(state='excluded',reason='no_eligible_standard_AA_with_valid_backbone')
    projected=adapter.adapt(sample,np.empty(0,np.int64))
    targets=nodes[np.flatnonzero(eligible)[:3]].astype(np.int64)
    masked_digest=None
    if do_qa or need_masked:
        masked_digest=array_digest(adapter.adapt(sample,targets)['inputs'])
    if do_qa:
        adapter.qa_record(sample)
    chains=len(np.unique(projected['inputs']['chain_idx'][projected['inputs']['node_mask']]))
    return dict(state='complete',audit=projected['audit'],protein_chain_count=chains,
        input_digest=array_digest(projected['inputs']),
        masked_input_digest=masked_digest,
        digest_target_raw_nodes=targets.tolist(),qa_performed=bool(do_qa))


def worker_task(manifest,row,do_qa):
    try:
        adapter=_WORKER['adapter']
        if manifest not in _WORKER['loaders']:
            _WORKER['loaders'][manifest]=adapter.RawRecordLoader(_WORKER['reader'],manifest)
        sample=_WORKER['loaders'][manifest].read(row)
        result=analyze_raw(adapter,sample,do_qa)
        result['worker_pid']=os.getpid()
        return result
    except Exception as exc:
        return dict(state='failed',worker_pid=os.getpid(),error=type(exc).__name__+': '+str(exc))


def record_stream(path,cap):
    """Yield raw line bytes to coordinator only; never materialize whole manifest."""
    with Path(path).open('rb') as source:
        rows=0
        for line_number,line in enumerate(source,1):
            if cap and rows>=cap:
                break
            if line.strip():
                rows+=1
            yield line_number,line


def run(args):
    if args.workers<1 or args.workers>24 or not 1<=args.max_pending<=96:
        raise ValueError('workers must be1..24; max-pending1..96')
    if args.qa_samples<1000 or args.max_rows<0 or args.compare_serial_rows<1:
        raise ValueError('qa-samples>=1000; max-rows>=0; compare-serial-rows>=1')
    if args.compare_serial_rows>args.qa_samples:
        raise ValueError('compare-serial-rows must not exceed qa-samples')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    identity=process_identity('NecTo_D1coord')
    import protein_adapter_v2 as adapter
    from NecTo_project_D1_v2 import provenance_tokens,EXPECTED
    reader=adapter.load_reader(args.reader)
    child_dir=out/'worker_identities';child_dir.mkdir()
    db=sqlite3.connect(out/'exact_overlap.sqlite')
    db.execute('PRAGMA temp_store=MEMORY')
    db.executescript('CREATE TABLE samples(sid TEXT PRIMARY KEY,split TEXT);'
        'CREATE TABLE tokens(kind TEXT,value TEXT,split TEXT,PRIMARY KEY(kind,value,split));'
        'CREATE INDEX tokens_lookup ON tokens(kind,value);')
    report=dict(schema='NecTo_D1_parallel_v2_receipt',adapter_schema=adapter.SCHEMA,
        state='running',data_version='D1',dataset_ready_for_training=False,
        original_split_inherited=True,no_new_test=True,no_repack=True,
        coordinator=identity,workers=args.workers,max_pending=args.max_pending,
        multiprocessing_start_method='spawn',threads_per_worker=1,
        adapter_sha256=adapter.sha256_file(Path(__file__).with_name('protein_adapter_v2.py')),
        code_sha256=adapter.sha256_file(__file__),reader_sha256=adapter.sha256_file(args.reader),
        model_work=False,training=False,full_physical_reads=True,
        exact_overlap_only=True,homolog_overlap_audited=False,external_PPI_overlap_audited=False,
        restart_policy='No resume/append; immutable new output directory per attempt; partial never accepted',
        order='source manifest order preserved; no completion-order reordering',
        qa_policy='First1000 accepted views per split fully QA; in-flight overshoot may do extra QA, reported separately',
        comparison_policy='First N accepted rows per split independently reread serially using same v2 adapter and target nodes; dtype/shape/bytes exact input digests',
        splits={},failures=0)
    started=time.time()
    def terminate(signum, frame):
        raise KeyboardInterrupt('Requested signal '+str(signum)+'; drain bounded child work, mark partial and do not resume')
    signal.signal(signal.SIGTERM,terminate)
    executor=ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'),
        initializer=worker_init,initargs=(str(args.reader.resolve()),str(child_dir)))
    failures=(out/'failures.jsonl').open('w',encoding='utf-8')
    excluded=(out/'excluded.jsonl').open('w',encoding='utf-8')
    try:
        for split in ('train','validation'):
            manifest=getattr(args,split).resolve()
            serial_loader=adapter.RawRecordLoader(reader,manifest)
            counts,sources=Counter(),Counter()
            qa_used=qa_actual=compared=0
            digest=hashlib.sha256();output_digest=hashlib.sha256();processed=0
            pending=deque();iterator=iter(record_stream(manifest,args.max_rows));finished=False
            dest=out/(split+'_protein_manifest.jsonl')
            with dest.open('w',encoding='utf-8') as writer,(out/(split+'_input_digests.jsonl')).open('w',encoding='utf-8') as witnesses:
                while pending or not finished:
                    while len(pending)<args.max_pending and not finished:
                        try:
                            lineno,raw_line=next(iterator)
                        except StopIteration:
                            finished=True;break
                        digest.update(raw_line)
                        if not raw_line.strip():continue
                        counts['manifest_rows']+=1
                        envelope=dict(line=lineno,line_sha256=hashlib.sha256(raw_line).hexdigest(),sample_id='<unparsed>')
                        try:
                            row=json.loads(raw_line)
                            envelope.update(row=row,sample_id=str(row['sample_id']))
                            if row.get('split')!=split:raise adapter.AdapterError('Source split mismatch')
                            envelope['tokens']=provenance_tokens(row)
                            # All submissions before first1000 accepted completions request QA.
                            # Ordered draining guarantees first1000 accepted rows have QA.
                            envelope['future']=executor.submit(worker_task,str(manifest),row,qa_used<args.qa_samples)
                        except Exception as exc:
                            envelope['immediate']=dict(state='failed',error=type(exc).__name__+': '+str(exc))
                        pending.append(envelope)
                    if not pending:continue
                    env=pending.popleft()
                    result=env.get('immediate')
                    if result is None:
                        result=env['future'].result()  # ordered wait; at most96 bounded futures
                    processed+=1
                    sid=env['sample_id']
                    try:
                        db.execute('INSERT INTO samples VALUES(?,?)',(sid,split))
                    except sqlite3.IntegrityError:
                        result=dict(state='failed',error='Duplicate sample_id across source manifests')
                    if result['state']=='failed':
                        report['failures']+=1;counts['failed_records']+=1
                        failures.write(json.dumps(dict(split=split,line=env['line'],sample_id=sid,
                            error=result['error'],worker_pid=result.get('worker_pid')),ensure_ascii=False)+'\n')
                    elif result['state']=='excluded':
                        counts['physical_records']+=1;counts['excluded_no_eligible_protein']+=1
                        excluded.write(json.dumps(dict(split=split,line=env['line'],sample_id=sid,reason=result['reason']))+'\n')
                    else:
                        row=env['row'];counts['physical_records']+=1
                        if result['qa_performed']:qa_actual+=1
                        if qa_used<args.qa_samples:
                            if not result['qa_performed']:raise RuntimeError('First1000 accepted record lacks full QA')
                            qa_used+=1
                        compare_error=None;did_compare=False
                        if compared<args.compare_serial_rows:
                            serial=analyze_raw(adapter,serial_loader.read(row),False,True)
                            keys=('state','audit','protein_chain_count','input_digest','masked_input_digest','digest_target_raw_nodes')
                            if any(serial.get(k)!=result.get(k) for k in keys):
                                compare_error='Parallel and serial v2 raw/masked adapter input digest or counts differ'
                            compared+=1
                            did_compare=True
                        if compare_error:
                            report['failures']+=1;counts['serial_comparison_failed']+=1
                            failures.write(json.dumps(dict(split=split,line=env['line'],sample_id=sid,error=compare_error))+'\n')
                        for key,value in result['audit'].items():counts[key]+=value
                        sources[str(row['source'])]+=1
                        chains=result['protein_chain_count']
                        counts['single_chain_views' if chains==1 else 'multichain_views_not_verified_PPI']+=1
                        db.executemany('INSERT OR IGNORE INTO tokens VALUES(?,?,?)',[(k,v,split) for k,v in env['tokens']])
                        projection=dict(projection_schema=adapter.SCHEMA,data_version='D1',sample_id=sid,
                            source=row['source'],split=split,group_id=row['group_id'],parent_ids=row['parent_ids'],
                            full_source_sequence_sha256s=[v for k,v in env['tokens'] if k=='sequence'],
                            adapter_sha256=report['adapter_sha256'],raw_manifest_path=str(manifest),
                            raw_manifest_line=env['line'],raw_manifest_line_sha256=env['line_sha256'],
                            raw_record=row,projection_audit=result['audit'],protein_chain_count=chains,assembly_role='unverified')
                        text=json.dumps(projection,ensure_ascii=False,separators=(',',':'))+'\n'
                        writer.write(text);output_digest.update(text.encode('utf-8'))
                        witnesses.write(json.dumps(dict(sample_id=sid,line=env['line'],
                            input_digest=result['input_digest'],masked_input_digest=result['masked_input_digest'],
                            target_raw_nodes=result['digest_target_raw_nodes'],worker_pid=result['worker_pid'],
                            serial_compared=did_compare))+'\n')
                        counts['written_views']+=1
                    if processed%50==0:
                        db.commit();writer.flush();witnesses.flush();failures.flush();excluded.flush()
                        report['splits'][split]=dict(counts=dict(counts),qa_records=qa_used,
                            qa_actual_performed=qa_actual,serial_compared=compared,state='running')
                        report['elapsed_seconds']=time.time()-started
                        write_json(out/'receipt.running.json',report)
                        print(json.dumps(dict(split=split,processed=processed,pending=len(pending),
                            written=counts['written_views'],qa=qa_used,qa_actual=qa_actual,
                            failed=report['failures'],elapsed_s=round(time.time()-started,1))),flush=True)
            db.commit()
            full=not args.max_rows
            expected_count,expected_sha=EXPECTED[split]
            report['splits'][split]=dict(counts=dict(counts),sources=dict(sources),qa_records=qa_used,
                qa_actual_performed=qa_actual,serial_compared=compared,
                serial_comparison_failures=counts['serial_comparison_failed'],
                full_manifest_scanned=full,manifest_sha256=digest.hexdigest(),
                expected_source_pins_pass=full and counts['manifest_rows']==expected_count and digest.hexdigest()==expected_sha,
                output=str(dest),output_sha256=output_digest.hexdigest(),output_bytes=dest.stat().st_size)
            write_json(out/'receipt.running.json',report)
    except BaseException as exc:
        report.update(state='failed_fatal',fatal_error=type(exc).__name__+': '+str(exc),elapsed_seconds=time.time()-started)
        write_json(out/'receipt.json',report)
        raise
    finally:
        # Running work is drained; no detached/unlabelled scientific child is left.
        executor.shutdown(wait=True,cancel_futures=True)
        failures.close();excluded.close()
    overlaps={}
    with (out/'exact_overlap_examples.jsonl').open('w',encoding='utf-8') as examples:
        for kind in ('group','parent','sequence'):
            count=0
            for value, in db.execute('SELECT value FROM tokens WHERE kind=? GROUP BY value HAVING COUNT(DISTINCT split)>1',(kind,)):
                count+=1
                if count<=10000:examples.write(json.dumps(dict(kind=kind,value=value))+'\n')
            overlaps[kind]=count
    db.close()
    children=[json.loads(p.read_text(encoding='utf-8')) for p in sorted(child_dir.glob('*.json'))]
    report.update(exact_overlap_counts=overlaps,worker_identities=children,elapsed_seconds=time.time()-started)
    gates=dict(no_failures=report['failures']==0,no_exact_overlap=not any(overlaps.values()),
        physical_QA_each_split1000=all(v['qa_records']>=args.qa_samples for v in report['splits'].values()),
        serial_bitwise_comparison_each_split=all(v['serial_compared']>=args.compare_serial_rows and not v['serial_comparison_failures'] for v in report['splits'].values()),
        all_spawn_workers_have_NecTo_identity=len(children)==args.workers,
        complete_pinned_sources=all(v['expected_source_pins_pass'] for v in report['splits'].values()))
    report['gates']=gates
    report['state']='complete_D1_parallel_v2_internal_QA' if all(gates.values()) else ('pilot_partial' if args.max_rows and not report['failures'] else 'failed')
    report['remaining_gate']='No READY: full R0/model/optimization/external-PPI exposure and owning D1 data-experiment acceptance remain separate'
    write_json(out/'receipt.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)
    return 0 if all(gates.values()) else (2 if args.max_rows and not report['failures'] else 1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('reader','train','validation','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--workers',type=int,default=24)
    p.add_argument('--max-pending',type=int,default=96)
    p.add_argument('--qa-samples',type=int,default=1000)
    p.add_argument('--compare-serial-rows',type=int,default=50)
    p.add_argument('--max-rows',type=int,default=0)
    return run(p.parse_args())


if __name__=='__main__':
    raise SystemExit(main())
