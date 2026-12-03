#!/usr/bin/env python3
"""NecTo MMseqs18 primitive pipeline: createdb x2, prefilter, align, convertalis.

No workflow shell/easy-search/search/clustering is invoked. Full scientific flow
requires matching CLI-help/binary pins and a successful two-sequence synthetic
primitive/identity fixture. V1 is retained as unexecuted historical design.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import time
from NecTo_audit_PPI_exposure import read_queries,read_alignments,sha,process_identity
from NecTo_PPI_homolog_search import validate_fasta,proc_snapshot,descendants,dump

BINARY_SHA='b7ef6e0e33df5dd4fa9cf988cbd8b4988c11a3a1255d2c377f13e1bb40c157fb'
HELP_SHA='f10fa8daa6d9143b750eb4aa1b2ed6e09dca1f2ecc1a908ef3b91c7f48ef7171'
OFFICIAL_SOURCES=[
 'https://github.com/soedinglab/MMseqs2/wiki/Home/67ba9c6637b4b5121a73e5de034dd0c3414d2b81',
 'https://raw.githubusercontent.com/soedinglab/MMseqs2/18-8cc5c/src/commons/Parameters.cpp',
 'https://raw.githubusercontent.com/soedinglab/MMseqs2/18-8cc5c/src/MMseqsBase.cpp',
]


def check_help_gate(path,entry):
    if any(len(pin)!=64 or re.fullmatch('[0-9a-f]{64}',pin) is None for pin in (BINARY_SHA,HELP_SHA)):
        raise ValueError('Implementation SHA pin must be exactly64 lowercase hexadecimal characters')
    if sha(path)!=HELP_SHA:raise ValueError('CLI help receipt SHA differs from independently read owning18-8cc5c help')
    receipt=json.loads(Path(path).read_text(encoding='utf-8'))
    if receipt.get('scope')!='CLI help only; no scientific inputs read':raise ValueError('Not the help-only gate')
    if receipt.get('binary_sha256')!=BINARY_SHA or sha(entry)!=BINARY_SHA:raise ValueError('Actual MMseqs binary SHA differs')
    for name in ('version','createdb','prefilter','align','convertalis'):
        record=receipt['commands'][name]
        if record['returncode']!=0:raise ValueError('Owning help command failed: '+name)
        observed=record['observed']
        if not observed['comm'].startswith('NecTo') or not Path(observed['argv'][0]).name.startswith('NecTo'):
            raise ValueError('Help gate did not observe NecTo actual process identity')
        if not observed.get('start_ticks') or not observed.get('pid'):raise ValueError('Help process identity missing')
    return receipt


def stage_commands(entry,query_fasta,target_fasta,out,threads):
    entry=str(entry)  # preserve NecTo symlink argv0; do not realpath executable
    q,t,p,a=(str(out/name) for name in ('queryDB','targetDB','prefilterDB','alignmentDB'))
    raw=str(out/'raw_direct_alignments.tsv')
    return [
      ('createdb_query',[entry,'createdb',str(query_fasta),q,'--dbtype','1','--shuffle','0','--threads',str(threads)]),
      ('createdb_target',[entry,'createdb',str(target_fasta),t,'--dbtype','1','--shuffle','0','--threads',str(threads)]),
      ('prefilter',[entry,'prefilter',q,t,p,'-s','7.5','--max-seqs','300',
          '--threads',str(threads),'--split-memory-limit','64G']),
      ('align',[entry,'align',q,t,p,a,'--min-seq-id','0.3','-c','0.8','--cov-mode','0',
          '-e','1e-3','--alignment-mode','3','--seq-id-mode','0','--threads',str(threads)]),
      ('convertalis',[entry,'convertalis',q,t,a,raw,'--format-output',
          'query,target,fident,qcov,tcov,evalue','--threads',str(threads)]),
    ]


def read_process(pid):
    path=Path('/proc')/str(pid)
    try:
        stat=(path/'stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,ppid=int(stat[1]),start_ticks=stat[19],
            comm=(path/'comm').read_text().strip(),
            argv=[x.decode(errors='replace') for x in (path/'cmdline').read_bytes().split(b'\0') if x])
    except (FileNotFoundError,ProcessLookupError):return None


def run_stage(name,command,out):
    """One explicit C++ primitive, shell=False, next stage gated on identity+exit0."""
    started=time.time();own=None;observed={};bad=[]
    log=out/(name+'.log')
    def observe(records):
        for p in records:
            # Kernel may expose an exiting zombie with empty argv; record it without
            # calling that an unlabelled executable. At least one live root required.
            if not p['argv']:continue
            observed[(p['pid'],p['start_ticks'])]=p
            if own is not None and p['pid']!=own.pid:
                bad.append(dict(p,identity_failure='unexpected helper in single-process primitive'))
            elif not p['comm'].startswith('NecTo') or not Path(p['argv'][0]).name.startswith('NecTo'):
                bad.append(p)
    try:
        with log.open('wb') as f:
            own=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,shell=False,start_new_session=True)
            # Popen has returned after exec; inspect this PID directly before /proc scan.
            first=read_process(own.pid)
            if first:observe([first])
            while own.poll() is None:
                observe(descendants(proc_snapshot(),own.pid))
                if bad:raise RuntimeError('Owned primitive/helper failed NecTo identity; next stage forbidden')
                time.sleep(.01)
            if bad:raise RuntimeError('Non-NecTo primitive/helper was observed')
            if own.returncode:raise RuntimeError('Primitive exited '+str(own.returncode))
            if not any(p['pid']==own.pid and Path(p['argv'][0]).name.startswith('NecTo_mmseqs') for p in observed.values()):
                raise RuntimeError('No live primitive root identity observed; cannot waive identity gate')
    except BaseException as exc:
        if own is not None:
            try:os.killpg(own.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            if own.poll() is None:
                try:own.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(own.pid,signal.SIGKILL);own.wait()
        result=dict(stage=name,command=command,state='failed',error=type(exc).__name__+': '+str(exc),
            observed_processes=list(observed.values()),bad_processes=bad,elapsed_seconds=time.time()-started)
        dump(out/(name+'_receipt.json'),result)
        raise
    result=dict(stage=name,command=command,state='complete',returncode=own.returncode,
        observed_processes=list(observed.values()),observed_helpers=[p for p in observed.values() if p['pid']!=own.pid],
        identity_gate_passed=True,log_sha256=sha(log),elapsed_seconds=time.time()-started)
    dump(out/(name+'_receipt.json'),result)
    return result


def fixture_sequences():
    rng=random.Random(73629)
    return [''.join(rng.choice('ACDEFGHIKLMNPQRSTVWY') for _ in range(180)) for _ in range(2)]


def normalize_raw(raw,normalized,mapping):
    with Path(raw).open(encoding='utf-8') as f,Path(normalized).open('w',encoding='utf-8',newline='') as g:
        writer=csv.writer(g,delimiter='\t',lineterminator='\n')
        writer.writerow(('query_id','target_sha256','identity','qcov','tcov','evalue'))
        for line in f:
            if not line.strip():continue
            fields=line.rstrip('\n').split('\t')
            if len(fields)!=6 or fields[0] not in mapping:raise ValueError('Unexpected primitive convertalis columns/query ID')
            match=re.fullmatch(r'(?:seqsha256_)?([0-9a-fA-F]{64})',fields[1])
            if match is None:raise ValueError('Target ID is not explicit SHA')
            writer.writerow((mapping[fields[0]],match.group(1).lower(),*fields[2:]))


def run(a):
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    identity=process_identity()
    check_help_gate(a.help_receipt,a.mmseqs)
    if not a.mmseqs.name.startswith('NecTo_mmseqs'):raise ValueError('Use owning NecTo_mmseqs executable entry')
    if not 1<=a.threads<=64:raise ValueError('threads must be1..64')
    receipt=dict(schema='NecTo_PPI_homolog_primitive_v2',state='planned',mode=a.mode,
        process=identity,help_receipt_sha256=HELP_SHA,binary_sha256=BINARY_SHA,
        code_sha256=sha(__file__),official_primary_sources=OFFICIAL_SOURCES,
        old_receipt_scope='Old joint receipt verified MMseqs compute executable identities; shell controllers were not all NecTo.',
        recipe='createdb(query),createdb(target),single prefilter,single align,convertalis; explicit native primitives, no workflow shell',
        easy_search_equivalence_claim=False,
        operational_thresholds=dict(identity_min=.3,qcov_min=.8,tcov_min=.8,evalue_max=.001),
        heuristic_parameters=dict(sensitivity=7.5,max_seqs=300,alignment_mode=3,seq_id_mode=0,
            threads=a.threads,split_memory_limit='64G',createdb_dbtype=1,createdb_shuffle=0),
        limitations=['One-pass primitive recipe is separately registered and not asserted identical to easy-search internal workflow.',
            'Heuristic prefilter/max-seqs300 can miss homologs; no-match is not evidence of structural independence.',
            '64G limits memory per prefilter split, not a hard cap on total RSS.',
            'Polling records observed processes; native primitive architecture and help/binary pins complement runtime identity evidence.'],
        no_new_test=True,no_new_split=True,labels_read=False,model_work=False,training=False)
    query_fasta=out/'PPI_queries.fasta';mapping={};self_targets={}
    if a.mode=='fixture':
        sequences=fixture_sequences();target_fasta=out/'synthetic_target.fasta'
        with query_fasta.open('w',encoding='utf-8') as q,target_fasta.open('w',encoding='utf-8') as t:
            for i,sequence in enumerate(sequences):
                key='NecTo_fixture_q'+str(i);mapping[key]=key
                target=hashlib.sha256(sequence.encode()).hexdigest();self_targets[key]=target
                q.write('>'+key+'\n'+sequence+'\n');t.write('>'+target+'\n'+sequence+'\n')
        queries=[dict(query_id=k) for k in mapping.values()]
        receipt.update(query_count=2,fixture='two deterministic artificial180AA sequences, self-recovery expected; no biological inference')
    else:
        if not a.queries or not a.target_fasta or not a.fixture_receipt or not a.target_scope:
            raise ValueError('Full mode requires queries,target-fasta,fixture-receipt,target-scope')
        fixture=json.loads(a.fixture_receipt.read_text(encoding='utf-8'))
        if fixture.get('state')!='complete_synthetic_primitive_QA' or fixture.get('binary_sha256')!=BINARY_SHA or fixture.get('code_sha256')!=sha(__file__):
            raise ValueError('Matching current-code synthetic primitive proof required before scientific inputs/search')
        if not fixture.get('all_stage_identity_gates_passed') or not fixture.get('synthetic_self_recovery_passed'):
            raise ValueError('Synthetic identity/alignment proof incomplete')
        queries=read_queries(a.queries)
        if len(queries)!=691 or len({q['context_id'] for q in queries})!=264:
            raise ValueError('Full flow must use all frozen691queries/264contexts, no scientific query pilot')
        with query_fasta.open('w',encoding='utf-8') as f:
            for i,q in enumerate(queries):
                key=f'NecToPPI_q{i:06d}';mapping[key]=q['query_id'];f.write('>'+key+'\n'+q['sequence']+'\n')
        target_fasta=a.target_fasta.resolve()
        receipt.update(query_count=len(queries),queries_sha256=sha(a.queries),target_scope=a.target_scope,
            target_fasta=str(target_fasta),fixture_receipt_sha256=sha(a.fixture_receipt))
    dump(out/'query_id_map.json',mapping)
    stages=stage_commands(a.mmseqs,query_fasta,target_fasta,out,a.threads)
    receipt['stages']=[dict(stage=n,command=c,state='planned') for n,c in stages]
    receipt['query_fasta_sha256']=sha(query_fasta)
    receipt['disk_budget']=dict(target_fasta_bytes=target_fasta.stat().st_size,
        reservation_bytes=int(a.disk_budget_gib*1024**3),free_bytes=shutil.disk_usage(out).free,
        note='New target/query DBs only in this run. Budget is a reservation/estimate, not measured peak. No reuse of old joint DB/workflow.')
    dump(out/'receipt.json',receipt)
    if not a.execute:print(json.dumps(receipt,ensure_ascii=False),flush=True);return 2
    if receipt['disk_budget']['free_bytes']<receipt['disk_budget']['reservation_bytes']:
        raise ValueError('Requested new-run disk reservation exceeds actual free space')
    receipt['target_fasta_validation']=validate_fasta(target_fasta)
    started=time.time();receipt['state']='running'
    def terminate(signum,frame):raise KeyboardInterrupt('Received signal '+str(signum))
    signal.signal(signal.SIGTERM,terminate)
    dump(out/'receipt.json',receipt)
    try:
        for i,(name,command) in enumerate(stages):
            result=run_stage(name,command,out)
            receipt['stages'][i]=result
            dump(out/'receipt.json',receipt)
            print(json.dumps(dict(stage=name,state=result['state'],observed_processes=len(result['observed_processes']),
                elapsed_s=round(time.time()-started,1))),flush=True)
        raw=out/'raw_direct_alignments.tsv';normalized=out/'direct_homolog_hits.tsv'
        normalize_raw(raw,normalized,mapping)
        hits,checks=read_alignments(normalized,{q['query_id']:q for q in queries})
        if a.mode=='fixture':
            rows=list(csv.DictReader(normalized.open(encoding='utf-8'),delimiter='\t'))
            recovered={r['query_id'] for r in rows if r['target_sha256']==self_targets[r['query_id']]
                and float(r['identity'])>=.999 and float(r['qcov'])>=.999 and float(r['tcov'])>=.999}
            if recovered!=set(self_targets):raise ValueError('Synthetic primitive full-coverage self-recovery failed')
            receipt['synthetic_self_recovery_passed']=True
        receipt.update(state='complete_synthetic_primitive_QA' if a.mode=='fixture' else 'complete_direct_operational_search',
            all_stage_identity_gates_passed=True,process_identity_gate_passed=True,
            raw_sha256=sha(raw),normalized_tsv=str(normalized),normalized_sha256=sha(normalized),
            passing_unique_query_target_pairs=len(hits),alignment_checks=checks,
            actual_output_bytes=sum(p.stat().st_size for p in out.iterdir() if p.is_file()),
            elapsed_seconds=time.time()-started)
    except BaseException as exc:
        receipt.update(state='failed',error=type(exc).__name__+': '+str(exc),elapsed_seconds=time.time()-started)
        dump(out/'receipt.json',receipt);raise
    dump(out/'receipt.json',receipt);print(json.dumps(receipt,ensure_ascii=False),flush=True)
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('fixture','full'),required=True)
    for name in ('mmseqs','help-receipt','output'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('queries','target-fasta','fixture-receipt'):p.add_argument('--'+name,type=Path)
    p.add_argument('--target-scope')
    p.add_argument('--threads',type=int,default=64)
    p.add_argument('--disk-budget-gib',type=float,default=10)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if a.disk_budget_gib<=0:p.error('disk-budget-gib must be positive')
    return run(a)


if __name__=='__main__':raise SystemExit(main())
