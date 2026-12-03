#!/usr/bin/env python3
"""One explicitly selected NecTo mmseqs query search, with process identity audit.

No search runs without --execute. Uses the already owning-validated NecTo_mmseqs
entry; no generic unlabelled mmseqs fallback, no new split and no affinity labels.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from NecTo_audit_PPI_exposure import read_queries,read_alignments,sha,process_identity


def dump(path,obj):
    path=Path(path);pending=path.with_suffix('.pending')
    pending.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');pending.replace(path)


def validate_fasta(path):
    counts=0;header=None;sequence=hashlib.sha256();all_hash=hashlib.sha256()
    with Path(path).open('rb') as f:
        for line in f:
            all_hash.update(line)
            text=line.decode().strip()
            if not text:continue
            if text.startswith('>'):
                if header is not None and sequence.hexdigest()!=header:raise ValueError('Target FASTA SHA header disagrees with sequence')
                token=text[1:].split()[0]
                match=re.fullmatch(r'(?:seqsha256_)?([0-9a-fA-F]{64})',token)
                if match is None:raise ValueError('Target FASTA header must be bareSHA or seqsha256_SHA')
                header=match.group(1).lower();sequence=hashlib.sha256();counts+=1
            else:
                if header is None or re.search('[^A-Z]',text):raise ValueError('Target FASTA must be uppercase protein source sequences')
                sequence.update(text.encode())
    if not counts or sequence.hexdigest()!=header:raise ValueError('Invalid/empty target FASTA or final SHA mismatch')
    return dict(sha256=all_hash.hexdigest(),sequences=counts,header_sequence_SHA_checked=True)


def proc_snapshot():
    result={}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:
            stat=(path/'stat').read_text().rsplit(')',1)[1].split()
            result[int(path.name)]=dict(pid=int(path.name),ppid=int(stat[1]),start_ticks=stat[19],
                comm=(path/'comm').read_text().strip(),
                argv=[x.decode(errors='replace') for x in (path/'cmdline').read_bytes().split(b'\0') if x])
        except (FileNotFoundError,ProcessLookupError,PermissionError):pass
    return result


def descendants(snapshot,root):
    found={root};changed=True
    while changed:
        previous=len(found)
        found.update(pid for pid,v in snapshot.items() if v['ppid'] in found)
        changed=len(found)!=previous
    return [snapshot[pid] for pid in sorted(found) if pid in snapshot]


def run(a):
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    identity=process_identity()
    queries=read_queries(a.queries)
    if a.query_limit:queries=queries[:a.query_limit]
    if not queries:raise ValueError('No queries')
    owning=json.loads(a.validated_launch_receipt.read_text(encoding='utf-8'))
    if not a.mmseqs.name.startswith('NecTo'):raise ValueError('Only validated NecTo executable entry allowed')
    if not a.mmseqs.is_file():raise ValueError('NecTo mmseqs entry missing')
    if not 1<=a.threads<=64:raise ValueError('threads must be1..64')
    mapping={};fasta=out/'PPI_queries.fasta'
    with fasta.open('w',encoding='utf-8') as f:
        for i,q in enumerate(queries):
            key=f'NecToPPI_q{i:06d}';mapping[key]=q['query_id'];f.write('>'+key+'\n'+q['sequence']+'\n')
    dump(out/'query_id_map.json',mapping)
    raw=out/'raw_direct_alignments.tsv';tmp=out/'mmseqs_tmp'
    command=[str(a.mmseqs.resolve() if not a.mmseqs.is_symlink() else a.mmseqs),
        'easy-search',str(fasta),str(a.target_fasta.resolve()),str(raw),str(tmp),
        '--min-seq-id','0.3','-c','0.8','--cov-mode','0','--alignment-mode','3',
        '-s','7.5','-e','1e-3','--max-seqs','300','--threads',str(a.threads),
        '--split-memory-limit','64G','--format-output','query,target,fident,qcov,tcov,evalue']
    receipt=dict(schema='NecTo_PPI_direct_homolog_search_v1',state='planned',process=identity,
        command=command,queries_sha256=sha(a.queries),query_count=len(queries),query_fasta_sha256=sha(fasta),
        target_fasta=str(a.target_fasta.resolve()),target_scope=a.target_scope,
        mmseqs_entry=str(a.mmseqs),mmseqs_binary_sha256=sha(a.mmseqs),
        validated_launch_receipt=str(a.validated_launch_receipt),validated_launch_receipt_sha256=sha(a.validated_launch_receipt),
        method='Direct operational alignments, 30% identity/80% query&target coverage/E<=1e-3; max-seqs300 makes exposure estimates nonexhaustive',
        no_new_test=True,no_new_split=True,labels_read=False,model_work=False,training=False,
        pilot=bool(a.query_limit),scientific_role='Retrospective structural exposure only, never independent-test certificate',
        code_sha256=sha(__file__))
    dump(out/'receipt.json',receipt)
    if not a.execute:
        print(json.dumps(receipt,ensure_ascii=False),flush=True);return 2
    if os.name!='posix':raise RuntimeError('Scientific search execution requires Linux process identity audit')
    receipt['target_fasta_validation']=validate_fasta(a.target_fasta)
    receipt['state']='running';started=time.time();dump(out/'receipt.json',receipt)
    seen={};bad=[];own=None
    try:
        with (out/'mmseqs.log').open('wb') as log:
            # New session makes failure cleanup specific to this explicitly created job.
            own=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            while own.poll() is None:
                for p in descendants(proc_snapshot(),own.pid):
                    seen[(p['pid'],p['start_ticks'])]=p
                    if not p['comm'].startswith('NecTo') or not p['argv'] or not Path(p['argv'][0]).name.startswith('NecTo'):
                        bad.append(p)
                if bad:
                    raise RuntimeError('An owned mmseqs process failed NecTo comm/argv0 gate')
                time.sleep(.2)
            if own.returncode:raise RuntimeError('mmseqs exited '+str(own.returncode))
    except BaseException as exc:
        if own is not None and own.poll() is None:
            os.killpg(own.pid,signal.SIGTERM)
            try:own.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(own.pid,signal.SIGKILL);own.wait()
        receipt.update(state='failed',error=type(exc).__name__+': '+str(exc),bad_processes=bad,
            observed_processes=list(seen.values()),elapsed_seconds=time.time()-started)
        dump(out/'receipt.json',receipt);raise
    normalized=out/'direct_homolog_hits.tsv'
    with raw.open(encoding='utf-8') as f,normalized.open('w',encoding='utf-8',newline='') as g:
        writer=csv.writer(g,delimiter='\t',lineterminator='\n')
        writer.writerow(('query_id','target_sha256','identity','qcov','tcov','evalue'))
        for line in f:
            if not line.strip():continue
            fields=line.rstrip('\n').split('\t')
            if len(fields)!=6 or fields[0] not in mapping:raise ValueError('Unexpected raw alignment format or query ID')
            target=re.fullmatch(r'(?:seqsha256_)?([0-9a-fA-F]{64})',fields[1])
            if target is None:raise ValueError('Target alignment ID has no explicit sequence SHA')
            writer.writerow((mapping[fields[0]],target.group(1).lower(),*fields[2:]))
    hits,checks=read_alignments(normalized,{q['query_id']:q for q in queries})
    receipt.update(state='complete_pilot_query_subset' if a.query_limit else 'complete_direct_operational_search',
        observed_processes=list(seen.values()),process_identity_gate_passed=True,
        raw_sha256=sha(raw),normalized_tsv=str(normalized),normalized_sha256=sha(normalized),
        alignment_checks=checks,passing_unique_query_target_pairs=len(hits),elapsed_seconds=time.time()-started)
    dump(out/'receipt.json',receipt);print(json.dumps(receipt,ensure_ascii=False),flush=True)
    return 2 if a.query_limit else 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('queries','target-fasta','mmseqs','validated-launch-receipt','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--target-scope',required=True,help='Owning FASTA scope, never inferred from filename')
    p.add_argument('--threads',type=int,default=64)
    p.add_argument('--query-limit',type=int,default=0)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if a.query_limit<0:p.error('query-limit must be nonnegative')
    return run(a)


if __name__=='__main__':raise SystemExit(main())
