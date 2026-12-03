#!/usr/bin/env python3
"""NecTo exposure audit v3: preserve old lineage scope, add completed union maps.

Exact sequence and PDB-parent matches are exposure evidence, never independent-test
proof. Optional homolog TSV must contain direct, normalized alignment statistics;
this script does not silently rerun mmseqs or interpret transitive groups as pairs.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import math
import socket
import sqlite3
import sys
import time

AA='ACDEFGHIKLMNPQRSTVWY'
DRAWS_SHA='517c5cc8a9568706ec2c6022b1485f6dc6886023f0fcae8317f1ac599ba1344e'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def pick(row,names,required=True):
    values=[row[k] for k in names if k in row and row[k] is not None]
    if not values:
        if required:raise ValueError('Missing explicit query field: '+repr(names))
        return None
    if any(v!=values[0] for v in values):raise ValueError('Conflicting query fields: '+repr(names))
    return values[0]


def pdb_parent(value):
    """Only explicit PDB formats, never substring-search sample/context names."""
    if isinstance(value,str):
        text=value.strip().lower()
        if text.startswith('['):
            try:return pdb_parent(json.loads(text))
            except (ValueError,TypeError):return None
        m=re.fullmatch(r'(?:pdb:)?([0-9][a-z0-9]{3})',text)
        return m.group(1) if m else None
    if isinstance(value,list) and len(value)==2 and str(value[0]).lower()=='pdb':
        return pdb_parent(value[1])
    if isinstance(value,dict) and str(value.get('namespace','')).lower()=='pdb':
        return pdb_parent(value.get('id'))
    return None


def context_parents_from_jobs(path):
    """Owning structure='stc:<PDB>_<chains>' grammar; never parse opaque ctx hash."""
    rows=json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(rows,list):raise ValueError('Expected owning all_job_index JSON list')
    mapping={};unknown=[]
    for row in rows:
        context=str(row['context']);structure=str(row.get('structure',''))
        match=re.fullmatch(r'stc:([0-9][A-Za-z0-9]{3})(?:_[A-Za-z0-9]+){2,}',structure)
        if match is None:
            unknown.append(dict(context=context,structure=structure));continue
        parent=match.group(1).lower()
        if context in mapping and mapping[context]!=parent:raise ValueError('Conflicting PDB structure mapping')
        mapping[context]=parent
    return mapping,unknown


def read_queries(path):
    result=[];seen=set();seen_chain=set()
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():continue
            row=json.loads(line)
            if any(k.lower() in ('label','labels','ddg','binding_ddg','affinity','experimental_ddg') for k in row):
                raise ValueError('Query sequence source must be label-free')
            context=str(pick(row,('context_id','reference_context','context')))
            chain=str(pick(row,('chain_id','chain')))
            partner=str(pick(row,('partner','partner_id'),False) or 'unresolved')
            sequence=''.join(str(pick(row,('sequence','seq'))).upper().split())
            if not sequence or re.search('[^A-Z]',sequence):raise ValueError('Invalid chain sequence')
            rawsha=hashlib.sha256(sequence.encode()).hexdigest()
            modelseq=''.join(a if a in AA else 'X' for a in sequence)
            modelsha=hashlib.sha256(modelseq.encode()).hexdigest()
            supplied=pick(row,('sequence_sha256','seqsha','seq_sha256'),False)
            if supplied is not None and supplied not in (rawsha,modelsha):
                raise ValueError('Supplied query sequence SHA matches neither raw nor model-normalized sequence')
            qid=str(pick(row,('query_id','chain_key'),False) or context+'|'+partner+'|'+chain)
            if qid in seen:raise ValueError('Duplicate query_id: '+qid)
            if (context,chain) in seen_chain:raise ValueError('Duplicate structural chain or conflicting partner assignment')
            seen.add(qid)
            seen_chain.add((context,chain))
            pdb=pick(row,('pdb_id','pdb'),False)
            parent=pdb_parent(pdb) if pdb is not None else None
            result.append(dict(query_id=qid,context_id=context,partner=partner,chain_id=chain,
                sequence=sequence,raw_seqsha=rawsha,model_seqsha=modelsha,pdb_parent=parent,
                sequence_scope=str(row.get('sequence_scope','unspecified_observed_structure_chain')),
                unknown_symbols=sum(a not in AA for a in sequence)))
    if not result:raise ValueError('No query sequences')
    return result


def read_alignments(path,queries):
    """Header TSV: query_id,target_sha256,identity,qcov,tcov,evalue (fractions)."""
    hits=[];counts=Counter()
    if path is None:return hits,dict(state='not_run_no_direct_alignment_input')
    with Path(path).open(encoding='utf-8') as f:
        reader=csv.DictReader(f,delimiter='\t')
        required={'query_id','target_sha256','identity','qcov','tcov','evalue'}
        if not required.issubset(reader.fieldnames or []):raise ValueError('Homolog TSV lacks normalized explicit columns')
        for row in reader:
            counts['alignment_rows']+=1
            if row['query_id'] not in queries:raise ValueError('Alignment query not in frozen PPI query manifest')
            identity,qcov,tcov,evalue=(float(row[k]) for k in ('identity','qcov','tcov','evalue'))
            if any(not math.isfinite(v) or not 0<=v<=1 for v in (identity,qcov,tcov)) or not math.isfinite(evalue) or evalue<0:raise ValueError('Alignment units must be fractions and finite nonnegative E')
            target=row['target_sha256'].lower()
            if not re.fullmatch('[0-9a-f]{64}',target):raise ValueError('Target must use explicit source sequence SHA')
            if identity>=.30 and qcov>=.80 and tcov>=.80 and evalue<=1e-3:
                hits.append((row['query_id'],target));counts['passing_direct_alignment_rows']+=1
    return sorted(set(hits)),dict(state='direct_operational_alignment_input',counts=dict(counts),
        sha256=sha(path),thresholds=dict(identity_min=.30,qcov_min=.80,tcov_min=.80,evalue_max=.001),
        scope='Operational heuristic; not exhaustive homology proof; no transitive group substitution')


def process_identity():
    info=dict(host=socket.gethostname(),pid=os.getpid(),argv=sys.argv)
    if os.name=='posix':
        import ctypes
        if ctypes.CDLL(None).prctl(15,b'NecTo_PPI_expos',0,0,0)!=0:raise RuntimeError('Cannot set NecTo comm')
        info.update(comm=Path('/proc/self/comm').read_text().strip(),
            start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
            actual_argv=[a.decode() for a in Path('/proc/self/cmdline').read_bytes().split(b'\0') if a])
        if not Path(info['actual_argv'][0]).name.startswith('NecTo'):raise RuntimeError('Actual argv0 must begin NecTo')
    return info


def validate_union_row(row,owner):
    if (row.get('full_source_sequence_scope_complete') is not True
        or row.get('full_source_sequence_scope_status')!='verified'
        or row.get('cropped_sequences_used_as_full_parent') is not False
        or row.get('parent_mapping_status')!='verified'
        or row.get('source_sequence_status')!='verified' or row.get('data_status')!='ready'):
        raise ValueError('Union ready row lacks completed full-parent mapping contract')
    for field in ('legacy_content_sha256','legacy_blob_sha256'):
        if not re.fullmatch('[0-9a-f]{64}',str(row.get(field,''))):raise ValueError('Missing exact legacy content/blob identity: '+field)
    refs=row.get('full_source_sequence_sha256s')
    if not isinstance(refs,list) or not refs or any(not re.fullmatch('[0-9a-f]{64}',str(x)) for x in refs):
        raise ValueError('Complete union row lacks a valid full-source sequence set')
    if type(row.get('legacy_index_id')) is not int or not row.get('sample_id'):
        raise ValueError('Union row lacks explicit original input id/sample_id')
    return sorted(set(refs))


def extend_complete_union(db,args,out,expected_lineage_sha):
    """Use already proven ready row mapping, never infer parent/author-chain joins."""
    receipt_path=args.d0_union_receipt
    if receipt_path is None:return dict(state='not_provided')
    owner=json.loads(receipt_path.read_text(encoding='utf-8'))
    owner_sha=sha(receipt_path)
    if (owner.get('schema')!='NecTo_legacy_completed_union_v2' or owner.get('state')!='complete'
        or owner.get('model_executed') is not False or owner.get('geometry_scope')!='observed_atom14'):
        raise ValueError('Only completed immutable legacy union producer is accepted')
    if expected_lineage_sha and owner['frozen_sources']['lineage_SQLite']['sha256']!=expected_lineage_sha:
        raise ValueError('Union producer does not use the same frozen original lineage source')
    # The published scope proof explicitly identifies this union receipt, not just a
    # filename. Probe only firstmatching legacy row; complete D1 body SHA is checked
    # later by the inherited full-manifest gate.
    published_proof=None
    with args.d1_train.open('rb') as stream:
        for line in stream:
            if not line.strip():continue
            row=json.loads(line);raw=row.get('raw_record',row)
            if raw.get('full_source_sequence_scope_evidence_kind')=='completed_legacy_full_parent_producer_union':
                published_proof=raw.get('full_source_sequence_scope_evidence_sha256');break
    if published_proof!=owner_sha:raise ValueError('Completed union receipt SHA differs from actual published legacy scope proof')
    # Verify small constituent receipt/summary pins; do not read or copy science packs.
    checked_pins=[]
    for item in owner.get('source_receipts',[]):
        pin=item['receipt'];path=Path(pin['path'])
        if sha(path)!=pin['sha256']:raise ValueError('Union constituent receipt SHA differs')
        if json.loads(path.read_text(encoding='utf-8')).get('state')!='complete':raise ValueError('Union constituent is incomplete')
        checked_pins.append(pin)
    for name in ('lineage_summary','overlay_summary'):
        pin=owner['frozen_sources'][name]
        if sha(pin['path'])!=pin['sha256']:raise ValueError('Completed union summary changed: '+name)
        checked_pins.append(pin)
    db.executescript('''CREATE TABLE union_views(input_id INTEGER PRIMARY KEY,sample_id TEXT UNIQUE,content_sha TEXT,blob_sha TEXT);
        CREATE TABLE union_fullsource_map(input_id INTEGER,seqsha TEXT,PRIMARY KEY(input_id,seqsha));
        CREATE INDEX union_fullsource_sha_lookup ON union_fullsource_map(seqsha);
        CREATE TABLE pool_identity AS SELECT id,sample_id,content_sha,blob_sha,split FROM pool.samples;
        CREATE UNIQUE INDEX pool_identity_sample_lookup ON pool_identity(sample_id);
        CREATE TABLE union_manifest_seen(sample_id TEXT PRIMARY KEY);''')
    source=owner['manifest'];manifest=Path(source['path']);digest=hashlib.sha256();counts=Counter();bytes_read=0
    before=manifest.stat()
    with manifest.open('rb') as stream,(out/'union_binding_failures.jsonl').open('w',encoding='utf-8') as failures:
        for line in stream:
            digest.update(line);bytes_read+=len(line)
            if not line.strip():continue
            counts['union_ready_rows']+=1
            row=json.loads(line);refs=validate_union_row(row,owner)
            db.execute('INSERT INTO union_manifest_seen VALUES(?)',(row['sample_id'],))
            frozen=db.execute('SELECT id,sample_id,content_sha,blob_sha,split FROM pool_identity WHERE sample_id=?',(row['sample_id'],)).fetchone()
            if frozen is None:
                counts['no_same_sample_in_D0_pool']+=1
                continue
            if frozen[4] not in ('train','monitor'):
                counts['outside_original_D0_train_monitor']+=1
                continue
            if frozen[0]!=row['legacy_index_id'] or frozen[2]!=row['legacy_content_sha256'] or frozen[3]!=row['legacy_blob_sha256']:
                counts['identity_binding_failed']+=1
                failures.write(json.dumps(dict(sample_id=row['sample_id'],input_id=frozen[0],
                    reason='Original sample/id/content/blob differs; no substitution or heuristic mapping'))+'\n')
                continue
            db.execute('INSERT INTO union_views VALUES(?,?,?,?)',(frozen[0],frozen[1],frozen[2],frozen[3]))
            db.executemany('INSERT INTO union_fullsource_map VALUES(?,?)',((frozen[0],s) for s in refs))
            counts['bound_complete_D0_views']+=1
            counts['bound_fullsource_associations']+=len(refs)
            if counts['union_ready_rows']%10000==0:
                db.commit();print(json.dumps(dict(stage='D0_union_scope',counts=dict(counts))),flush=True)
    after=manifest.stat()
    if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):raise ValueError('Frozen union ready manifest changed during audit')
    if digest.hexdigest()!=source['sha256'] or bytes_read!=source['bytes'] or counts['union_ready_rows']!=owner['manifest_records']:
        raise ValueError('Completed union full manifest SHA/bytes/row count mismatch')
    if counts['identity_binding_failed']:raise ValueError('Union to original D0 identity binding failed; inspect explicit ledger')
    db.executescript('''INSERT OR IGNORE INTO d0_matches
        SELECT q.query_id,m.input_id,replace(q.kind,'exact_sequence','exact_full_source_union')
        FROM query_seq q JOIN union_fullsource_map m ON m.seqsha=q.sha;
        INSERT OR IGNORE INTO d0_matches
        SELECT h.query_id,m.input_id,'direct_homolog_full_source_union'
        FROM d0_homolog_hits h JOIN union_fullsource_map m ON m.seqsha=h.sha;''')
    total=db.execute("SELECT count(*) FROM pool.samples WHERE split IN ('train','monitor')").fetchone()[0]
    old=db.execute('SELECT count(DISTINCT input_id) FROM d0_fullsource_map').fetchone()[0]
    new=db.execute('SELECT count(*) FROM union_views').fetchone()[0]
    combined=db.execute('SELECT count(*) FROM (SELECT DISTINCT input_id FROM d0_fullsource_map UNION SELECT input_id FROM union_views)').fetchone()[0]
    db.commit()
    return dict(state='complete_union_scope_extension',receipt_path=str(receipt_path),receipt_sha256=owner_sha,
        published_legacy_scope_proof_sha256=published_proof,manifest=source,
        counts=dict(counts),constituent_receipt_and_summary_pins_checked=checked_pins,
        pool_views=total,original_lineage_direct_complete_views=old,
        union_producer_complete_bound_views=new,combined_complete_views=combined,
        additional_views_over_original_lineage=combined-old,remaining_unknown_views=total-combined,
        original_lineage_scope_preserved=True,
        binding='sample_id plus legacy_content_sha256 plus legacy_blob_sha256 plus legacy_index_id; no new parent inference',
        limit='Only completed union ready records extend scope; original pending/unexported/missing mappings remain unknown')


def run(a):
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    process=process_identity();started=time.time()
    queries=read_queries(a.queries);qmap={q['query_id']:q for q in queries}
    baseline=json.loads(a.baseline_receipt.read_text(encoding='utf-8'))
    if baseline.get('query_sha256')!=sha(a.queries) or baseline.get('D0',{}).get('draws_sha256')!=DRAWS_SHA:
        raise ValueError('Baseline v2 query/draw source differs; preserve distinct audit rather than mix')
    if a.query_receipt:
        owning_queries=json.loads(a.query_receipt.read_text(encoding='utf-8'))
        if owning_queries.get('status')!='COMPLETE' or owning_queries.get('sequence_jsonl_sha256')!=sha(a.queries):
            raise ValueError('Owning PPI query sequence receipt/SHA not complete or differs')
        if owning_queries.get('chains')!=len(queries):raise ValueError('Query chain count differs from owning receipt')
    job_parent_unknown=[]
    if a.context_job_index:
        mapping,job_parent_unknown=context_parents_from_jobs(a.context_job_index)
        for q in queries:
            if q['context_id'] in mapping:q['pdb_parent']=mapping[q['context_id']]
    if a.context_pdb_map:
        mapping=json.loads(a.context_pdb_map.read_text(encoding='utf-8'))
        for q in queries:
            if q['context_id'] in mapping:
                pdb=pdb_parent(mapping[q['context_id']])
                if pdb is None:raise ValueError('Unsupported explicit context PDB mapping')
                if q['pdb_parent'] and q['pdb_parent']!=pdb:raise ValueError('PDB mapping conflict')
                q['pdb_parent']=pdb
    if len({q['context_id'] for q in queries})!=264 and not a.pilot:
        raise ValueError('Full source must contain all264contexts; pilot flag required otherwise')
    partners=defaultdict(set)
    for q in queries:partners[q['context_id']].add(q['partner'])
    if not a.pilot and any(v!={'A','B'} for v in partners.values()):raise ValueError('Every full PPI context requires explicit A/B partner chains')
    d0hits,d0alignment=read_alignments(a.d0_alignments,qmap)
    d1hits,d1alignment=read_alignments(a.d1_alignments,qmap)
    homology_binding=None
    if a.homology_receipt:
        homology_binding=json.loads(a.homology_receipt.read_text(encoding='utf-8'))
        if homology_binding.get('state')!='complete_direct_operational_search':raise ValueError('Full homolog audit requires complete nonpilot direct search')
        if homology_binding.get('queries_sha256')!=sha(a.queries) or homology_binding.get('query_count')!=len(queries):
            raise ValueError('Homolog search did not use this complete frozen PPI query source')
        for alignment in (a.d0_alignments,a.d1_alignments):
            if alignment is not None and sha(alignment)!=homology_binding.get('normalized_sha256'):
                raise ValueError('Direct alignment TSV differs from search owning receipt')
    db=sqlite3.connect(out/'exposure.sqlite',uri=True)
    db.execute('PRAGMA temp_store=MEMORY')
    db.execute('ATTACH DATABASE ? AS pool',(a.d0_pool.resolve().as_uri()+'?mode=ro&immutable=1',))
    db.executescript('''CREATE TABLE query(query_id TEXT PRIMARY KEY,context_id TEXT,partner TEXT,chain_id TEXT,raw_seqsha TEXT,model_seqsha TEXT,pdb_parent TEXT);
        CREATE TABLE query_seq(query_id TEXT,sha TEXT,kind TEXT,PRIMARY KEY(query_id,sha,kind));
        CREATE TABLE draw_frequency(input_id INTEGER PRIMARY KEY,n INTEGER);
        CREATE TABLE d0_matches(query_id TEXT,input_id INTEGER,kind TEXT,PRIMARY KEY(query_id,input_id,kind));
        CREATE TABLE d1_matches(query_id TEXT,sample_id TEXT,source TEXT,split TEXT,kind TEXT,PRIMARY KEY(query_id,sample_id,split,kind));''')
    for q in queries:
        db.execute('INSERT INTO query VALUES(?,?,?,?,?,?,?)',tuple(q[k] for k in ('query_id','context_id','partner','chain_id','raw_seqsha','model_seqsha','pdb_parent')))
        for key,kind in (('raw_seqsha','exact_sequence_raw'),('model_seqsha','exact_sequence_model_normalized')):
            db.execute('INSERT INTO query_seq VALUES(?,?,?)',(q['query_id'],q[key],kind))
    db.execute('''INSERT OR IGNORE INTO d0_matches
      SELECT q.query_id,c.input_id,q.kind FROM query_seq q JOIN pool.chains c ON q.sha=c.seqsha
      JOIN pool.samples s ON s.id=c.input_id WHERE s.split IN ('train','monitor')''')
    print(json.dumps(dict(stage='D0_frozen_chain_exact_complete',elapsed_s=round(time.time()-started,1))),flush=True)
    lineage_scope=dict(state='not_audited_no_owning_lineage_map')
    if a.d0_lineage:
        db.execute('ATTACH DATABASE ? AS lineage',(a.d0_lineage.resolve().as_uri()+'?mode=ro&immutable=1',))
        db.executescript('''CREATE TABLE lineage_bound_samples(input_id INTEGER PRIMARY KEY,sample_id TEXT);
          INSERT INTO lineage_bound_samples SELECT p.id,l.sample_id FROM pool.samples p
          JOIN lineage.samples l ON p.sample_id=l.sample_id AND p.content_sha=l.content_sha
          WHERE p.split IN ('train','monitor');
          CREATE TABLE d0_fullsource_map(input_id INTEGER,seqsha TEXT,sequence_scope TEXT,ref_id TEXT,
            PRIMARY KEY(input_id,seqsha,ref_id));
          INSERT OR IGNORE INTO d0_fullsource_map
            SELECT b.input_id,r.seqsha,r.sequence_scope,r.ref_id FROM lineage_bound_samples b
            JOIN lineage.refs r ON r.sample_id=b.sample_id WHERE r.full_scope_complete=1;
          INSERT OR IGNORE INTO d0_fullsource_map
            SELECT b.input_id,r.seqsha,r.sequence_scope,r.ref_id FROM lineage_bound_samples b
            JOIN lineage.aliases a ON a.representative=b.sample_id
            JOIN lineage.refs r ON r.sample_id=a.alias WHERE r.full_scope_complete=1;
          CREATE INDEX fullsource_sha_lookup ON d0_fullsource_map(seqsha);
          CREATE INDEX query_sha_lookup ON query_seq(sha);
          INSERT OR IGNORE INTO d0_matches
            SELECT q.query_id,m.input_id,replace(q.kind,'exact_sequence','exact_full_source_sequence')
            FROM query_seq q JOIN d0_fullsource_map m ON q.sha=m.seqsha;''')
        total=db.execute("SELECT count(*) FROM pool.samples WHERE split IN ('train','monitor')").fetchone()[0]
        bound=db.execute('SELECT count(*) FROM lineage_bound_samples').fetchone()[0]
        complete=db.execute('SELECT count(DISTINCT input_id) FROM d0_fullsource_map').fetchone()[0]
        mismatch=db.execute('''SELECT count(*) FROM pool.samples p JOIN lineage.samples l ON p.sample_id=l.sample_id
          WHERE p.split IN ('train','monitor') AND p.content_sha!=l.content_sha''').fetchone()[0]
        lineage_scope=dict(state='owning_sample_id_and_content_SHA_bound_complete_refs_only',
            path=str(a.d0_lineage),sha256=sha(a.d0_lineage),pool_views=total,
            bound_views=bound,views_with_complete_full_source_refs=complete,
            unknown_or_unmapped_views=total-complete,same_sample_id_content_mismatch_views=mismatch,
            sequence_scopes={r[0]:r[1] for r in db.execute('SELECT sequence_scope,count(*) FROM d0_fullsource_map GROUP BY sequence_scope')})
        if lineage_scope['sha256']!=baseline['D0']['owning_lineage_scope']['sha256']:
            raise ValueError('Original lineage source differs from preserved v2 baseline')
        print(json.dumps(dict(stage='D0_lineage_complete',bound_views=bound,complete_scope_views=complete,
            unknown_views=total-complete,elapsed_s=round(time.time()-started,1))),flush=True)
    pdb_queries=defaultdict(set)
    for q in queries:
        if q['pdb_parent']:pdb_queries[q['pdb_parent']].add(q['query_id'])
    parent_counts=Counter()
    for r in db.execute("SELECT p.input_id,p.parent FROM pool.parents p JOIN pool.samples s ON s.id=p.input_id WHERE s.split IN ('train','monitor')"):
        parent_counts['parent_rows_scanned']+=1
        canonical=pdb_parent(r[1])
        if canonical is None:continue
        parent_counts['recognized_PDB_parent_rows']+=1
        for qid in pdb_queries.get(canonical,()):
            db.execute('INSERT OR IGNORE INTO d0_matches VALUES(?,?,?)',(qid,r[0],'exact_PDB_parent'))
    # Homolog targets may be frozen input chain seqsha, or explicit full-source->input mapping.
    db.execute('CREATE TABLE d0_homolog_hits(query_id TEXT,sha TEXT,PRIMARY KEY(query_id,sha))')
    db.executemany('INSERT OR IGNORE INTO d0_homolog_hits VALUES(?,?)',d0hits)
    union_scope=extend_complete_union(db,a,out,lineage_scope.get('sha256'))
    db.execute('''INSERT OR IGNORE INTO d0_matches SELECT h.query_id,c.input_id,'direct_homolog_frozen_chain'
       FROM d0_homolog_hits h JOIN pool.chains c ON c.seqsha=h.sha JOIN pool.samples s ON s.id=c.input_id
       WHERE s.split IN ('train','monitor')''')
    if a.d0_lineage:
        db.execute('''INSERT OR IGNORE INTO d0_matches SELECT h.query_id,m.input_id,'direct_homolog_full_source'
            FROM d0_homolog_hits h JOIN d0_fullsource_map m ON m.seqsha=h.sha''')
    if a.d0_fullseq_map:
        with a.d0_fullseq_map.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip():continue
                row=json.loads(line);target=row['full_sequence_sha256'];input_id=int(row['input_id'])
                db.execute('''INSERT OR IGNORE INTO d0_matches SELECT h.query_id,?,'direct_homolog_full_source'
                    FROM d0_homolog_hits h JOIN pool.samples s ON s.id=?
                    WHERE h.sha=? AND s.split IN ('train','monitor')''',(input_id,input_id,target))
    import numpy as np
    if sha(a.draws)!=DRAWS_SHA:raise ValueError('Frozen D0 150k draw SHA mismatch')
    draws=np.load(a.draws,mmap_mode='r')
    if draws.shape!=(2400000,) or draws.dtype!=np.int64:raise ValueError('Frozen draw shape/dtype differs')
    ids,frequency=np.unique(draws,return_counts=True)
    db.executemany('INSERT INTO draw_frequency VALUES(?,?)',((int(i),int(n)) for i,n in zip(ids,frequency)))
    if db.execute("SELECT count(*) FROM draw_frequency f LEFT JOIN pool.samples s ON s.id=f.input_id WHERE s.id IS NULL OR s.split!='train'").fetchone()[0]:
        raise ValueError('Frozen draw ID absent from original train pool')
    db.commit()
    print(json.dumps(dict(stage='D0_parents_and_actual_draw_frequency_complete',unique_drawn_views=len(ids),elapsed_s=round(time.time()-started,1))),flush=True)
    seq_to_queries=defaultdict(set)
    for q in queries:
        seq_to_queries[q['raw_seqsha']].add((q['query_id'],'exact_full_source_sequence_raw'))
        seq_to_queries[q['model_seqsha']].add((q['query_id'],'exact_full_source_sequence_model_normalized'))
    for qid,target in d1hits:seq_to_queries[target].add((qid,'direct_homolog_full_source'))
    d1_stats={}
    for split,path in (('train',a.d1_train),('validation',a.d1_validation)):
        digest=hashlib.sha256();counts=Counter()
        with path.open('rb') as f:
            for line in f:
                digest.update(line)
                if not line.strip():continue
                if a.pilot and counts['manifest_rows']>=a.pilot:break
                row=json.loads(line);counts['manifest_rows']+=1
                raw=row.get('raw_record',row)
                if raw.get('split')!=split:raise ValueError('D1 original split mismatch')
                if a.d1_role=='protein_projection' and row.get('data_version')!='D1':raise ValueError('D1 projection role requires versioned projection rows')
                sample_id=str(raw['sample_id']);source=str(raw['source'])
                sequences=raw.get('full_source_sequence_sha256s') or raw.get('full_sequence_sha256s')
                if not isinstance(sequences,list):counts['missing_full_sequence_set']+=1;sequences=[]
                if raw.get('full_source_sequence_scope_complete') is not True:counts['incomplete_or_unknown_full_sequence_scope']+=1
                matches=set()
                for target in sequences:
                    if not re.fullmatch('[0-9a-fA-F]{64}',str(target)):raise ValueError('Malformed full source sequence SHA')
                    matches.update(seq_to_queries.get(str(target).lower(),()))
                parents=raw.get('parent_ids')
                if not isinstance(parents,list):counts['missing_parent_set']+=1;parents=[]
                for parent in parents:
                    canonical=pdb_parent(parent)
                    if canonical:
                        matches.update((qid,'exact_PDB_parent') for qid in pdb_queries.get(canonical,()))
                db.executemany('INSERT OR IGNORE INTO d1_matches VALUES(?,?,?,?,?)',
                    ((qid,sample_id,source,split,kind) for qid,kind in matches))
                if matches:counts['matched_views_any_evidence']+=1
                if counts['manifest_rows']%10000==0:
                    db.commit();print(json.dumps(dict(stage='D1',split=split,counts=dict(counts),elapsed_s=round(time.time()-started,1))),flush=True)
        db.commit();d1_stats[split]=dict(path=str(path),counts=dict(counts),sha256=digest.hexdigest(),full_scan=not bool(a.pilot))
    if not a.pilot:
        if a.d1_role=='published_joint_candidate_pool':
            expected=dict(train=(1321006,'060445b99cd2d189a0451622e135797a44537ea7001618b1366597b574e7d04d'),
                validation=(149234,'1b349c7237b51dcf5033f2c0dd9ea5f97f68064017b4538c7fabcfb6971ecdeb'))
            for split,item in d1_stats.items():
                if (item['counts']['manifest_rows'],item['sha256'])!=expected[split]:raise ValueError('D1 published manifest source pins differ')
        else:
            if a.d1_source_receipt is None:raise ValueError('Complete protein projection receipt required, not a running/partial file')
            owning=json.loads(a.d1_source_receipt.read_text(encoding='utf-8'))
            if owning.get('state')!='complete_D1_parallel_v2_internal_QA':raise ValueError('D1 protein projection is not complete')
            for split,item in d1_stats.items():
                source=owning['splits'][split]
                if item['sha256']!=source['output_sha256'] or item['counts']['manifest_rows']!=source['counts']['written_views']:
                    raise ValueError('D1 protein projection pin/count mismatch')
    # Distinct context/kind/input aggregation avoids counting the same draw once per chain.
    d0summary=[dict(context_id=r[0],kind=r[1],split=r[2],matched_structure_views=r[3],
        actually_drawn_unique_views=r[4],actual_draw_slot_exposures=r[5]) for r in db.execute('''
        SELECT x.context_id,x.kind,s.split,count(*),sum(CASE WHEN f.n IS NOT NULL THEN 1 ELSE 0 END),coalesce(sum(f.n),0)
        FROM (SELECT DISTINCT q.context_id,m.kind,m.input_id FROM d0_matches m JOIN query q ON q.query_id=m.query_id) x
        JOIN pool.samples s ON s.id=x.input_id LEFT JOIN draw_frequency f ON f.input_id=x.input_id
        GROUP BY x.context_id,x.kind,s.split''')]
    d1summary=[dict(context_id=r[0],kind=r[1],split=r[2],matched_structure_views=r[3]) for r in db.execute('''
        SELECT x.context_id,x.kind,x.split,count(*) FROM (SELECT DISTINCT q.context_id,m.kind,m.split,m.sample_id
        FROM d1_matches m JOIN query q ON q.query_id=m.query_id) x GROUP BY x.context_id,x.kind,x.split''')]
    overall_d0=[dict(split=r[0],matched_structure_views=r[1],actually_drawn_unique_views=r[2],actual_draw_slot_exposures=r[3])
        for r in db.execute('''SELECT s.split,count(*),sum(CASE WHEN f.n IS NOT NULL THEN 1 ELSE 0 END),coalesce(sum(f.n),0)
        FROM (SELECT DISTINCT input_id FROM d0_matches) m JOIN pool.samples s ON s.id=m.input_id
        LEFT JOIN draw_frequency f ON f.input_id=m.input_id GROUP BY s.split''')]
    overall_d1=[dict(split=r[0],matched_structure_views=r[1]) for r in db.execute('SELECT split,count(*) FROM (SELECT DISTINCT split,sample_id FROM d1_matches) GROUP BY split')]
    db.commit();db.close()
    for name,values in (('queries_normalized.jsonl',queries),('D0_context_exposure.jsonl',d0summary),('D1_context_exposure.jsonl',d1summary)):
        with (out/name).open('w',encoding='utf-8') as f:
            for row in values:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    current_pool_sha=sha(a.d0_pool)
    if current_pool_sha!=baseline['D0']['pool_sha256']:raise ValueError('Original D0 pool differs from preserved v2 baseline')
    report=dict(schema='NecTo_external_PPI_structure_exposure_v3_union_extension',state='pilot_partial' if a.pilot else 'complete_available_source_audit',
        process=process,query_sha256=sha(a.queries),query_chains=len(queries),contexts=len({q['context_id'] for q in queries}),
        queries_without_explicit_PDB_parent=sum(q['pdb_parent'] is None for q in queries),
        query_sequence_scopes=dict(Counter(q['sequence_scope'] for q in queries)),
        D0=dict(pool=str(a.d0_pool),pool_sha256=current_pool_sha,parent_parsing=dict(parent_counts),
            draws_sha256=DRAWS_SHA,draw_slots=2400000,unique_drawn_views=len(ids),overall_matched=overall_d0,
            homolog=d0alignment,owning_lineage_scope=lineage_scope,
            completed_union_scope_extension=union_scope,
            baseline_scope_receipt=str(a.baseline_receipt),baseline_scope_receipt_sha256=sha(a.baseline_receipt),
            preserved_baseline_lineage_scope=baseline['D0']['owning_lineage_scope'],
            full_source_map=str(a.d0_fullseq_map) if a.d0_fullseq_map else None,
            full_source_map_sha256=sha(a.d0_fullseq_map) if a.d0_fullseq_map else None),
        D1=dict(role=a.d1_role,manifests=d1_stats,overall_matched=overall_d1,homolog=d1alignment,
            actual_training_draw_exposures=None,draw_status='No D1 training draw supplied; pool membership is not actual sampling'),
        scientific_scope='Retrospective development PPI structural exposure audit only; no independent-test or unseen-family claim',
        no_new_test=True,no_new_split=True,labels_read=False,model_work=False,training=False,
        context_job_index_sha256=sha(a.context_job_index) if a.context_job_index else None,
        unknown_structure_grammar=job_parent_unknown,
        code_sha256=sha(__file__),elapsed_seconds=time.time()-started,
        query_owning_receipt_sha256=sha(a.query_receipt) if a.query_receipt else None,
        homolog_owning_receipt_sha256=sha(a.homology_receipt) if a.homology_receipt else None,
        homolog_search_target_scope=homology_binding.get('target_scope') if homology_binding else 'not_bound',
        limitations=['No-match is not proof of absent exposure or absent homology.',
          'Draw counts count matched source-view slots; crop/mask visibility is recorded separately.',
          'D0 exact-chain matches refer to the frozen input construct/crop.',
          'D0 homolog coverage includes mapped full-source refs in the searched FASTA; other refs are marked unknown.',
          'D1 full-source SHA sets describe source construct chains, including chains beyond the observed crop.',
          'PDB-parent matches identify shared structure sources.',
          'Direct homolog evidence retains tool, FASTA and threshold provenance.'])
    (out/'receipt.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    text='# PPI training-exposure audit v3: lineage and completed-union scopes\n\n'
    text+=f"State: {report['state']}. Contexts: {report['contexts']}; query chains: {report['query_chains']}.\n\n"
    text+='D0 source-view matches and original 150k draw counts are deduplicated by context.\n\n'
    text+='D0 totals: `'+json.dumps(overall_d0,ensure_ascii=False)+'`.\n\n'
    text+='Retained v2 lineage scope: `'+json.dumps(baseline['D0']['owning_lineage_scope'],ensure_ascii=False)+'`.\n\n'
    text+='Completed-union scope extension: `'+json.dumps(union_scope,ensure_ascii=False)+'`. Added evidence layer; the v2 receipt is retained.\n\n'
    text+='D1 totals: `'+json.dumps(overall_d1,ensure_ascii=False)+'`; role: `'+a.d1_role+'` (pool membership).\n\n'
    text+='homologState: D0 `'+d0alignment['state']+'`; D1 `'+d1alignment['state']+'`. Direct alignments are reported separately from exact matches.\n\n'
    text+='Scope notes:\n\n'+'\n'.join('- '+s for s in report['limitations'])+'\n'
    (out/'report.md').write_text(text,encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)
    return 2 if a.pilot else 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('queries','d0-pool','draws','d1-train','d1-validation','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--d1-role',choices=('published_joint_candidate_pool','protein_projection'),required=True)
    p.add_argument('--d0-alignments',type=Path)
    p.add_argument('--d1-alignments',type=Path)
    p.add_argument('--d0-fullseq-map',type=Path)
    p.add_argument('--d0-lineage',type=Path)
    p.add_argument('--context-job-index',type=Path)
    p.add_argument('--context-pdb-map',type=Path,help='Explicit JSON mapping context_id to typed PDB parent; no label fields')
    p.add_argument('--d1-source-receipt',type=Path)
    p.add_argument('--query-receipt',type=Path)
    p.add_argument('--homology-receipt',type=Path)
    p.add_argument('--d0-union-receipt',type=Path,required=True)
    p.add_argument('--baseline-receipt',type=Path,required=True)
    p.add_argument('--pilot',type=int,default=0,help='Cap D1 rows per split; query context count may be partial')
    a=p.parse_args()
    if a.pilot<0:p.error('pilot must be nonnegative')
    return run(a)


if __name__=='__main__':raise SystemExit(main())
