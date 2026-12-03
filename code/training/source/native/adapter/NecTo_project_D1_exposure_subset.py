#!/usr/bin/env python3
"""NecTo read-only candidate exposure -> accepted D1 protein projection subset.

Streams SHA-pinned accepted projection metadata once, not a new raw-data audit.
No D0 audit, raw physical records, labels, model scores or training draws are read.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
from NecTo_audit_PPI_exposure import process_identity

EXPECTED = {
    'train': (1321006, '060445b99cd2d189a0451622e135797a44537ea7001618b1366597b574e7d04d'),
    'validation': (149234, '1b349c7237b51dcf5033f2c0dd9ea5f97f68064017b4538c7fabcfb6971ecdeb'),
}
GATES = frozenset(('no_failures','no_exact_overlap','physical_QA_each_split1000',
    'serial_bitwise_comparison_each_split','all_spawn_workers_have_NecTo_identity','complete_pinned_sources'))
REASON = 'no_eligible_standard_AA_with_valid_backbone'
KINDS = frozenset(('exact_full_source_sequence_raw','exact_full_source_sequence_model_normalized',
    'exact_PDB_parent','direct_homolog_full_source'))


def pin(path):
    path = Path(path).resolve()
    h = hashlib.sha256()
    before = path.stat()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024**2), b''):
            h.update(chunk)
    after = path.stat()
    if (before.st_size,before.st_mtime_ns) != (after.st_size,after.st_mtime_ns):
        raise ValueError('Source changed while hashing: '+str(path))
    return dict(path=str(path),sha256=h.hexdigest(),bytes=after.st_size,mtime_ns=after.st_mtime_ns)


def number(value, name):
    if type(value) is not int or value < 0:
        raise ValueError('Nonnegative integer required: '+name)
    return value


def validate_receipts(base, projection, expected=EXPECTED):
    if base.get('schema') != 'NecTo_external_PPI_structure_exposure_v3_union_extension' or base.get('state') != 'complete_available_source_audit':
        raise ValueError('Complete owning union-v3 exposure receipt required')
    if base.get('labels_read') is not False or base.get('model_work') is not False or base.get('training') is not False:
        raise ValueError('Base exposure scope is not label/model/training free')
    if base['D1'].get('role') != 'published_joint_candidate_pool' or base['D1'].get('actual_training_draw_exposures') is not None:
        raise ValueError('Base D1 must be candidate membership, not training draws')
    if projection.get('schema') != 'NecTo_D1_parallel_v2_receipt' or projection.get('state') != 'complete_D1_parallel_v2_internal_QA':
        raise ValueError('Complete parallel-v2 protein projection required')
    if projection.get('adapter_schema') != 'NecTo_protein_adapter_v2_RF_atom14' or projection.get('data_version') != 'D1':
        raise ValueError('Unsupported D1 projection adapter/version')
    if projection.get('failures') != 0 or type(projection.get('failures')) is not int:
        raise ValueError('Projection has failures')
    if set(projection.get('gates',{})) != GATES or any(v is not True for v in projection['gates'].values()):
        raise ValueError('All six full projection gates must pass')
    if any(projection.get(k) is not True for k in ('original_split_inherited','no_new_test','no_repack','full_physical_reads')):
        raise ValueError('Owning projection does not certify unchanged full source/split')
    if projection.get('model_work') is not False or projection.get('training') is not False:
        raise ValueError('Projection is not a pure data operation')
    if set(base['D1']['manifests']) != set(expected) or set(projection['splits']) != set(expected):
        raise ValueError('Exactly original train/validation splits required')
    counts = {}
    for split,(original,source_sha) in expected.items():
        b,p = base['D1']['manifests'][split], projection['splits'][split]
        c = p['counts']
        if b.get('full_scan') is not True or p.get('full_manifest_scanned') is not True or p.get('expected_source_pins_pass') is not True:
            raise ValueError('Partial source scan cannot establish subset')
        if b['sha256'] != source_sha or p['manifest_sha256'] != source_sha:
            raise ValueError('Candidate/projection source manifest SHA mismatch')
        if b['counts']['manifest_rows'] != original or c['manifest_rows'] != original or c['physical_records'] != original:
            raise ValueError('Original candidate/physical count mismatch')
        excluded = number(c.get('excluded_no_eligible_protein',0),'excluded')
        accepted = number(c['written_views'],'written_views')
        if accepted != original-excluded or c.get('failed_records',0) != 0 or c.get('serial_comparison_failed',0) != 0:
            raise ValueError('Accepted must equal original minus noeligible exclusions only')
        if sum(number(v,'source accepted count') for v in p['sources'].values()) != accepted:
            raise ValueError('Accepted source totals differ')
        if not isinstance(p.get('output_sha256'),str) or len(p['output_sha256']) != 64 or number(p['output_bytes'],'output bytes') == 0:
            raise ValueError('Owning accepted output pin missing')
        counts[split] = dict(candidate_views=original,excluded_views=excluded,accepted_views=accepted,
            candidate_manifest_sha256=source_sha,accepted_manifest_sha256=p['output_sha256'],accepted_manifest_bytes=p['output_bytes'])
    return counts


def read_exclusions(path, counts):
    records=[];positions=set();identities=set();seen=Counter()
    with Path(path).open(encoding='utf-8') as f:
        for text in f:
            if not text.strip():
                raise ValueError('Blank excluded record is not allowed')
            row=json.loads(text)
            if set(row) != {'split','line','sample_id','reason'}:
                raise ValueError('Excluded record schema differs')
            split,line,sid = row['split'],row['line'],row['sample_id']
            if split not in counts or type(line) is not int or not 1<=line<=counts[split]['candidate_views']:
                raise ValueError('Excluded split/line is invalid')
            if not isinstance(sid,str) or not sid or row['reason'] != REASON:
                raise ValueError('Only explicit noeligible sample IDs may be excluded')
            if (split,line) in positions or sid in identities:
                raise ValueError('Duplicate excluded position or sample ID')
            positions.add((split,line));identities.add(sid);seen[split]+=1;records.append(row)
    if any(seen[s] != c['excluded_views'] for s,c in counts.items()):
        raise ValueError('Excluded rows differ from owning projection counts')
    return records


def attach_readonly(db, alias, path):
    # Alias is a fixed internal literal, never interpolated user SQL.
    db.execute('ATTACH DATABASE ? AS '+alias,(Path(path).resolve().as_uri()+'?mode=ro&immutable=1',))


def matched_ids(exposure_path):
    with sqlite3.connect(Path(exposure_path).resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as db:
        return {(s,i) for s,i in db.execute('SELECT DISTINCT split,sample_id FROM d1_matches')}


def scan_projection(path, split, owning, base_manifest, exclusions, candidates):
    """One streaming SHA/count pass; retain only the ~40k baseline matched IDs."""
    path=Path(path).resolve();before=path.stat();h=hashlib.sha256()
    excluded={r['sample_id'] for r in exclusions if r['split']==split}
    excluded_lines={r['line'] for r in exclusions if r['split']==split}
    found=set();missing=set();last=rows=0
    original=owning['counts']['manifest_rows']
    with path.open('rb') as f:
        for text in f:
            h.update(text)
            if not text.strip():raise ValueError('Blank accepted projection line')
            row=json.loads(text);raw=row['raw_record']
            sid=row.get('sample_id');line=row.get('raw_manifest_line')
            if not isinstance(sid,str) or not sid or sid!=raw.get('sample_id') or row.get('split')!=split or raw.get('split')!=split:
                raise ValueError('Accepted projection top/raw sample or split mismatch')
            if row.get('projection_schema')!='NecTo_protein_adapter_v2_RF_atom14' or row.get('data_version')!='D1':
                raise ValueError('Accepted projection schema/version mismatch')
            if row.get('source')!=raw.get('source') or row.get('raw_manifest_path')!=base_manifest['path']:
                raise ValueError('Accepted projection source locator mismatch')
            if type(line) is not int or not last<line<=original:
                raise ValueError('Accepted raw manifest lines must be unique and preserve source order')
            # At most the small excluded set may occur in gaps, never materialize
            # all 1.47M accepted identities or reread original source manifests.
            if line-last-1>len(excluded_lines):raise ValueError('Accepted locator gap exceeds exclusions')
            missing.update(range(last+1,line));last=line;rows+=1
            if sid in excluded:raise ValueError('Excluded sample is present in accepted projection')
            key=(split,sid)
            if key in candidates:
                if key in found:raise ValueError('Duplicate matched sample in accepted projection')
                found.add(key)
    if original-last>len(excluded_lines):raise ValueError('Accepted trailing gap exceeds exclusions')
    missing.update(range(last+1,original+1))
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError('Accepted projection changed during streaming')
    if h.hexdigest()!=owning['output_sha256'] or after.st_size!=owning['output_bytes'] or rows!=owning['counts']['written_views']:
        raise ValueError('Accepted projection output SHA/bytes/count differs from owning receipt')
    if missing!=excluded_lines:raise ValueError('Accepted missing source lines differ from explicit excluded lines')
    return found,dict(path=str(path),sha256=h.hexdigest(),bytes=after.st_size,mtime_ns=after.st_mtime_ns,
        streamed_views=rows,matched_sample_ids_found=len(found),excluded_lines_absent=len(missing))


def difference(exposure_path, samples_path, exclusions, counts, base, accepted_matched):
    """Only temp/in-memory writes; both existing databases are immutable read-only."""
    with sqlite3.connect(':memory:',uri=True) as db:
        attach_readonly(db,'base',exposure_path);attach_readonly(db,'projection',samples_path)
        db.execute('CREATE TEMP TABLE excluded(split TEXT,sample_id TEXT PRIMARY KEY,source_line INTEGER,UNIQUE(split,source_line))')
        db.executemany('INSERT INTO excluded VALUES(?,?,?)',((r['split'],r['sample_id'],r['line']) for r in exclusions))
        db.execute('CREATE TEMP TABLE accepted_matched(split TEXT,sample_id TEXT,PRIMARY KEY(split,sample_id))')
        db.executemany('INSERT INTO accepted_matched VALUES(?,?)',sorted(accepted_matched))
        actual = dict(db.execute('SELECT split,count(*) FROM projection.samples GROUP BY split'))
        if actual != {s:c['candidate_views'] for s,c in counts.items()}:
            raise ValueError('Projection samples DB must contain original candidates, not only accepted views')
        if db.execute('SELECT count(*) FROM projection.samples WHERE sid IS NULL OR sid="" OR split IS NULL').fetchone()[0] or db.execute('SELECT count(*)-count(DISTINCT sid) FROM projection.samples').fetchone()[0]:
            raise ValueError('Projection samples identities are not unique/nonempty')
        if db.execute('SELECT count(*) FROM excluded e LEFT JOIN projection.samples s ON s.sid=e.sample_id AND s.split=e.split WHERE s.sid IS NULL').fetchone()[0]:
            raise ValueError('Excluded sample/split absent from full projection samples')
        if db.execute('SELECT count(*) FROM base.d1_matches m LEFT JOIN projection.samples s ON s.sid=m.sample_id AND s.split=m.split WHERE s.sid IS NULL').fetchone()[0]:
            raise ValueError('Base D1 match absent from original projection sample universe')
        if db.execute('SELECT count(*) FROM base.d1_matches m LEFT JOIN base.query q ON q.query_id=m.query_id WHERE q.query_id IS NULL').fetchone()[0]:
            raise ValueError('Base D1 match has unknown query')
        if db.execute('SELECT count(*) FROM (SELECT query_id,sample_id,split,kind,count(*) n FROM base.d1_matches GROUP BY query_id,sample_id,split,kind HAVING n>1)').fetchone()[0]:
            raise ValueError('Duplicate base D1 match')
        kinds={r[0] for r in db.execute('SELECT DISTINCT kind FROM base.d1_matches')}
        if not kinds<=KINDS:
            raise ValueError('Unrecognized D1 exposure evidence kind')
        query_counts=db.execute('SELECT count(*),count(DISTINCT query_id),count(DISTINCT context_id) FROM base.query').fetchone()
        if query_counts != (base['query_chains'],base['query_chains'],base['contexts']):
            raise ValueError('Base query counts differ from owning receipt')
        candidate=dict(db.execute('SELECT split,count(*) FROM (SELECT DISTINCT split,sample_id FROM base.d1_matches) GROUP BY split'))
        expected={r['split']:r['matched_structure_views'] for r in base['D1']['overall_matched']}
        if candidate != expected or any(candidate.get(s,0)!=base['D1']['manifests'][s]['counts'].get('matched_views_any_evidence',0) for s in counts):
            raise ValueError('Base match totals differ from owning exposure receipt')
        if db.execute('SELECT count(*) FROM accepted_matched a LEFT JOIN base.d1_matches m ON m.split=a.split AND m.sample_id=a.sample_id WHERE m.sample_id IS NULL').fetchone()[0]:
            raise ValueError('Accepted match ID not present in base matches')
        if db.execute('SELECT count(*) FROM accepted_matched a JOIN excluded e ON e.split=a.split AND e.sample_id=a.sample_id').fetchone()[0]:
            raise ValueError('Accepted/excluded matched identities overlap')
        # Actual accepted IDs came from historical-SHA-bound projection outputs.
        # Every unmatched base ID must be explicitly noeligible, not silently lost.
        if db.execute('SELECT count(*) FROM (SELECT DISTINCT split,sample_id FROM base.d1_matches) m LEFT JOIN accepted_matched a ON a.split=m.split AND a.sample_id=m.sample_id LEFT JOIN excluded e ON e.split=m.split AND e.sample_id=m.sample_id WHERE a.sample_id IS NULL AND e.sample_id IS NULL').fetchone()[0]:
            raise ValueError('Base matched ID absent from both accepted projection and exclusions')
        # A sample may match several queries/chains: reduce only after this join.
        db.execute('CREATE TEMP VIEW accepted_matches AS SELECT m.* FROM base.d1_matches m JOIN accepted_matched a ON a.sample_id=m.sample_id AND a.split=m.split')
        def per_context(table):
            return [dict(context_id=c,kind=k,split=s,matched_structure_views=n) for c,k,s,n in db.execute('SELECT context_id,kind,split,count(*) FROM (SELECT DISTINCT q.context_id,m.kind,m.split,m.sample_id FROM '+table+' m JOIN base.query q ON q.query_id=m.query_id) GROUP BY context_id,kind,split ORDER BY context_id,kind,split')]
        accepted=per_context('accepted_matches');original=per_context('base.d1_matches')
        dropped=Counter()
        for row in original:dropped[row['context_id'],row['kind'],row['split']]+=row['matched_structure_views']
        for row in accepted:dropped[row['context_id'],row['kind'],row['split']]-=row['matched_structure_views']
        removed=[dict(context_id=c,kind=k,split=s,matched_structure_views=n) for (c,k,s),n in sorted(dropped.items()) if n]
        overall=dict(db.execute('SELECT split,count(*) FROM (SELECT DISTINCT split,sample_id FROM accepted_matches) GROUP BY split'))
        summary=[dict(split=s,**counts[s],candidate_matched_views=candidate.get(s,0),accepted_matched_views=overall.get(s,0),excluded_matched_views=candidate.get(s,0)-overall.get(s,0)) for s in sorted(counts)]
        return dict(context_exposure=accepted,removed_context_exposure=removed,summary=summary,
            query_chains=query_counts[0],contexts=query_counts[2])


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def run(args):
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    process=process_identity()
    paths=dict(exposure_db=args.exposure_db,exposure_receipt=args.exposure_receipt,
        projection_receipt=args.projection_receipt,excluded=args.excluded,
        projection_samples_db=args.projection_samples_db or args.projection_receipt.parent/'exact_overlap.sqlite')
    pins={k:pin(p) for k,p in paths.items()}
    for name in ('exposure_db','exposure_receipt','projection_receipt','excluded','projection_samples_db'):
        expected=getattr(args,name+'_sha256',None)
        if expected is not None and expected != pins[name]['sha256']:
            raise ValueError('Explicit frozen SHA mismatch: '+name)
    base=json.loads(paths['exposure_receipt'].read_text(encoding='utf-8'))
    projection=json.loads(paths['projection_receipt'].read_text(encoding='utf-8'))
    counts=validate_receipts(base,projection)
    if base.get('contexts')!=264 or base.get('query_chains')!=691:
        raise ValueError('Full frozen 264-context/691-query source required')
    exclusions=read_exclusions(paths['excluded'],counts)
    candidates=matched_ids(paths['exposure_db']);accepted=set()
    for split in counts:
        path=getattr(args,'projection_'+split,None) or Path(projection['splits'][split]['output'])
        found,witness=scan_projection(path,split,projection['splits'][split],base['D1']['manifests'][split],exclusions,candidates)
        accepted.update(found);pins['accepted_projection_'+split]=witness
    result=difference(paths['exposure_db'],paths['projection_samples_db'],exclusions,counts,base,accepted)
    for name,p in paths.items():
        stat=Path(p).stat()
        if (stat.st_size,stat.st_mtime_ns)!=(pins[name]['bytes'],pins[name]['mtime_ns']):
            raise ValueError('Frozen input changed during read-only subset derivation: '+name)
    for name,key in (('D1_protein_projection_context_exposure.jsonl','context_exposure'),('D1_excluded_context_exposure.jsonl','removed_context_exposure')):
        with (out/name).open('w',encoding='utf-8') as f:
            for row in result[key]:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    write_json(out/'summary.json',dict(schema='NecTo_D1_projection_exposure_summary_v1',splits=result['summary']))
    report=dict(schema='NecTo_D1_projection_exposure_subset_v1',state='complete_owning_projection_difference',
        role='protein_projection',process=process,source_inputs=pins,code_sha256=pin(__file__)['sha256'],
        contexts=result['contexts'],query_chains=result['query_chains'],splits=result['summary'],
        excluded_reason=REASON,excluded_records=len(exclusions),accepted_identity='original candidate universe minus explicit noeligible IDs; original split retained',
        proof='Single complete SHA/bytes/count-bound scan of both owning accepted projection manifests; base D1 matches joined to actual accepted (split,sample_id), with excluded count/locator/absence cross-checks',
        accepted_projection_metadata_streamed=True,no_original_candidate_manifest_rescan=True,raw_physical_records_read=0,base_D0_reaudited=False,base_assets_modified=False,
        labels_read=False,model_work=False,training=False,actual_training_draw_exposures=None,
        no_new_test=True,no_new_split=True,independent_test_claim=False,
        inherited_query_sha256=base['query_sha256'],inherited_homolog=base['D1']['homolog'],
        limitations=['Pure accepted-pool membership, not evidence of actual D1 training sampling.',
            'Owning projection receipt did not historically pin excluded.jsonl or samples SQLite bytes; source_inputs freezes their supplied current bytes.',
            'Original candidate source line/sample association remains inherited from the owning producer; accepted outputs are independently streamed against their historical receipt SHA.',
            'No-match does not prove absent exposure or absent homology; source-level matches do not prove matching residues occurred in a visible crop or target mask.',
            'All baseline exact/PDB/direct-homolog scopes and limitations remain; no D0 recomputation or transitive-homology interpretation.'])
    report['outputs']={p.name:pin(p) for p in out.iterdir() if p.is_file()}
    write_json(out/'receipt.json',report)
    print(json.dumps(dict(state=report['state'],splits=report['splits'],excluded_records=len(exclusions)),ensure_ascii=False),flush=True)
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('exposure-db','exposure-receipt','projection-receipt','excluded','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--projection-samples-db',type=Path)
    for split in EXPECTED:parser.add_argument('--projection-'+split,type=Path,help='Default: owning receipt output path; bytes must match its historical SHA')
    for name in ('exposure-db','exposure-receipt','projection-receipt','excluded','projection-samples-db'):
        parser.add_argument('--'+name+'-sha256')
    return run(parser.parse_args())


if __name__=='__main__':
    raise SystemExit(main())
