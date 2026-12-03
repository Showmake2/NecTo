#!/usr/bin/env python3
"""Stream frozen train/validation into an independent D1 protein projection.

All rows are physically read+SHA-validated; no new split or original asset writes.
Manifests retain raw locators under raw_record; downstream must use ProjectionDataset
and the pinned adapter, never treat these as frozen reader manifests directly.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from protein_adapter_v2 import (AdapterError, RawRecordLoader, adapt, load_reader,
    protein_nodes_and_eligible, qa_record, sha256_file, SCHEMA)
import numpy as np

EXPECTED = {
 'train': (1321006, '060445b99cd2d189a0451622e135797a44537ea7001618b1366597b574e7d04d'),
 'validation': (149234, '1b349c7237b51dcf5033f2c0dd9ea5f97f68064017b4538c7fabcfb6971ecdeb'),
}


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def identity():
    result = dict(pid=os.getpid(), argv=sys.argv)
    if os.name == 'posix':
        import ctypes
        if ctypes.CDLL(None).prctl(15, b'NecTo_D1project', 0, 0, 0) != 0:
            raise RuntimeError('Cannot set NecTo process comm')
        result.update(comm=Path('/proc/self/comm').read_text().strip(),
            start_ticks=Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19])
        cmdline = Path('/proc/self/cmdline').read_bytes().split(b'\0')
        result['actual_argv'] = [v.decode(errors='replace') for v in cmdline if v]
        if not Path(result['actual_argv'][0]).name.startswith('NecTo'):
            raise RuntimeError('Launch via actual executable/argv0 beginning NecTo')
    return result


def provenance_tokens(row):
    group = str(row.get('group_id') or '')
    parents = row.get('parent_ids')
    sequence = row.get('full_source_sequence_sha256s') or row.get('full_sequence_sha256s')
    if not group or not isinstance(parents, list) or not parents or not isinstance(sequence, list) or not sequence:
        raise AdapterError('Missing explicit group, parent_ids or full sequence SHA list')
    if row.get('full_source_sequence_scope_complete') is not True:
        raise AdapterError('Incomplete full-source sequence scope; cannot infer from cropped sequence')
    if any(not isinstance(x, str) or not x for x in parents):
        raise AdapterError('Invalid parent identity')
    if any(not isinstance(x, str) or len(x) != 64 or any(c not in '0123456789abcdef' for c in x.lower()) for x in sequence):
        raise AdapterError('Invalid full sequence SHA')
    return [('group', group)] + [('parent', x) for x in sorted(set(parents))] + [('sequence', x) for x in sorted(set(sequence))]


class ProjectionDataset:
    """Lazy one-record D1 loader; no metadata or raw record is an encoder input."""
    def __init__(self, reader, manifest_path):
        self.manifest_path = Path(manifest_path)
        self.reader = reader

    def read_row(self, row, target_nodes):
        if row.get('projection_schema') != SCHEMA or row.get('data_version') != 'D1':
            raise AdapterError('Not an adapter-v1 D1 manifest row')
        if row.get('adapter_sha256') != sha256_file(Path(__file__).with_name('protein_adapter_v2.py')):
            raise AdapterError('D1 adapter pin mismatch')
        loader = RawRecordLoader(self.reader, row['raw_manifest_path'])
        raw = loader.read(row['raw_record'])
        return adapt(raw, target_nodes)


def run(args):
    if args.qa_samples < 1000:
        raise ValueError('At least 1000 successful physically-read QA records per split required')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    process = identity()
    reader = load_reader(args.reader)
    db = sqlite3.connect(out / 'exact_overlap.sqlite')
    db.executescript('CREATE TABLE samples(sid TEXT PRIMARY KEY,split TEXT);'
        'CREATE TABLE tokens(kind TEXT,value TEXT,split TEXT,PRIMARY KEY(kind,value,split));'
        'CREATE INDEX tokens_lookup ON tokens(kind,value);')
    report = dict(schema='NecTo_D1_projection_receipt_v2_RF_atom14', data_version='D1',
        state='running', dataset_ready_for_training=False, process=process,
        reader_path=str(args.reader.resolve()), reader_sha256=sha256_file(args.reader),
        adapter_sha256=sha256_file(Path(__file__).with_name('protein_adapter_v2.py')),
        projection_code_sha256=sha256_file(__file__), original_splits_inherited=True,
        no_new_test=True, model_work=False, training=False, full_physical_reads=True,
        exact_overlap_only=True, homolog_overlap_audited=False,
        external_PPI_overlap_audited=False, assembly_role='unverified_not_inferred_from_chain_count',
        splits={})
    started = time.time()
    failed = 0
    with (out / 'failures.jsonl').open('w', encoding='utf-8') as failures, (out / 'excluded.jsonl').open('w', encoding='utf-8') as excluded:
        for split in ('train', 'validation'):
            manifest = getattr(args, split).resolve()
            loader = RawRecordLoader(reader, manifest)
            counts, sources = Counter(), Counter()
            physical_qa = 0
            digest = hashlib.sha256()
            dest = out / (split + '_protein_manifest.jsonl')
            with manifest.open('rb') as stream, dest.open('w', encoding='utf-8') as writer:
                for lineno, raw_line in enumerate(stream, 1):
                    if args.max_rows and counts['manifest_rows'] >= args.max_rows:
                        break
                    digest.update(raw_line)
                    if not raw_line.strip():
                        continue
                    counts['manifest_rows'] += 1
                    sid = '<unparsed>'
                    try:
                        row = json.loads(raw_line)
                        sid = str(row['sample_id'])
                        if row.get('split') != split:
                            raise AdapterError('Original split differs from named source manifest')
                        db.execute('INSERT INTO samples VALUES(?,?)', (sid, split))
                        tokens = provenance_tokens(row)
                        sample = loader.read(row)
                        counts['physical_records'] += 1
                        nodes, eligible, _ = protein_nodes_and_eligible(sample)
                        if not len(nodes) or not eligible.any():
                            counts['excluded_no_eligible_protein'] += 1
                            excluded.write(json.dumps(dict(split=split, line=lineno, sample_id=sid, reason='no_eligible_standard_AA_with_valid_backbone'))+'\n')
                            continue
                        projected = adapt(sample, np.empty(0, np.int64))
                        for key, value in projected['audit'].items():
                            counts[key] += value
                        sources[str(row['source'])] += 1
                        chains = len(np.unique(projected['inputs']['chain_idx'][projected['inputs']['node_mask']]))
                        counts['single_chain_views' if chains == 1 else 'multichain_views_not_verified_PPI'] += 1
                        if physical_qa < args.qa_samples:
                            qa_record(sample)
                            physical_qa += 1
                        db.executemany('INSERT OR IGNORE INTO tokens VALUES(?,?,?)', [(kind, value, split) for kind, value in tokens])
                        result = dict(projection_schema=SCHEMA, data_version='D1', sample_id=sid,
                            source=row['source'], split=split, group_id=row['group_id'],
                            parent_ids=row['parent_ids'], full_source_sequence_sha256s=[v for k,v in tokens if k=='sequence'],
                            adapter_sha256=report['adapter_sha256'], raw_manifest_path=str(manifest),
                            raw_manifest_line=lineno, raw_manifest_line_sha256=hashlib.sha256(raw_line).hexdigest(),
                            raw_record=row, projection_audit=projected['audit'],
                            protein_chain_count=chains, assembly_role='unverified')
                        writer.write(json.dumps(result, ensure_ascii=False, separators=(',', ':'))+'\n')
                        counts['written_views'] += 1
                    except Exception as exc:
                        failed += 1
                        counts['failed_records'] += 1
                        failures.write(json.dumps(dict(split=split, line=lineno, sample_id=sid,
                            error=type(exc).__name__+': '+str(exc)), ensure_ascii=False)+'\n')
                        failures.flush()
                    if counts['manifest_rows'] % 50 == 0:
                        db.commit()
                        writer.flush()
                        failures.flush()
                        excluded.flush()
                        report['splits'][split] = dict(counts=dict(counts), qa_records=physical_qa,
                            full_manifest_scanned=False, state='running')
                        dump(out / 'receipt.running.json', report)
                        print(json.dumps(dict(split=split, counts=dict(counts), qa=physical_qa, elapsed_s=round(time.time()-started, 1))), flush=True)
            db.commit()
            complete = not args.max_rows
            expected_count, expected_sha = EXPECTED[split]
            source_valid = complete and counts['manifest_rows']==expected_count and digest.hexdigest()==expected_sha
            report['splits'][split] = dict(counts=dict(counts), sources=dict(sources),
                qa_records=physical_qa, requested_qa_records=args.qa_samples,
                full_manifest_scanned=complete, manifest_sha256=digest.hexdigest(),
                expected_source_pins_pass=source_valid, output=str(dest),
                output_sha256=sha256_file(dest), output_bytes=dest.stat().st_size)
            dump(out / 'receipt.running.json', report)
    overlap = {}
    with (out / 'exact_overlap_examples.jsonl').open('w', encoding='utf-8') as details:
        for kind in ('group', 'parent', 'sequence'):
            query = 'SELECT value FROM tokens WHERE kind=? GROUP BY value HAVING COUNT(DISTINCT split)>1'
            count = 0
            for value, in db.execute(query, (kind,)):
                count += 1
                if count <= 10000:
                    details.write(json.dumps(dict(kind=kind, value=value))+'\n')
            overlap[kind] = count
    db.close()
    report.update(exact_overlap_counts=overlap, failures=failed, elapsed_seconds=time.time()-started)
    gates = dict(no_failures=failed==0, no_exact_cross_split_overlap=not any(overlap.values()),
        physically_QA_each_split_1000=all(s['qa_records']>=args.qa_samples for s in report['splits'].values()),
        complete_pinned_sources=all(s['expected_source_pins_pass'] for s in report['splits'].values()))
    report['gates'] = gates
    report['state'] = 'complete_D1_projection_internal_QA' if all(gates.values()) else ('pilot_partial' if args.max_rows else 'failed')
    # Projection QA alone cannot certify the full R0 (D0 pairing, external PPI,
    # optimization, model and numerical gates remain separate). Never write READY.
    report['dataset_ready_for_training'] = False
    report['remaining_gate'] = 'Owner must accept D1 data experiment and complete other R0/model/external-exposure gates; no D0 claim'
    dump(out / 'receipt.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if all(gates.values()) else (2 if args.max_rows and not failed else 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reader', type=Path, required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--validation', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--qa-samples', type=int, default=1000)
    p.add_argument('--max-rows', type=int, default=0, help='Pilot cap per split; output can never pass full gate')
    args = p.parse_args()
    if args.max_rows < 0:
        p.error('max-rows must be nonnegative')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
