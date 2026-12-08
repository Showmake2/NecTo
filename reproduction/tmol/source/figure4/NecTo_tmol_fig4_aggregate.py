"""Validate the exact full cohort before publishing TMol and NecTo summaries.

This script only reads completed scalar outputs, metadata and the small frozen
NecTo reference arrays. It never loads a TMol pose or runs a scoring model.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd


CLASSES = ['sc_sc_hbond', 'salt_bridge', 'sc_bb_hbond', 'nonpolar', 't_pi_pi', 'cation_pi']
SCOPES = ['sidechain_only', 'full_residue']
STRATA = ['observed_complete_target_and_partner', 'modeled_contact']
EXPECTED = dict(zip(CLASSES, [201, 521, 2805, 9223, 126, 30]))
TERMS = ['fa_ljatr', 'fa_ljrep', 'fa_lk', 'fa_elec', 'hbond',
         'lk_ball_iso', 'lk_ball', 'lk_bridge', 'lk_bridge_uncpl']
FROZEN_COMMIT = '17d2bc28066834bb970ab4fa1c74981e07d74445'
IDENTITY = ['class_id', 'contact_id', 'native_query', 'pdb', 'chain', 'target',
            'partner', 'partner_atoms', 'cluster_id', 'partner_mask']
REQUIRED_SCORE_ID = ['contact_index', 'class_id', 'contact_id', 'native_query', 'pdb', 'partner_mask']
STRATUM_FIELDS = ['modeled_contact', 'source_geometry_stratum', 'target_source_missing_heavy',
                  'partner_source_missing_heavy', 'full_target_has_generated_OXT', 'partner_has_generated_OXT']
META_CONTACT_FIELDS = ['pose', 'status', 'target_block', 'partner_block',
                       'visible_partner_atom_names', 'visible_partner_atoms', 'key_atom_names', 'key_atoms',
                       'partner_mask'] + STRATUM_FIELDS


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False, float_precision='round_trip',
                       dtype={'pdb': str, 'cluster_id': str, 'chain': str})


def finite(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)) and math.isfinite(float(value))


def close(a, b, atol=1e-10, rtol=1e-12):
    return finite(a) and finite(b) and abs(float(a)-float(b)) <= atol+rtol*abs(float(b))


def input_file(root, contract, key, default):
    path = root/'inputs'/default
    record = contract['outputs'][key]
    need(sha(path) == record['sha256'], f'Frozen input SHA256 differs: {key}')
    return path


def identity_hash(frame):
    serial = '\n'.join(json.dumps(row, ensure_ascii=False, separators=(',', ':'))
                       for row in frame[IDENTITY].itertuples(index=False, name=None))+'\n'
    return hashlib.sha256(serial.encode('utf-8')).hexdigest()


def load_inputs(root):
    contract = read_json(root/'inputs/contract.json')
    names = {'contacts': 'contacts.csv', 'structures': 'structures.csv', 'counts': 'counts.csv',
             'atom_slot_names': 'atom_slot_names.json', 'necto_reference': 'necto_reference.csv',
             'necto_sixclass_summary': 'necto_sixclass_summary.csv'}
    paths = {key: input_file(root, contract, key, name) for key, name in names.items()}
    roster = read_csv(paths['contacts'])
    need(len(roster) == 12906 and all(roster[c].is_unique for c in ('contact_index', 'native_query', 'contact_id')),
         'Frozen contact identities are not 12906 unique rows')
    need(set(roster.contact_index) == set(range(12906)), 'Contact index axis changed')
    need(identity_hash(roster) == contract['row_identity']['sha256'], 'Frozen row identity digest differs')
    need(roster.groupby('class_id').size().to_dict() == EXPECTED, 'Six-class frozen membership differs')
    need(roster.pdb.nunique() == 197 and roster.cluster_id.nunique() == 195, 'Final cohort structure/cluster coverage differs')
    need(roster.groupby('pdb').cluster_id.nunique().eq(1).all(), 'A structure maps to multiple sequence clusters')
    structures = read_csv(paths['structures'])
    need(len(structures) == 198 and structures.pdb.is_unique, 'Search-panel coordinate manifest differs')
    slot_names = read_json(paths['atom_slot_names'])
    return contract, paths, roster, structures.set_index('pdb'), slot_names


def merge_exact_scores(scores, roster):
    """Reject missing, extra, misidentified or duplicate rows before any groupby.

    If a future worker repeats roster columns, compare them explicitly and drop
    only the verified repeats. No _x/_y column can change the grouping source.
    """
    need(set(REQUIRED_SCORE_ID+['scope']) <= set(scores), 'Required score identity columns missing')
    need(len(scores) == 2*len(roster), 'Physical row count differs from two full scopes')
    need(not scores.duplicated(['contact_index', 'scope']).any(), 'Duplicate contact/scope row')
    need(set(scores.scope) == set(SCOPES), 'Physical scope names differ from the two predefined scopes')
    expected = {(int(i), scope) for i in roster.contact_index for scope in SCOPES}
    got = {(int(i), scope) for i, scope in scores[['contact_index', 'scope']].itertuples(index=False, name=None)}
    need(got == expected, 'Physical contact/scope Cartesian membership differs')
    indexed = roster.set_index('contact_index')
    need(scores.contact_index.isin(indexed.index).all(), 'Unknown physical contact index')
    for field in IDENTITY:
        if field not in scores:
            continue
        wanted = scores.contact_index.map(indexed[field])
        need(scores[field].notna().all() and scores[field].eq(wanted).all(), f'Physical row identity mismatch: {field}')
    # Retain the authoritative roster columns once; protect future repeated fields.
    repeated = [name for name in roster.columns if name != 'contact_index' and name in scores]
    for field in repeated:
        need(scores[field].eq(scores.contact_index.map(indexed[field])).all(), f'Repeated roster field differs: {field}')
    merged = scores.drop(columns=repeated).merge(roster, on='contact_index', how='left',
                                                validate='many_to_one', indicator=True)
    need(merged['_merge'].eq('both').all(), 'Physical rows did not all match the frozen roster')
    merged = merged.drop(columns='_merge')
    need(not any(name.endswith(('_x','_y')) for name in merged.columns), 'Unexpected merge suffix columns')
    need(merged[IDENTITY].notna().all().all(), 'Missing identity after physical merge')
    for scope in SCOPES:
        need(merged.loc[merged.scope.eq(scope)].groupby('class_id').size().to_dict() == EXPECTED,
             f'Full class coverage differs: {scope}')
    return merged


def validate_metadata(meta, sub, structure, slots):
    pdb = str(structure.name)
    need(meta['pdb'] == pdb and meta['chain'] == structure['chain'], f'Coordinate metadata identity differs: {pdb}')
    need(meta['source_sha256'] == structure['coordinate_sha256'], f'Coordinate metadata hash differs: {pdb}')
    need(meta.get('observed_heavy_coordinates_unchanged') is True, f'Observed-heavy zero-drift gate absent: {pdb}')
    contacts = meta['contacts']
    by_id = {int(c['contact_index']): c for c in contacts}
    need(len(by_id) == len(contacts) == len(sub) and set(by_id) == set(sub.contact_index), f'Metadata contact membership differs: {pdb}')
    residue = {int(x['block']): x for x in meta['residues']}
    atoms = {int(x['index']): x for x in meta['atoms']}
    for row in sub.itertuples(index=False):
        c = by_id[int(row.contact_index)]
        need(c['status'] == 'ready' and not c.get('reasons'), f'Metadata contact is blocked: {row.contact_id}')
        for field in ['class_id', 'contact_id', 'native_query', 'partner_mask']:
            need(c[field] == getattr(row, field), f'Metadata contact identity mismatch: {row.contact_id}/{field}')
        need(int(c.get('pose', 0)) == 0 and c['target_block'] != c['partner_block'], 'Invalid pose or same-block contact')
        for side in ['target', 'partner']:
            block = residue[int(c[side+'_block'])]
            need((block['chain'], int(block['number']), block['insertion_code'], block['aa']) ==
                 (row.chain, int(getattr(row, side)), '', getattr(row, side+'_aa')),
                 f'Author residue/AA mapping differs: {row.contact_id}/{side}')
        supported = [name for bit, name in enumerate(slots['atom14_slot_names'][row.partner_aa])
                     if name is not None and int(row.partner_mask) & (1 << bit)]
        needed = row.partner_atoms.split()
        need(set(c['visible_partner_atom_names']) == set(supported) and len(c['visible_partner_atoms']) == len(supported) == int(row.n_partner_atoms),
             f'Frozen partner support differs: {row.contact_id}')
        need(set(c['key_atom_names']) == set(needed) and len(c['key_atoms']) == len(needed) == int(row.n_expected),
             f'Designated key atoms differ: {row.contact_id}')
        for id_field, name_field in [('visible_partner_atoms', 'visible_partner_atom_names'), ('key_atoms', 'key_atom_names')]:
            need(len(c[id_field]) == len(set(c[id_field])), f'Duplicate atom index: {row.contact_id}/{id_field}')
            for atom_index, name in zip(c[id_field], c[name_field]):
                atom = atoms[int(atom_index)]
                need(int(atom['block']) == int(c['partner_block']) and atom['name'] == name
                     and atom['element'].upper() not in ['H','D','T'] and not atom.get('is_virtual', False),
                     f'Physical atom mapping differs: {row.contact_id}/{name}')
        modeled = bool(c['target_source_missing_heavy'] or c['partner_source_missing_heavy'])
        need(type(c['modeled_contact']) is bool and c['modeled_contact'] == modeled, 'Modeled-contact flag differs from missing-heavy lists')
        need(c['source_geometry_stratum'] == (STRATA[1] if modeled else STRATA[0]), 'Source geometry stratum differs')
    return by_id


def load_physical(root, roster, structures, slots, input_paths):
    prepare = read_json(root/'cache/prepare_receipt.json')
    need(prepare.get('complete') is True and not prepare.get('preflight_only'), 'Full preparation gate is absent')
    need((prepare['n_structures_expected'], prepare['n_structures_prepared'], prepare['n_structures_failed'],
          prepare['n_contacts_ready'], prepare['n_contacts_blocked']) == (198,198,0,12906,0), 'Preparation coverage differs')
    need(not prepare['failures'] and set(prepare['index']) == set(structures.index), 'Preparation identity panel differs')
    for key in ['contacts','structures','atom_slot_names']:
        path = input_paths[key]
        need(prepare['inputs'][path.name] == sha(path), f'Preparation input hash differs: {key}')
    records, files, weights0 = [], {}, None
    contact_metadata = {}
    for pdb, sub in roster.groupby('pdb', sort=True):
        meta_path = root/'cache/metadata'/f'{pdb}.json'
        meta = read_json(meta_path)
        matched = validate_metadata(meta, sub, structures.loc[pdb], slots)
        contact_metadata.update(matched)
        receipt_path = root/'receipts/structures'/f'{pdb}.json'
        receipt = read_json(receipt_path)
        need(receipt.get('status') == 'complete' and receipt.get('pdb') == pdb, f'Incomplete structure receipt: {pdb}')
        need((receipt['contact_count'], receipt['rows']) == (len(sub), 2*len(sub)), f'Structure receipt row count differs: {pdb}')
        need(set(receipt['terms']) == set(TERMS) and len(receipt['terms']) == len(TERMS), f'Physical term coverage differs: {pdb}')
        need(receipt['build_receipt']['frozen_commit'] == FROZEN_COMMIT, f'TMol source identity differs: {pdb}')
        weights = receipt['weights']
        need(set(TERMS) <= set(weights) and all(finite(x) for x in weights.values()), f'Invalid physical weights: {pdb}')
        if weights0 is None:
            weights0 = weights
        need(weights == weights0, f'Physical weights changed between structures: {pdb}')
        need(set(receipt['term_inventory']['atom_exported']) == set(TERMS), f'Adapter term inventory differs: {pdb}')
        pairs = {(int(c.get('pose',0)), *sorted([int(c['target_block']), int(c['partner_block'])])) for c in matched.values()}
        need(receipt['unique_blockpairs'] == len(pairs), f'Structure pair count differs: {pdb}')
        closure_path = root/'outputs/closure'/f'{pdb}.json'
        closure = read_json(closure_path)
        need(closure.get('passed') is True and not closure['failures'], f'Physical closure failed: {pdb}')
        need(closure['n_blockpairs_checked'] == len(pairs)*len(TERMS), f'Physical closure pair/term universe differs: {pdb}')
        need(closure['atol'] == 1e-5 and closure['rtol'] == 2e-5, f'Physical closure tolerance changed: {pdb}')
        need(finite(closure['max_absolute_error']) and close(receipt['closure_max_absolute_error'], closure['max_absolute_error']), 'Closure receipt mismatch')
        need({(int(x['pose']), x['term']) for x in closure['term_totals']} == {(0,t) for t in TERMS}, f'Closure term totals differ: {pdb}')
        need(all(finite(x[k]) for x in closure['term_totals'] for k in ['events','reference']), f'Nonfinite closure totals: {pdb}')
        score_path = root/'outputs/contacts'/f'{pdb}.jsonl.gz'
        with gzip.open(score_path, 'rt', encoding='utf-8') as stream:
            block = [json.loads(line) for line in stream if line.strip()]
        need(len(block) == 2*len(sub) and all(x.get('pdb') == pdb for x in block), f'Per-file physical row count/identity differs: {pdb}')
        for row in block:
            c = matched.get(int(row['contact_index']))
            need(c is not None, f'Unknown contact in structure output: {pdb}')
            for field in META_CONTACT_FIELDS:
                need(field in c and row.get(field) == c[field], f'Physical metadata field mismatch: {pdb}/{row["contact_index"]}/{field}')
        records.extend(block)
        files[pdb] = {str(path.relative_to(root)): sha(path) for path in [meta_path,receipt_path,closure_path,score_path]}
    data = merge_exact_scores(pd.DataFrame(records), roster)
    for row in data.itertuples(index=False):
        for key in ['magnitude','key_signed_sum','share_numerator','share_denominator','share','share_percent',
                    'visible_signed_sum','excluded_signed_sum','selected_scope_signed_sum']:
            need(finite(getattr(row,key)), f'Nonfinite physical metric: {row.contact_id}/{row.scope}/{key}')
        need(row.share_denominator > 0 and row.share_numerator >= 0 and row.magnitude >= 0, 'Undefined or negative physical metric')
        need(0 <= row.share <= 1 and 0 <= row.share_percent <= 100, 'Physical share outside range')
        need(close(row.magnitude, abs(row.key_signed_sum)) and close(row.share, row.share_numerator/row.share_denominator)
             and close(row.share_percent,100*row.share), f'Physical magnitude/share formula differs: {row.contact_id}/{row.scope}')
        need(close(row.visible_signed_sum+row.excluded_signed_sum,row.selected_scope_signed_sum,atol=1e-9,rtol=1e-10), 'Visible/excluded signed accounting differs')
        need(set(row.key_by_term_signed) == set(TERMS) and all(finite(v) for v in row.key_by_term_signed.values()), 'Physical per-contact term coverage differs')
        need(close(math.fsum(row.key_by_term_signed.values()),row.key_signed_sum,atol=1e-9), 'Key signed term sum differs')
    flags = pd.DataFrame([dict(contact_index=index, **{k:c[k] for k in STRATUM_FIELDS}) for index,c in contact_metadata.items()])
    return data, flags, files, prepare, weights0


def hierarchical(frame, metrics, keys):
    """Equal contact -> structure -> within-cluster structures -> cluster means."""
    need(frame[keys+['pdb','cluster_id']+metrics].notna().all().all(), 'Null grouping identity or metric before aggregation')
    structure = frame.groupby(keys+['cluster_id','pdb'], as_index=False, dropna=False)[metrics].mean()
    cluster = structure.groupby(keys+['cluster_id'], as_index=False, dropna=False)[metrics].mean()
    summary = cluster.groupby(keys, as_index=False, dropna=False)[metrics].mean()
    counts = frame.groupby(keys, as_index=False, dropna=False).agg(
        n_contacts=('contact_index','size'), n_structures=('pdb','nunique'), n_clusters=('cluster_id','nunique'))
    summary = summary.merge(counts,on=keys,validate='one_to_one')
    for values,g in frame.groupby(keys,dropna=False,sort=False):
        values = values if isinstance(values,tuple) else (values,)
        contact_count = g.groupby('pdb').contact_index.transform('size')
        structures_per_cluster = g[['cluster_id','pdb']].drop_duplicates().groupby('cluster_id').size()
        weights = 1/contact_count/g.cluster_id.map(structures_per_cluster)/g.cluster_id.nunique()
        need(np.isfinite(weights).all() and abs(float(weights.sum())-1)<1e-12, 'Independent hierarchy weight check failed')
        selected = pd.Series(True,index=summary.index)
        for key,value in zip(keys,values): selected &= summary[key].eq(value)
        need(selected.sum()==1, 'Hierarchy summary identity mismatch')
        row = summary.loc[selected].iloc[0]
        for metric in metrics:
            need(close(float((g[metric]*weights).sum()),float(row[metric]),atol=1e-9), f'Independent weighted mean mismatch: {values}/{metric}')
    return structure,cluster,summary


def resolve_source(record):
    for key in ['path','remote_path']:
        if key in record:
            path=Path(record[key])
            if path.is_file():
                need(sha(path)==record['sha256'], f'NecTo source SHA differs: {path}')
                return path
    raise FileNotFoundError(f'Cannot verify original NecTo source: {record}')


def load_necto(root, contract, paths, roster, flags):
    ref = read_csv(paths['necto_reference'])
    need(len(ref)==len(roster) and ref.contact_index.is_unique and ref.native_query.is_unique, 'NecTo reference coverage differs')
    authoritative = roster.set_index('contact_index')
    for key in REQUIRED_SCORE_ID+['chain','target','partner','cluster_id']:
        if key == 'contact_index': continue
        need(ref[key].eq(ref.contact_index.map(authoritative[key])).all(), f'NecTo reference identity differs: {key}')
    need(set(ref.contact_index)==set(roster.contact_index), 'NecTo reference membership differs')
    sources = contract['necto_reference']['sources']
    q=ref.native_query.to_numpy()
    long=[]
    for step in [0,150000]:
        prefix=f'step{step:06d}_'
        for key in ['wt_signed','magnitude','share','share_percent']:
            need(np.isfinite(ref[prefix+key].to_numpy(dtype=float)).all(), 'Nonfinite NecTo reference')
        need(np.array_equal(ref[prefix+'magnitude'],np.abs(ref[prefix+'wt_signed'])), 'NecTo abs(wt_signed) mismatch')
        need(ref[prefix+'share'].between(0,1).all() and np.allclose(ref[prefix+'share_percent'],100*ref[prefix+'share'],atol=1e-12,rtol=0), 'NecTo fraction/percent mismatch')
        upper,lower=(resolve_source(sources[str(step)][key]) for key in ['upper_native','lower_share'])
        with np.load(upper,allow_pickle=False) as a,np.load(lower,allow_pickle=False) as b:
            need(np.array_equal(a['query_index'],np.arange(48338)) and np.array_equal(b['query_index'],np.arange(48338)), 'NecTo source query axis differs')
            need(np.array_equal(ref[prefix+'wt_signed'],a['wt_signed'][q]), 'NecTo signed values differ from original source')
            need(np.array_equal(ref[prefix+'share'],b['share'][q]), 'NecTo shares differ from original source')
            need(np.array_equal(ref.partner_mask,b['partner_mask'][q]), 'NecTo support differs from original source')
        block=ref[['contact_index','class_id','contact_id','native_query','pdb','cluster_id']].copy()
        block['step']=step
        block['magnitude']=ref[prefix+'magnitude']
        block['share_percent']=ref[prefix+'share_percent']
        long.append(block)
    data=pd.concat(long,ignore_index=True).merge(flags,on='contact_index',how='left',validate='many_to_one')
    need(data.source_geometry_stratum.notna().all(), 'NecTo stratum identity missing')
    structure,clusters,summary=hierarchical(data,['magnitude','share_percent'],['step','class_id'])
    supplied=read_csv(paths['necto_sixclass_summary'])
    check=summary.merge(supplied,on=['step','class_id'],how='outer',suffixes=('_computed','_supplied'),indicator=True,validate='one_to_one')
    need(len(check)==12 and check['_merge'].eq('both').all(), 'NecTo supplied summary membership differs')
    for key in ['magnitude','share_percent','n_contacts','n_structures','n_clusters']:
        need(np.allclose(check[key+'_computed'],check[key+'_supplied'],atol=1e-12,rtol=0), f'Independent NecTo summary mismatch: {key}')
    s_structure,s_clusters,s_summary=hierarchical(data,['magnitude','share_percent'],['step','class_id','source_geometry_stratum'])
    return data,summary,s_structure,s_clusters,s_summary


def include_empty_strata(summary, leading, levels):
    complete=pd.MultiIndex.from_product([levels[k] for k in leading],names=leading).to_frame(index=False)
    result=complete.merge(summary,on=leading,how='left',validate='one_to_one')
    for key in ['n_contacts','n_structures','n_clusters']:result[key]=result[key].fillna(0).astype(int)
    result['coverage_status']=np.where(result.n_contacts.gt(0),'complete_within_stratum','empty_predefined_stratum')
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    args=ap.parse_args();root=args.root.resolve()
    contract,paths,roster,structures,slots=load_inputs(root)
    data,flags,raw_files,prepare,weights=load_physical(root,roster,structures,slots,paths)
    structure,clusters,summary=hierarchical(data,['magnitude','share_percent'],['scope','class_id'])
    s_structure,s_clusters,s_summary=hierarchical(data,['magnitude','share_percent'],['scope','class_id','source_geometry_stratum'])
    s_summary=include_empty_strata(s_summary,['scope','class_id','source_geometry_stratum'],
                                  {'scope':SCOPES,'class_id':CLASSES,'source_geometry_stratum':STRATA})
    need((summary.groupby('scope').n_contacts.sum()==12906).all(), 'All-contact summary changed cohort membership')
    need((s_summary.groupby('scope').n_contacts.sum()==12906).all(), 'Stratification lost or duplicated contacts')
    termrows=[]
    for row in data.itertuples(index=False):
        for term,value in row.key_by_term_signed.items():
            termrows.append(dict(contact_index=row.contact_index,scope=row.scope,class_id=row.class_id,
                                 pdb=row.pdb,cluster_id=row.cluster_id,term=term,signed_key=value))
    _,_,terms=hierarchical(pd.DataFrame(termrows),['signed_key'],['scope','class_id','term'])
    need(len(terms)==len(SCOPES)*len(CLASSES)*len(TERMS), 'Chemical-term summary coverage differs')
    ndata,nsummary,ns_structure,ns_clusters,ns_summary=load_necto(root,contract,paths,roster,flags)
    ns_summary=include_empty_strata(ns_summary,['step','class_id','source_geometry_stratum'],
                                   {'step':[0,150000],'class_id':CLASSES,'source_geometry_stratum':STRATA})
    comparison=summary.rename(columns={'magnitude':'tmol_magnitude','share_percent':'tmol_share_percent'}).merge(
        nsummary.rename(columns={'magnitude':'necto_magnitude','share_percent':'necto_share_percent'}),
        on=['class_id','n_contacts','n_structures','n_clusters'],validate='many_to_many')
    need(len(comparison)==24,'Aligned comparison coverage differs')
    comparison['tmol_magnitude_units']='TMol native score units'
    comparison['necto_magnitude_units']='NecTo native-channel model score units'
    comparison['share_units']='percent'
    stratum_comparison=s_summary.rename(columns={'magnitude':'tmol_magnitude','share_percent':'tmol_share_percent'}).merge(
        ns_summary.rename(columns={'magnitude':'necto_magnitude','share_percent':'necto_share_percent'}),
        on=['class_id','source_geometry_stratum','n_contacts','n_structures','n_clusters','coverage_status'],validate='many_to_many')
    need(len(stratum_comparison)==48,'Aligned stratum comparison coverage differs')
    stratum_comparison['tmol_magnitude_units']='TMol native score units'
    stratum_comparison['necto_magnitude_units']='NecTo native-channel model score units'
    stratum_comparison['share_units']='percent'
    tables={'tmol_sixclass_summary.csv':summary,'tmol_structure_means.csv':structure,'tmol_cluster_means.csv':clusters,
            'tmol_key_terms_summary.csv':terms,'tmol_strata_sixclass_summary.csv':s_summary,
            'tmol_strata_structure_means.csv':s_structure,'tmol_strata_cluster_means.csv':s_clusters,
            'contact_geometry_strata.csv':roster[['contact_index','contact_id','native_query','class_id','pdb','cluster_id']].merge(flags,on='contact_index',validate='one_to_one'),
            'necto_sixclass_recomputed.csv':nsummary,'necto_strata_sixclass_summary.csv':ns_summary,
            'necto_strata_structure_means.csv':ns_structure,'necto_strata_cluster_means.csv':ns_clusters,
            'comparison_sixclass.csv':comparison,'comparison_strata_sixclass.csv':stratum_comparison}
    output=root/'outputs';output.mkdir(exist_ok=True)
    staging=output/f'.aggregate_audited_{os.getpid()}'
    staging.mkdir(exist_ok=False)
    try:
        for name,table in tables.items():table.to_csv(staging/name,index=False,float_format='%.17g',lineterminator='\n')
        data.to_json(staging/'tmol_contacts.jsonl.gz',orient='records',lines=True,compression='gzip',double_precision=15)
        ndata.to_json(staging/'necto_reference_annotated.jsonl.gz',orient='records',lines=True,compression='gzip',double_precision=15)
        outputs={p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(staging.iterdir())}
        complete={'status':'complete','schema':'NecToTMolFigure4AuditedAggregation/v1','contacts':12906,'physical_rows':25812,
                  'structures_scored':197,'input_panel':198,'scopes':SCOPES,'strata':STRATA,
                  'units':'TMol native score units; NecTo native-channel model score units separately; shares in percent',
                  'aggregation':'contacts -> structure -> within-cluster structures -> equal clusters',
                  'all_rows_complete':True,'exact_contact_scope_identity_check':True,'metadata_atom_mapping_check':True,
                  'per_structure_nine_term_closure_receipts_checked':True,'independent_inverse_frequency_check':True,
                  'necto_original_npz_values_and_summary_verified':True,'necto_strata_match_same_contact_metadata':True,
                  'frozen_row_identity_sha256':contract['row_identity']['sha256'],
                  'input_sha256':{p.name:sha(p) for p in paths.values()},'prepare_receipt_sha256':sha(root/'cache/prepare_receipt.json'),
                  'aggregation_source_sha256':sha(Path(__file__)),'raw_structure_files':raw_files,
                  'weights':weights,'terms':TERMS,'outputs':outputs,'comparison_reference':'inputs/necto_reference.csv',
                  'output':'outputs/tmol_sixclass_summary.csv'}
        # ROOT_INDEPENDENT_PHYSICS_AUDIT_HOOK
        # Invoke the separately delivered stdlib streaming raw-event/reference
        # audit here and require its complete passed receipt before publishing
        # any new aggregate files or COMPLETE.json. Its interface is deliberately
        # not guessed or imported before that independent file is delivered.
        audit_script=root/'code/atom_export/NecTo_audit_fig4_atoms.py'
        audit_output=root/'receipts/independent_atom_audit.json'
        subprocess.run([sys.executable,str(audit_script),'--root',str(root),'--output',str(audit_output)],check=True)
        complete['independent_atom_audit_source_sha256']=sha(audit_script)
        complete['independent_atom_audit_receipt_sha256']=sha(audit_output)
        for path in staging.iterdir():os.replace(path,output/path.name)
        destination=root/'receipts/COMPLETE.json';destination.parent.mkdir(exist_ok=True)
        temporary=destination.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(complete,indent=2)+'\n',encoding='utf-8');os.replace(temporary,destination)
    finally:
        shutil.rmtree(staging)
    print(summary.to_json(orient='records'))


if __name__=='__main__':main()
