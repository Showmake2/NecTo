"""Check current Result 2 baseline rosters and archived wrapper integrity.

This is a portable metadata/CSV audit. It never imports an external model,
downloads assets, starts inference or changes the paper inputs.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def csv_rows(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt',encoding='utf-8-sig',newline='') as stream:
        yield from csv.DictReader(stream)


def audit():
    index=json.loads((HERE/'methods.json').read_text(encoding='utf-8'))
    data=ROOT/'data/paper/result_02'
    rosters={task:[r['method'] for r in csv_rows(data/name) if r['method']!='NecTo'] for task,name in [('folding','folding/current_comparison.csv'),('binding','binding/comparison.csv')]}
    if any(rosters[task]!=index['main_figure_rosters'][task] for task in rosters):raise ValueError('Current main-figure method roster differs')
    if any(len(v)!=13 for v in rosters.values()):raise ValueError('Expected 13 external methods per task')
    folding={m:dict(finite=0,missing=0) for m in rosters['folding']};units=set();groups=set()
    for row in csv_rows(data/'folding/raw_units_scores.csv.gz'):
        if row['unit_id'] in units:raise ValueError('Duplicate frozen genotype-endpoint unit ID')
        units.add(row['unit_id']);groups.add(row['group'])
        for method in folding:
            try:finite=math.isfinite(float(row[method]))
            except ValueError:finite=False
            folding[method]['finite' if finite else 'missing']+=1
    if len(units)!=369093:raise ValueError('Frozen folding unit denominator differs')
    binding={};seen=set()
    for row in csv_rows(data/'binding/baseline_scores.csv.gz'):
        key=(row['method'],row['prediction_id'])
        if key in seen:raise ValueError('Duplicate binding method/prediction ID')
        seen.add(key)
        value=binding.setdefault(row['method'],dict(rows=0,finite=0,missing=0,statuses={}))
        value['rows']+=1;value['statuses'][row['score_status']]=value['statuses'].get(row['score_status'],0)+1
        try:finite=math.isfinite(float(row['score']))
        except ValueError:finite=False
        value['finite' if finite else 'missing']+=1
    if any(m not in binding for m in rosters['binding']):raise ValueError('Main binding method absent from frozen predictions')
    sources=json.loads((HERE/'source_index.json').read_text(encoding='utf-8'))
    for source in sources['files']:
        if digest(HERE/source['archived_path'])!=source['sha256']:raise ValueError('Archived wrapper/reference hash differs: '+source['archived_path'])
    return dict(schema='NecTo-external-baseline-audit-v1',model_forward=False,downloads=False,
        main_figure_rosters=rosters,main_union_methods=len(set(rosters['folding']+rosters['binding'])),
        folding=dict(units=len(units),raw_backgrounds=len(groups),coverage=folding),binding=binding,
        archived_files_verified=len(sources['files']),all_checks_passed=True,
        scope='Roster/identity/CSV coverage and wrapper file integrity only; no external baseline inference or current-environment parity is claimed.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=audit()
    text=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x',encoding='utf-8') as stream:stream.write(text)
    else:print(text)


if __name__=='__main__':main()
