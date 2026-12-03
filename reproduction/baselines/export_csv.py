"""Export label-free Result 2 inputs into the unified row-oriented CSV contract."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import re
import sys

from common_input import digest
ROOT=Path(__file__).resolve().parents[2]


def main():
    sys.path.insert(0,str(Path(__file__).resolve().parent/'adapters'))
    from runtime import establish_identity
    establish_identity('NecTo-Export',__file__)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=['folding','binding'],required=True)
    p.add_argument('--coordinate-view',choices=['native','x0','x1'])
    p.add_argument('--max-jobs',type=int);p.add_argument('--max-rows-per-job',type=int)
    p.add_argument('--output',type=Path,required=True,help='New directory containing input.csv and label-free context sidecars')
    args=p.parse_args()
    if args.task=='binding' and not args.coordinate_view:p.error('Binding requires explicit --coordinate-view; match each method protocol')
    if any(v is not None and v<1 for v in (args.max_jobs,args.max_rows_per_job)):p.error('Limits must be positive')
    target=args.output.resolve()
    if target.is_relative_to(ROOT/'data'):raise ValueError('Output must be outside frozen data')
    target.mkdir(parents=True,exist_ok=False);(target/'contexts').mkdir()
    base=ROOT/'data/paper/result_02/inference'/('stability' if args.task=='folding' else 'binding')
    manifest_path=base/'scoring_manifest.json.gz'
    with gzip.open(manifest_path,'rt',encoding='utf-8') as stream:manifest=json.load(stream)
    manifest_sha=digest(manifest_path)
    jobs=manifest['jobs'][:args.max_jobs] if args.max_jobs else manifest['jobs']
    fields=['id','task','input_path','input_kind','left','right','mutations','numbering','reference_sequence','context_path']
    count=0
    with (target/'input.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for j,job in enumerate(jobs):
            context={k:v for k,v in job.items() if k!='rows'}
            context.update(source_base=str(base),source_manifest_sha256=manifest_sha,labels_included=False)
            if args.task=='binding':context.update(NecTo_frozen_prepared=True,selected_external_coordinate_view=args.coordinate_view)
            sidecar=target/'contexts'/f'{j:04d}.json'
            sidecar.write_text(json.dumps(context,indent=2)+'\n',encoding='utf-8')
            if args.task=='folding':
                spec=job['input'];path=base/spec['path'];expected=spec['sha256']
            else:
                field='native_pdb' if args.coordinate_view=='native' else args.coordinate_view
                path=base/job[field];expected=job[field+'_sha256']
            if not path.is_file() or digest(path)!=expected:raise ValueError('Frozen input SHA differs')
            selected=job['rows'][:args.max_rows_per_job] if args.max_rows_per_job else job['rows']
            for row in selected:
                if args.task=='folding':
                    spec=job['input'];path=base/spec['path'];chain=spec.get('chain','A')
                    tokens=[]
                    if 'changes' in row:
                        for index,aa in row['changes']:tokens.append(f'{chain}:{spec["reference"][index]}{index+1}{aa}')
                    else:
                        for token in row['mutant'].split(':'):
                            if not re.fullmatch('[ACDEFGHIKLMNPQRSTVWY][0-9]+[ACDEFGHIKLMNPQRSTVWY]',token):raise ValueError('Unsupported frozen substitution')
                            tokens.append(chain+':'+token)
                    value=dict(id=row['id'],task='folding',input_path=str(path),input_kind='pdb' if spec['kind']=='pdb' else 'rf14',
                        left=chain,right='',mutations=';'.join(tokens),numbering='sequence',reference_sequence=spec['reference'])
                else:
                    field='native_pdb' if args.coordinate_view=='native' else args.coordinate_view
                    path=base/job[field]
                    tokens=[f'{e["chain"]}:{e["wt"]}{e["num"]}{e.get("icode","")}{e["mut"]}' for e in row['events']]
                    value=dict(id=row['prediction_id'],task='binding',input_path=str(path),input_kind='pdb',
                        left=','.join(job['partner_groups']['left']),right=','.join(job['partner_groups']['right']),
                        mutations=';'.join(tokens),numbering='author',reference_sequence='')
                value['context_path']=str(sidecar.relative_to(target));writer.writerow(value);count+=1
    receipt=dict(task=args.task,coordinate_view=args.coordinate_view,jobs=len(jobs),rows=count,
        complete_manifest=args.max_jobs is None and args.max_rows_per_job is None,model_forward=False,labels_included=False,
        input_csv_sha256=digest(target/'input.csv'),note='Export on the inference host. Native/x0/x1 selection is explicit and is not paper-parity certification for every external method.')
    (target/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt))


if __name__=='__main__':main()
