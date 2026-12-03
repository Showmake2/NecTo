"""Export label-free current input requests for external-method adapters.

Exports input identity and declared substitutions, not baseline predictions.
Historical wrappers still need their original assets and explicit path adapters.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=['folding','binding'],required=True)
    parser.add_argument('--coordinate-view',choices=['native','x0','x1'],help='Binding only: explicitly select the native or recorded x0/x1 coordinate source; match the archived method protocol')
    parser.add_argument('--limit-jobs',type=int)
    parser.add_argument('--output',type=Path,required=True,help='A new .jsonl or .jsonl.gz file')
    args=parser.parse_args()
    if args.limit_jobs is not None and args.limit_jobs<1:raise ValueError('limit-jobs must be positive')
    if args.task=='binding' and args.coordinate_view is None:parser.error('Binding requires an explicit --coordinate-view; there is no method-independent correct choice')
    task='stability' if args.task=='folding' else 'binding'
    base=ROOT/f'data/paper/result_02/inference/{task}'
    with gzip.open(base/'scoring_manifest.json.gz','rt',encoding='utf-8') as stream:manifest=json.load(stream)
    jobs=manifest['jobs'][:args.limit_jobs] if args.limit_jobs is not None else manifest['jobs']
    output=args.output.resolve()
    if output.is_relative_to(ROOT/'data'):raise ValueError('Keep exported requests outside frozen data')
    output.parent.mkdir(parents=True,exist_ok=True)
    opener=gzip.open if str(output).endswith('.gz') else open
    count=0
    with opener(output,'xt',encoding='utf-8') as stream:
        for job in jobs:
            if task=='stability':
                source=job['input'];path=(base/source['path']).resolve();expected=source['sha256']
                request=dict(task='folding',job_id=job['job_id'],input=dict(source,path=str(path)),
                    rows=job['rows'],mutation_numbering='Input reference sequence, one-based; use the original mutant parser including no-op declarations',
                    output_identity='Preserve every source-row id; map to unit_id with source_row_membership.csv.gz only after scoring')
            else:
                field='native_pdb' if args.coordinate_view=='native' else args.coordinate_view
                path=(base/job[field]).resolve();expected=job[field+'_sha256']
                request=dict(task='binding',reference_context_id=job['reference_context_id'],structure_id=job['structure_id'],
                    input=dict(path=str(path),sha256=expected,coordinate_view=args.coordinate_view),partner_groups=job['partner_groups'],
                    canonical_chain_map=job['canonical_chain_map'],residue_keys=job['residue_keys'],sequence=job['sequence'],
                    rows=job['rows'],output_identity='Preserve prediction_id, reference_context_id, canonical chain, author residue number and insertion code; input_issue remains explicit')
            if not path.is_file() or digest(path)!=expected:raise ValueError('Frozen input path/hash mismatch: '+str(path))
            request.update(schema='NecTo-external-baseline-request-v1',labels_included=False,external_inference_executed=False)
            stream.write(json.dumps(request,allow_nan=False)+'\n');count+=len(request['rows'])
    receipt=dict(task=args.task,jobs=len(jobs),requests=count,full_manifest=args.limit_jobs is None,
        output_sha256=digest(output),model_forward=False,coordinate_view=args.coordinate_view,
        note='This prepares current task inputs. It does not certify equality to a historical external-method geometry/token/MSA preprocessing path.')
    with output.with_name(output.name+'.receipt.json').open('x',encoding='utf-8') as stream:json.dump(receipt,stream,indent=2)
    print(json.dumps(receipt))


if __name__=='__main__':main()
