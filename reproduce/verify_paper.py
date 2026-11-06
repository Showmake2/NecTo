"""Compare fresh replay outputs with the printed manuscript contract.

Run after run.py --result all. This is a scientific-value/denominator check,
not an assertion that the upstream experiments have been rerun.
"""
from pathlib import Path
import argparse,hashlib,json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',type=Path,required=True)
    args=parser.parse_args();out=args.replay
    contract=json.loads((ROOT/'data/results/paper_contract.json').read_text('utf-8'))
    seal=json.loads((ROOT/'data/results/manuscript_versions.json').read_text('utf-8'))
    assert contract['word_sha256']==seal['word_sha256']
    receipt=json.loads((out/'reproduction_receipt.json').read_text('utf-8'))
    assert set(receipt['results'])==set(map(str,range(1,7)))
    assert receipt['input_manifest_sha256']==hashlib.sha256((ROOT/'data/results/manifest.json').read_bytes()).hexdigest()
    rows=[]
    for claim in contract['claims']:
        if 'json_path' in claim:
            value=json.loads((out/claim['file']).read_text('utf-8'))
            for key in claim['json_path'].split('.'): value=value[key]
            actual=float(value)
        else:
            frame=pd.read_csv(out/claim['file'],float_precision='round_trip')
            for k,v in claim['select'].items():frame=frame[frame[k]==v]
            if 'aggregate' in claim:
                actual=float(frame[claim['column']].agg(claim['aggregate']))
            else:
                assert len(frame)==1,(claim['name'],len(frame))
                actual=float(frame.iloc[0][claim['column']])
        expected=claim['expected'];precision=claim['decimals']
        match=f'{actual:.{precision}f}'==f'{expected:.{precision}f}'
        rows.append(dict(name=claim['name'],actual=actual,manuscript=expected,decimals=precision,match=match))
    table=pd.DataFrame(rows);table.to_csv(out/'paper_claim_checks.csv',index=False)
    result={'word_sha256':seal['word_sha256'],'checks':len(table),'passed':int(table.match.sum()),'status':'passed' if table.match.all() else 'failed','boundary':'Numerical contract checked against fresh saved-prediction/stage-data replay. Upstream experimental provenance, all training and inference are not rerun.'}
    (out/'paper_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    if not table.match.all():raise AssertionError(table[~table.match].to_dict('records'))
    print(f'Paper values and denominators: {len(table)}/{len(table)} passed.')

if __name__=='__main__':main()
