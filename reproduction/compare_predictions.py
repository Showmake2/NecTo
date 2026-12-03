"""Aggregate fresh benchmark predictions and compare with frozen paper readouts."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


class PredictionValidationError(ValueError):
    def __init__(self,message,**details):
        super().__init__(message)
        self.details=details


def validated_predictions(path,expected_ids):
    """An unsupported/unknown record must never disappear inside an inner join."""
    import numpy as np
    import pandas as pd
    p=pd.read_json(path,lines=True,compression='gzip',dtype={'id':str})
    if not {'id','score'}.issubset(p.columns):
        raise PredictionValidationError('Fresh predictions require id and score columns',status='invalid_input')
    if p.id.isna().any() or p.id.eq('').any() or not p.id.is_unique:
        raise PredictionValidationError('Fresh prediction IDs must be nonempty and unique',status='invalid_input')
    expected_ids=set(expected_ids)
    provided_ids=set(p.id)
    unexpected=provided_ids-expected_ids
    if unexpected:
        raise PredictionValidationError('Fresh prediction IDs are absent from the frozen source',
            status='unknown_prediction_ids',unexpected_prediction_ids=len(unexpected),
            unexpected_id_examples=sorted(unexpected)[:20])
    scores=pd.to_numeric(p.score,errors='coerce')
    finite=np.isfinite(scores.to_numpy(dtype=float,na_value=np.nan))
    if not finite.all():
        raise PredictionValidationError('Non-finite/NA prediction scores are unsupported, not scored',
            status='unsupported_predictions',provided_prediction_ids=len(p),
            scored_prediction_ids=int(finite.sum()),unsupported_prediction_ids=int((~finite).sum()),
            unsupported_id_examples=p.loc[~finite,'id'].tolist()[:20])
    p=p.copy();p['score']=scores
    missing=expected_ids-provided_ids
    return p,{'provided_prediction_ids':len(p),'expected_prediction_ids':len(expected_ids),
              'missing_prediction_ids':len(missing),'missing_id_examples':sorted(missing)[:20],
              'unexpected_prediction_ids':0,'unsupported_prediction_ids':0}


def require_finite_comparison(compare,columns):
    import numpy as np
    invalid=~np.isfinite(compare[columns].to_numpy(dtype=float))
    if invalid.any():
        raise PredictionValidationError('Matched frozen reference values are unsupported/non-finite',
            status='unsupported_reference_values',unsupported_comparison_rows=int(invalid.any(axis=1).sum()))


def folding(path,out):
    import numpy as np
    import pandas as pd
    root=ROOT/'data/paper/result_02'
    membership=pd.read_csv(root/'inference/stability/source_row_membership.csv.gz',float_precision='round_trip',dtype={'id':str})
    p,coverage=validated_predictions(path,membership.id)
    joined=membership.merge(p[['id','score']],on='id',how='left',validate='many_to_one')
    # Retain original label multiplicity; only completely inferred units are compared.
    grouped=joined.groupby('unit_id',sort=True).score
    table=grouped.agg(['mean','count','size']).rename(columns={'mean':'score'})
    table=table[table['count'].eq(table['size'])].reset_index()
    expected=[]
    for chunk in pd.read_csv(root/'folding/interaction_unit_predictions.csv.gz',chunksize=200000,float_precision='round_trip'):
        expected.append(chunk[chunk.method.eq('Full_interaction')][['unit_id','score']])
    expected=pd.concat(expected,ignore_index=True)
    if not expected.unit_id.is_unique:raise ValueError('Reference units are not unique')
    compare=table.merge(expected,on='unit_id',suffixes=('_new','_reference'),validate='one_to_one')
    require_finite_comparison(compare,['score_new','score_reference'])
    compare['absolute_error']=abs(compare.score_new-compare.score_reference)
    compare.to_csv(out/'folding_unit_comparison.csv.gz',index=False)
    return {'source_ids':len(p),'expected_source_ids':int(membership.id.nunique()),'complete_units':len(compare),
            'expected_units':len(expected),'full_cohort':coverage['missing_prediction_ids']==0 and len(compare)==len(expected),
            'coverage':coverage,
            'maximum_absolute_error':float(compare.absolute_error.max()) if len(compare) else None}


def binding(path,out):
    import pandas as pd
    expected=pd.read_csv(ROOT/'data/paper/result_02/binding/component.csv',float_precision='round_trip',dtype={'id':str})
    if not expected.id.is_unique:raise ValueError('Frozen binding prediction IDs are not unique')
    p,coverage=validated_predictions(path,expected.id)
    compare=p[['id','score']].merge(expected[['id','I_atom']],on='id',validate='one_to_one')
    require_finite_comparison(compare,['score','I_atom'])
    compare['absolute_error']=abs(compare.score-compare.I_atom)
    compare.to_csv(out/'binding_prediction_comparison.csv',index=False)
    return {'prediction_ids':len(compare),'expected_prediction_ids':len(expected),
            'full_cohort':coverage['missing_prediction_ids']==0 and set(p.id)==set(expected.id),
            'coverage':coverage,
            'maximum_absolute_error':float(compare.absolute_error.max()) if len(compare) else None}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stability',type=Path);p.add_argument('--binding',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--atol',type=float,default=1e-4)
    p.add_argument('--require-full',action='store_true')
    a=p.parse_args()
    if not a.stability and not a.binding:raise ValueError('Provide a fresh prediction table')
    a.output=a.output.resolve()
    if a.output.is_relative_to(ROOT/'data') or a.output.is_relative_to(ROOT/'code'):raise ValueError('Keep comparisons separate from frozen inputs')
    a.output.mkdir(parents=True,exist_ok=False);result={'execution':'fresh_prediction_reference_comparison','tolerance':a.atol,'tasks':{}}
    for name,path,fn in [('stability',a.stability,folding),('binding',a.binding,binding)]:
        if path:
            try:
                value=fn(path,a.output)
                error=value['maximum_absolute_error']
                value['passed']=error is not None and error<=a.atol
            except PredictionValidationError as error:
                value={'passed':False,'full_cohort':False,'error':str(error),**error.details}
            result['tasks'][name]=value
    result['all_passed']=all(v['passed'] and (v['full_cohort'] or not a.require_full) for v in result['tasks'].values())
    (a.output/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2));return 0 if result['all_passed'] else 1


if __name__=='__main__':sys.exit(main())
