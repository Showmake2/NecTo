"""Unified real-inference CLI for StructureDCA/VenusREM/FoldX/FAMPNN/CarbonDesign."""
from pathlib import Path
import argparse
import contextlib
import gzip
import hashlib
import json
import math
import os
import sys
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime import establish_identity, verify_gpu_identity
IDENTITY=establish_identity('NecTo-Special',__file__)

from common import MissingAsset,Unsupported,load_request,sha,ROOT,AA
from engines import ENGINES


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--method',required=True,choices=sorted(ENGINES))
    ap.add_argument('--input',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--config',required=True,type=Path)
    ap.add_argument('--device',default='cpu')
    a=ap.parse_args()
    if not(a.device=='cpu' or a.device.startswith('cuda:')):ap.error('device must be cpu or cuda:N')
    cfg=json.loads(a.config.read_text(encoding='utf-8-sig'))
    cfg=cfg.get(a.method,cfg)
    out=a.output.resolve()
    if out.is_relative_to(ROOT/'data'):raise ValueError('Do not write baseline inference into frozen data')
    out.parent.mkdir(parents=True,exist_ok=True)
    artifacts=out.with_name(out.name+'.artifacts');artifacts.mkdir(exist_ok=True)
    opener=gzip.open if a.input.suffix=='.gz' else open
    model=None;init_error=None;counts={};start=time.time()
    with opener(a.input,'rt',encoding='utf-8-sig') as inp,out.open('w',encoding='utf8') as writer:
        for n,line in enumerate(inp):
            if not line.strip():continue
            row=json.loads(line);key=hashlib.sha256((str(n)+'|'+str(row.get('id'))).encode()).hexdigest()[:20]
            scratch=artifacts/key;scratch.mkdir(exist_ok=True)
            result=dict(id=row.get('id'),method=a.method,status='error',score=None,
                protocol_id=a.method+'_initialization',input_sha256=row.get('input_sha256'),
                model_forward=False,reason=None,metadata=dict(process=IDENTITY))
            try:
                with (scratch/'library.log').open('w',encoding='utf8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                    s,changes,pdb,proof=load_request(row,scratch)
                    if not any(AA[state]!=s.sequence[i] for i,state in changes):
                        result.update(status='noop',score=0.,protocol_id=a.method+'_WT_identity_noop',reason='No effective substitutions')
                        result['metadata'].update(input=proof)
                    else:
                        if init_error:raise init_error
                        if model is None:
                            try:model=ENGINES[a.method](cfg,a.device)
                            except Exception as e:init_error=e;raise
                        result['protocol_id']=model.protocol_id
                        if a.device.startswith('cuda:'):result['metadata']['gpu_identity']=verify_gpu_identity()
                        model.forward_executed=False
                        value,metadata=model.score(row,s,changes,pdb,scratch)
                        result['model_forward']=bool(getattr(model,'forward_executed',True))
                        if not math.isfinite(value):raise RuntimeError('native scorer returned nonfinite score')
                        result.update(status='scored',score=float(value),raw_score=float(value))
                        result['metadata'].update(input=proof,native=metadata)
            except MissingAsset as e:result.update(status='missing_asset',reason=str(e))
            except (ModuleNotFoundError,ImportError) as e:result.update(status='missing_asset',reason='required dependency unavailable: '+str(e))
            except Unsupported as e:result.update(status='unsupported',reason=str(e))
            except Exception as e:
                result.update(status='error',reason=type(e).__name__+': '+str(e))
                (scratch/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
            if model is not None and result['status'] not in ('noop','scored'):
                result['model_forward']=bool(getattr(model,'forward_executed',False))
            result['metadata']['artifact_directory']=str(scratch)
            writer.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n');writer.flush()
            counts[result['status']]=counts.get(result['status'],0)+1
    receipt=dict(method=a.method,counts=counts,seconds=time.time()-start,input_sha256=sha(a.input),
        config_sha256=sha(a.config),output_sha256=sha(out),device=a.device,process=IDENTITY,
        prediction_replay=False,full_benchmark_rerun=False)
    out.with_name(out.name+'.receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(receipt,allow_nan=False))


if __name__=='__main__':main()
