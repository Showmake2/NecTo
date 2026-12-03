#!/usr/bin/env python3
"""Score label-free normalized JSONL requests using actual recovered model assets.

One output record is retained for every input request. No saved prediction file,
benchmark label, old queue or historical authorization controller is read.
"""
from pathlib import Path
import argparse
import json
import os
import sys
import traceback

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent))
from common import MissingAsset, Unsupported, input_data, sha, version_metadata
from kernels import Kernel, PROTOCOLS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',required=True,choices=tuple(PROTOCOLS))
    p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    p.add_argument('--config',required=True);p.add_argument('--device',default='cpu')
    args=p.parse_args()
    from runtime import establish_identity
    identity=establish_identity('NecTo-Seq', __file__)
    os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    config_path=Path(args.config);cfg=json.loads(config_path.read_text(encoding='utf-8-sig'))
    config=cfg.get('methods',cfg).get(args.method,cfg)
    target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True)
    if Path(args.input).resolve()==target.resolve():raise ValueError('Input and output must differ')
    kernel=None;unavailable=None
    common_metadata=dict(config_sha256=sha(config_path),adapter_code={f:sha(HERE/f) for f in ('run.py','kernels.py','common.py','asset_pins.json')},process_identity=identity)
    with Path(args.input).open(encoding='utf-8-sig') as source,target.open('w',encoding='utf-8',newline='\n') as output:
        for line_no,line in enumerate(source,1):
            if not line.strip():continue
            request={}; before=kernel.forward_calls if kernel else 0
            result=dict(id=None,method=args.method,status='error',score=None,protocol_id=PROTOCOLS[args.method],input_sha256=None,model_forward=False,reason=None,metadata=dict(common_metadata))
            try:
                request=json.loads(line);result.update(id=request.get('id'),input_sha256=request.get('input_sha256'))
                if not isinstance(request.get('id'),str) or request.get('task') not in ('folding','binding'):raise Unsupported('Request id/task is invalid')
                if args.method=='Pythia' and request['task']!='folding':raise Unsupported('Pythia is absent from the current binding comparison')
                chains,events=input_data(request)
                if all(e['wt']==e['mutant'] for e in events):
                    result.update(status='noop',score=0.,metadata=dict(common_metadata,declared_mutations=events,identity_readout='All declared substitutions are WT; no learned term changes.'))
                else:
                    if unavailable:raise MissingAsset(unavailable)
                    if kernel is None:
                        try:kernel=Kernel(args.method,config,args.device)
                        except (MissingAsset,ImportError,ModuleNotFoundError) as exc:
                            unavailable=str(exc);raise MissingAsset(unavailable)
                    score,details=kernel.score(request,chains,events)
                    result.update(status='scored',score=score,model_forward=kernel.forward_calls>before,metadata=dict(common_metadata,**details,assets=kernel.pins,environment=version_metadata(),forward_calls=kernel.forward_calls-before))
            except Unsupported as exc:result.update(status='unsupported',reason=str(exc))
            except (MissingAsset,ImportError,ModuleNotFoundError) as exc:result.update(status='missing_asset',reason=str(exc))
            except Exception as exc:
                result.update(status='error',reason=type(exc).__name__+': '+str(exc))
                result['metadata']['traceback']=traceback.format_exc(limit=5)
            if kernel:
                result['model_forward']=kernel.forward_calls>before
                result['metadata'].setdefault('assets',kernel.pins)
                result['metadata']['gpu_identity']=getattr(kernel,'gpu_identity',None)
                result['metadata']['native_forward_calls_in_session']=kernel.forward_calls
                result['metadata']['frozen_table_reused']=result['status']=='scored' and kernel.forward_calls==before and kernel.forward_calls>0
            output.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n');output.flush()
            print(json.dumps(dict(line=line_no,id=result['id'],method=args.method,status=result['status'],score=result['score'],reason=result['reason'])),flush=True)

if __name__=='__main__':main()
