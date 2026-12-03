"""Three tiny forwards on one actual paper RF14 input; no labels or full benchmark."""
from pathlib import Path
import gzip
import json
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from runtime import establish_identity
identity=establish_identity('NecTo-RF14Ctl',__file__)
import torch
root=HERE.parents[4]
base=root/'data/paper/result_02/inference/stability'
with gzip.open(base/'scoring_manifest.json.gz','rt') as stream:jobs=json.load(stream)['jobs']
job=next(j for j in jobs if j['input']['path'].endswith('.pt'))
input_path=base/job['input']['path'];raw=torch.load(input_path,map_location='cpu',weights_only=False)
row=job['rows'][0];chain=str(raw.get('chain','A'))
request=dict(id=row['id'],task='folding',input_path=str(input_path),pdb_path=None,input_kind='rf14',input_sha256=job['input']['sha256'],left=[chain],right=[],reference_sequence=raw['seq'],numbering='sequence',mutations=[dict(chain=chain,number=int(i)+1,insertion='',wt=raw['seq'][i],mutant=aa,sequence_index=int(i)) for i,aa in row['changes']])
(HERE/'rf14_request.jsonl').write_text(json.dumps(request)+'\n')
records=[]
for method in ['MIF','ESM-IF1','Pythia']:
    output=HERE/('rf14_'+method.replace('-','_')+'.jsonl')
    command=[sys.executable,str(HERE.parent/'run.py'),'--method',method,'--input',str(HERE/'rf14_request.jsonl'),'--output',str(output),'--config',str(HERE/'author_server_config.json'),'--device','cuda:0']
    r=subprocess.run(command,capture_output=True,text=True,timeout=300)
    result=json.loads(output.read_text()) if output.exists() else dict(status='error',reason=r.stderr[-1000:])
    records.append(dict(method=method,exit=r.returncode,status=result['status'],score=result.get('score'),reason=result.get('reason'),model_forward=result.get('model_forward'),metadata=result.get('metadata')))
    print(json.dumps({k:v for k,v in records[-1].items() if k!='metadata'}),flush=True)
(HERE/'rf14_receipt.json').write_text(json.dumps(dict(schema='NecTo-real-paper-RF14-three-model-smoke-v1',controller=identity,input_id=row['id'],methods=records),indent=2)+'\n')
