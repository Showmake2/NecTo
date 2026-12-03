"""Author-server, seven one-variant forwards; not a benchmark or score replay."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from runtime import establish_identity
identity=establish_identity('NecTo-SeqCtl',__file__)
python=sys.executable
methods=['MIF','Pythia','ESM-IF1','ProSST-4096','SaProt','ESM-2','ESM-1v']
started=time.time();results=[]
for method in methods:
    name=method.replace('-','_')
    command=[python,str(HERE.parent/'run.py'),'--method',method,'--input',str(HERE/'smoke_requests.jsonl'),'--output',str(HERE/(name+'.jsonl')),'--config',str(HERE/'author_server_config.json'),'--device','cuda:0']
    with (HERE/(name+'.log')).open('w') as log:
        r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=900)
    outputs=[json.loads(line) for line in (HERE/(name+'.jsonl')).read_text().splitlines()] if (HERE/(name+'.jsonl')).exists() else []
    results.append(dict(method=method,exit=r.returncode,outputs=[{k:row.get(k) for k in ('id','status','score','reason','model_forward')} for row in outputs]))
    receipt=dict(schema='NecTo-sequence-seven-small-forwards-v1',process=identity,elapsed_seconds=time.time()-started,device=os.environ.get('CUDA_VISIBLE_DEVICES'),methods=results)
    (HERE/'smoke_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(results[-1]),flush=True)
