"""Run fresh NecTo model inference in current manuscript Results 2–5 order."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def commands(result,scope,device,output):
    core=[sys.executable,'-m','necto']
    smoke=scope=='smoke'
    parts=[]
    if result==2:
        for task in ['stability','binding']:
            command=core+[f'batch-{task}','--manifest',str(ROOT/f'data/paper/result_02/inference/{task}/scoring_manifest.json.gz'),
                          '--device',device,'--output',str(output/task)]
            if task=='binding':command+=['--coordinate-view','x0','--graph-view','frozen','--protocol','I']
            if smoke:command+=['--max-jobs','1']
            parts.append(command)
    elif result==3:
        command=[sys.executable,str(ROOT/'reproduction/infer_result03.py'),'--mode','all','--device',device,'--output',str(output)]
        if smoke:command+=['--limit-structures','1']
        parts.append(command)
    elif result==4:
        command=[sys.executable,str(ROOT/'reproduction/infer_contacts.py'),'--steps','150000' if smoke else 'all',
                 '--device',device,'--output',str(output)]
        if smoke:command+=['--max-structures','1']
        parts.append(command)
    else:
        parts.append([sys.executable,str(ROOT/'reproduction/infer_result05.py'),'--device',device,'--output',str(output)])
    return parts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result',choices=['all','2','3','4','5'],default='all')
    p.add_argument('--scope',choices=['smoke','full'],default='smoke')
    p.add_argument('--device',default='cpu');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--allow-unsealed',action='store_true',help='Development only: allow an absent release manifest; never bypass changed files')
    a=p.parse_args();output=a.output.resolve()
    if output.exists() and any(output.iterdir()):raise FileExistsError('Use a new output directory')
    if any(output.is_relative_to(ROOT/name) for name in ['code','data','web']):raise ValueError('Keep inference outputs separate from inputs')
    selected=[2,3,4,5] if a.result=='all' else [int(a.result)]
    planned=[(r,c) for r in selected for c in commands(r,a.scope,a.device,output/f'result_{r:02d}')]
    if a.dry_run:
        print(json.dumps({'scope':a.scope,'commands':[dict(result=r,argv=c) for r,c in planned]},indent=2));return 0
    from reproduction.run import integrity,process_identity
    status=integrity()
    if status['status']=='failed':raise ValueError('Release file integrity failed')
    if status['status']!='passed' and not a.allow_unsealed:raise ValueError('Unsealed release; use --allow-unsealed only during repository development')
    output.mkdir(parents=True,exist_ok=True)
    environment=dict(os.environ)
    environment['PYTHONPATH']=os.pathsep.join([str(ROOT/'code/src'),str(ROOT),*[x for x in sys.path if x and Path(x).is_absolute()],environment.get('PYTHONPATH','')])
    environment.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    receipt={'schema':'NecTo-main-forward-run-v1','scope':a.scope,'device':a.device,'process':process_identity(),
             'integrity':status,'started_utc':datetime.now(timezone.utc).isoformat(),'jobs':[]}
    failed=False
    for n,(r,command) in enumerate(planned):
        log=output/f'{n+1:02d}_result_{r:02d}.log'
        with log.open('w',encoding='utf-8') as stream:
            run=subprocess.run(command,cwd=ROOT,env=environment,stdout=stream,stderr=subprocess.STDOUT)
        job={'result':r,'argv':command,'exit_code':run.returncode,'log':log.name}
        receipt['jobs'].append(job);failed|=run.returncode!=0
        (output/'inference_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps(job),flush=True)
        if failed:break
    receipt['status']='failed' if failed else 'smoke_completed' if a.scope=='smoke' else 'requested_forward_cohorts_completed'
    receipt['completed_utc']=datetime.now(timezone.utc).isoformat()
    receipt['all_paper_results_validated']=False
    receipt['coverage_note']='Inspect per-task forward/reference receipts. External-method inference, contact-tool annotations and training are separate stages.'
    (output/'inference_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return 1 if failed else 0


if __name__=='__main__':sys.exit(main())
