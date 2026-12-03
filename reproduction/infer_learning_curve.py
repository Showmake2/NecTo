"""Re-evaluate the frozen benchmark inputs at the 15 published training checkpoints.

This performs model inference from stored checkpoints. It does not retrain the
model or remeasure the historical training-window NLL.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'code/src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',default='all',help='all = 10k,20k,...,150k; or comma-separated stored steps')
    p.add_argument('--task',choices=['stability','binding','both'],default='both')
    p.add_argument('--max-jobs',type=int,help='Smoke subset only; omit for complete benchmark inference')
    p.add_argument('--device',default='cpu');p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output=a.output.resolve()
    if a.output.is_relative_to(ROOT/'data') or a.output.is_relative_to(ROOT/'code'):raise ValueError('Outputs must be separate from inputs')
    a.output.mkdir(parents=True,exist_ok=False)
    from reproduction.run import process_identity
    import torch
    from necto.api import Engine
    from necto.batch import run_stability,run_binding
    from necto.identity import sha256
    engine=Engine(device=a.device);process=process_identity()
    index=json.loads((ROOT/'data/model/trajectory/checkpoints.json').read_text(encoding='utf-8'))
    steps=list(range(10000,150001,10000)) if a.steps=='all' else [int(x) for x in a.steps.split(',')]
    receipt={'schema':'NecTo-benchmark-checkpoint-forward-v1','training_repeated':False,'process':process,'steps':[]}
    for step in steps:
        info=index[str(step)];path=ROOT/'data'/info['path']
        if sha256(path)!=info['sha256']:raise ValueError('Checkpoint hash differs')
        packed=torch.load(path,map_location='cpu',weights_only=False)
        if (packed['step'],packed['seed'],packed['variant'])!=(step,42,'H30_atom_bb_allKreg'):raise ValueError('Checkpoint identity differs')
        engine.model.load_state_dict(packed['model'],strict=True);del packed
        # Frozen tables depend on the checkpoint as well as the structure/mask.
        engine._table_cache=None
        engine.identity.update(model_id=f'NecTo_BB_seed42_step{step:06d}',step=step,
                               checkpoint=str(path),checkpoint_sha256=info['sha256'],inference_checkpoint_sha256=info['sha256'])
        part={'step':step,'checkpoint_sha256':info['sha256'],'tasks':{}}
        for task in (['stability','binding'] if a.task=='both' else [a.task]):
            source=ROOT/f'data/paper/result_02/inference/{task}/scoring_manifest.json.gz'
            output=a.output/f'step{step:06d}'/task
            if task=='stability':value=run_stability(engine,source,output,a.max_jobs)
            else:value=run_binding(engine,source,output,a.max_jobs,'frozen','x0',False,'I')
            part['tasks'][task]={'jobs':value['jobs_completed'],'prediction_count':value['prediction_count'],'full_cohort':value['full_cohort_complete']}
        receipt['steps'].append(part)
        (a.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    return 0


if __name__=='__main__':
    if sys.platform.startswith('linux') and not os.environ.get('NECTO_CURVE_PROCESS_NAMED'):
        environment=dict(os.environ,NECTO_CURVE_PROCESS_NAMED='1')
        environment['PYTHONPATH']=os.pathsep.join(dict.fromkeys([str(ROOT),str(ROOT/'code/src')]+[p for p in sys.path if p and Path(p).is_absolute()]))
        os.execve(sys.executable,['NecTo-Curve','-m','reproduction.infer_learning_curve',*sys.argv[1:]],environment)
    sys.exit(main())
