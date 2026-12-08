"""CPU-only full evaluation recovery, independent arithmetic, atomic publication."""
from pathlib import Path
import json,hashlib,subprocess,os,datetime,csv,math,shutil,ctypes
R=Path('/cluster/data/hushantong/ProteinPotts/tmol_fig2_20261205')
J=os.environ['SLURM_JOB_ID'];F=R/'receipts/final_evaluation_20261208';F.mkdir(parents=True,exist_ok=True)
ctypes.CDLL(None).prctl(15,b'NecToTMolEval',0,0,0)
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
    t=p.with_name(p.name+'.tmp.'+str(os.getpid()));t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def load(p):return json.loads(p.read_text())
def state(stage,**details):
    v=dict(stage=stage,status='running',utc=utc(),job_id=J,scientific_job_id='149896',gpu_count=0,**details)
    save(F/'run_state.json',v);print(json.dumps(v),flush=True)
try:
    before={p.name:sha(p) for p in (R/'metrics/binding').iterdir() if p.is_file()}
    save(F/'binding_files_before.json',before)
    for p in [R/'receipts/run_state.json',R/'metrics/folding/coverage.json']:
        target=F/('original_'+p.parent.name+'_'+p.name)
        if p.exists() and not target.exists():shutil.copy2(p,target)
    workers=[load(R/f'results/stability/status_shard{i}.json') for i in range(3)]
    assert sum(v['complete'] for v in workers)==370451 and all(v['failed']==0 and v['processed_batches']==v['scheduled_batches'] for v in workers)
    preservation=load(R/'receipts/fold_resume_149896/preservation_verified.json')
    assert preservation['count']==43279 and preservation['all_original_bytes_unchanged']
    state('full_prediction_validation',expected_predictions=370451)
    output=R/'metrics/final_evaluation_20261208'
    evaluator=R/'code/final_evaluation_20261208/NecTo_evaluate_tmol_selected_guard.py'
    assert sha(evaluator)=='9ad8e95d863874bba8b96192e75dde6ba55ced788e3a7ee924d364e7d2e50b39'
    args=[str(R/'env/bin/NecToTMol'),'-u',str(evaluator),'--root','/cluster/data/hushantong/NecTo-main','--results',str(R/'results'),'--output',str(output),'--task','folding']
    subprocess.run(args,check=True)
    cov=load(output/'folding/coverage.json')
    assert cov['status']=='complete' and cov['full_cohort'] and cov['metrics_generated'] and cov['full_prediction_coverage']
    assert cov['successful_prediction_ids']==370451 and cov['missing_prediction_ids']==0 and cov['invalid_files']==0 and cov['duplicate_prediction_ids']==0 and cov['unexpected_prediction_ids']==0
    assert cov['evaluated_observations']==366334 and cov['evaluated_backgrounds']==664
    state('independent_weighted_recalculation')
    focused=[]; audits={}
    for task,directory,n,bg in [('folding',output/'folding',366334,664),('binding',R/'metrics/binding',5089,255)]:
        with (directory/'comparison.csv').open() as h:summary={v['method']:v for v in csv.DictReader(h)}
        with (directory/'per_background.csv').open() as h:rows=list(csv.DictReader(h))
        sets=[];weights=[];audit=[]
        for method in ['NecTo','FoldX','TMol-local-FastRelax']:
            selected=[r for r in rows if r['method']==method]
            assert len(selected)==bg and len({r['background'] for r in selected})==bg
            weight={r['background']:int(r['n']) for r in selected};assert sum(weight.values())==n
            value=math.fsum(int(r['n'])*float(r['SPCC']) for r in selected)/n
            expected=float(summary[method]['weighted_SPCC']);assert abs(value-expected)<1e-12
            sets.append(set(weight));weights.append(weight)
            focused.append(dict(task=task,method=method,weighted_SPCC=value,backgrounds=bg,observations=n))
            audit.append(dict(method=method,weighted_SPCC=value,reported=expected,difference=value-expected))
        assert sets[0]==sets[1]==sets[2] and weights[0]==weights[1]==weights[2]
        audits[task]=dict(backgrounds=bg,observations=n,same_backgrounds_and_weights=True,independent_results=audit)
    assert before=={p.name:sha(p) for p in (R/'metrics/binding').iterdir() if p.is_file()},'Previously accepted binding outputs changed'
    save(F/'independent_weighted_recalculation.json',audits)
    save(F/'focused_comparison.json',focused)
    target=R/'metrics/folding';staging=R/('metrics/folding.validated.'+J)
    assert not staging.exists();shutil.copytree(output/'folding',staging)
    if target.exists():
        assert not load(target/'coverage.json').get('full_cohort',False),'Canonical folding result already exists; inspect instead of overwrite'
        target.rename(F/'original_blocked_folding_directory')
    staging.rename(target)
    receipt=dict(status='complete',utc=utc(),job_id=J,scientific_job_id='149896',scientific_predictions=370451,scientific_failures=0,
                 full_cohort=True,all_original_43279_bytes_unchanged=True,source_mapping_guard_repaired=True,
                 scoring_or_cohort_changed=False,raw_scientific_predictions_modified=False,binding_original_hashes_unchanged=True,
                 evaluation_command=args,independent_recalculation=audits,
                 formal_output=str(target),output_files={p.name:sha(p) for p in target.iterdir() if p.is_file()})
    save(F/'COMPLETE.json',receipt)
    final_state=dict(stage='accepted',status='complete',utc=utc(),job_id=J,scientific_job_id='149896',gpu_count=0,
                     evaluated_tasks=['folding','binding'],receipt=str(F/'COMPLETE.json'))
    save(F/'run_state.json',final_state);save(R/'receipts/run_state.json',final_state)
    print(json.dumps(dict(stage='accepted',focused_comparison=focused,receipt=str(F/'COMPLETE.json'))),flush=True)
except BaseException as e:
    state('requires_recovery',error=repr(e));raise
