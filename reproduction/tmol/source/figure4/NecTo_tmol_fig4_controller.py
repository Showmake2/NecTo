"""One Slurm allocation: build, prepare, reconcile, full-score and aggregate."""
from pathlib import Path
import concurrent.futures,csv,ctypes,hashlib,json,os,shutil,socket,subprocess,sys,time,traceback

R=Path('/cluster/data/hushantong/ProteinPotts/tmol_fig4_20261208')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=2,default=str));os.replace(tmp,path)
def phase(run,name,argv):
    write(R/'receipts/state.json',{'status':'running','phase':name,'run':str(run),'utc_epoch':time.time()})
    with (run/'logs'/f'{name}.out').open('w') as o,(run/'logs'/f'{name}.err').open('w') as e:
        result=subprocess.run(argv,stdout=o,stderr=e,cwd=run)
    if result.returncode:raise RuntimeError(f'{name} failed with code {result.returncode}')
def score(run,pdb):
    phase_name='score_'+pdb
    with (run/'logs'/f'{phase_name}.out').open('w') as o,(run/'logs'/f'{phase_name}.err').open('w') as e:
        p=subprocess.run([sys.executable,'-u',str(run/'code/NecTo_tmol_fig4_worker.py'),'--root',str(run),'--pdb',pdb],stdout=o,stderr=e,cwd=run)
    return pdb,p.returncode

def attempt(index):
    source={str(p.relative_to(R/'code')):sha(p) for p in sorted((R/'code').rglob('*')) if p.is_file() and '__pycache__' not in str(p)}
    digest=hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()
    run=R/'attempts'/f'{index:03d}_{digest[:12]}'
    run.mkdir(parents=True,exist_ok=False)
    shutil.copytree(R/'code',run/'code',ignore=shutil.ignore_patterns('__pycache__'))
    (run/'inputs').symlink_to(R/'inputs',target_is_directory=True)
    for folder in ['logs','cache','outputs','receipts']:(run/folder).mkdir()
    write(run/'receipts/code_manifest.json',source)
    print(json.dumps({'attempt':str(run),'code_sha256':digest}),flush=True)
    build='import sys;from pathlib import Path;sys.path.insert(0,str(Path.cwd()/"code/atom_export"));from official_reference import build_official_reference;build_official_reference(Path("'+str(R/'cache/atom_extension')+'"))'
    phase(run,'compile',[sys.executable,'-u','-c',build])
    phase(run,'prepare',[sys.executable,'-u',str(run/'code/prepare/NecTo_prepare_fig4.py'),'--task-root',str(run),'--atom-names-json',str(run/'inputs/atom_slot_names.json'),'--allow-mse-as-met','--complete-missing-context','--minimize-modeled-atoms','--optimize-h-only','--h-only-seed','42'])
    receipts=list((run/'cache').glob('*receipt*.json'))
    if not receipts:raise RuntimeError('Preparation receipt not found')
    prepared=[json.loads(p.read_text()) for p in receipts]
    if not any(p.get('complete') is True for p in prepared):raise RuntimeError('Complete 198-structure input preparation not accepted')
    if os.environ.get('SLURM_JOB_GPUS','').strip():
        gpu_argv=['env','-u','CUDA_VISIBLE_DEVICES','srun','--overlap','--exact','--ntasks=1','--cpus-per-task=4','--gres=gpu:1',
                  sys.executable,'-u',str(run/'code/atom_export/NecTo_tmol_fig4_gpu_reference.py'),'--root',str(run),
                  '--tool-pythonpath',str(R/'cache/tools/python')]
        phase(run,'gpu_reference',gpu_argv)
        if not (run/'receipts/gpu_reference_complete.json').exists():raise RuntimeError('Complete GPU reference receipt missing')
    with (run/'inputs/contacts.csv').open() as f:contacts=list(csv.DictReader(f))
    bypdb={}
    for row in contacts:bypdb.setdefault(row['pdb'],set()).add(row['class_id'])
    # Greedy coverage chosen from frozen labels, before viewing physical scores.
    missing=set(r['class_id'] for r in contacts);pilot=[]
    while missing:
        pdb=max(sorted(bypdb),key=lambda p:len(bypdb[p]&missing));pilot.append(pdb);missing-=bypdb[pdb]
    write(run/'receipts/preflight_members.json',{'pdbs':pilot,'selection':'greedy coverage of all six frozen contact classes, before scoring'})
    for pdb in pilot:
        if score(run,pdb)[1]:raise RuntimeError('Physical reconciliation preflight failed for '+pdb)
    write(R/'receipts/state.json',{'status':'running','phase':'full_scoring','run':str(run),'completed':len(pilot),'total':len(bypdb)})
    failed=[];completed=len(pilot)
    workers=max(1,min(24,int(os.environ.get('SLURM_CPUS_PER_TASK','8'))-2))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(score,run,p):p for p in sorted(bypdb) if p not in pilot}
        for future in concurrent.futures.as_completed(pending):
            pdb,code=future.result();completed+=1
            if code:failed.append(pdb)
            write(R/'receipts/state.json',{'status':'running','phase':'full_scoring','run':str(run),'completed':completed,'total':len(bypdb),'failed_structures':failed,'utc_epoch':time.time()})
            print(json.dumps({'pdb':pdb,'exit':code,'completed':completed,'total':len(bypdb)}),flush=True)
    if failed:raise RuntimeError('Complete scoring failed for '+','.join(failed))
    phase(run,'aggregate',[sys.executable,'-u',str(run/'code/NecTo_tmol_fig4_aggregate.py'),'--root',str(run)])
    receipt=json.loads((run/'receipts/COMPLETE.json').read_text());receipt.update(run=str(run),job_id=os.environ.get('SLURM_JOB_ID'),code_sha256=digest)
    write(R/'receipts/COMPLETE.json',receipt);write(R/'receipts/state.json',receipt)

def main():
    ctypes.CDLL(None).prctl(15,b'NecToF4Control',0,0,0)
    for d in ['logs','cache','tmp','control','receipts','attempts']:(R/d).mkdir(parents=True,exist_ok=True)
    os.environ['NECTO_TMOL_ATOM_CACHE_DIR']=str(R/'cache/atom_extension')
    os.environ['MPLCONFIGDIR']=str(R/'cache/matplotlib')
    write(R/'receipts/launch.json',{'job_id':os.environ.get('SLURM_JOB_ID'),'host':socket.gethostname(),'pid':os.getpid(),
        'start_ticks':Path('/proc/self/stat').read_text().split()[21],'comm':Path('/proc/self/comm').read_text().strip(),
        'argv':sys.argv,'cpu_allocation':os.environ.get('SLURM_CPUS_PER_TASK'),'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),
        'python':sys.executable,'prefix':sys.prefix,'inputs':{p.name:sha(p) for p in (R/'inputs').iterdir() if p.is_file()}})
    prior=[int(p.name.split('_')[0]) for p in (R/'attempts').iterdir() if p.is_dir() and p.name.split('_')[0].isdigit()]
    first=max(prior,default=0)+1
    for index in range(first,first+11):
        try:attempt(index);return
        except Exception:
            failure=time.time();error=traceback.format_exc();print(error,flush=True)
            write(R/'receipts/state.json',{'status':'engineering_hold','attempt':index,'failure_epoch':failure,'traceback':error})
            # Preserve the original allocation while an authorised recoverable
            # API/compiler issue is fixed. Every retry is a fresh code snapshot.
            retry=R/'control/retry.json'
            for _ in range(180):
                if retry.exists() and retry.stat().st_mtime>failure:break
                time.sleep(10)
            else:raise RuntimeError('No repair receipt in 30 minutes; raw evidence preserved')
    raise RuntimeError('Repair attempt limit reached')

if __name__=='__main__':main()
