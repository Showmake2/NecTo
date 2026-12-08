"""Portable entry points for the frozen TMol physics workflows."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
REPOSITORY=HERE.parents[1]

def need(ok,message):
    if not ok: raise ValueError(message)

def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def read(path):
    path=Path(path)
    with (gzip.open(path,'rt',encoding='utf-8-sig') if path.suffix=='.gz' else path.open(encoding='utf-8-sig')) as stream:
        return json.load(stream)

def put(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.pending')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module

def verify_sources():
    manifest=read(HERE/'source/source_manifest.json')
    for relative,record in manifest['files'].items():
        need(sha(HERE/'source'/relative)==record['sha256'],'Frozen source differs: '+relative)
    profile=read(HERE/'profile.json')
    need(sha(HERE/'assets/binding_batch_plan.json.gz')==profile['binding_plan_sha256'],'Binding batch plan changed')
    need(sha(HERE/'assets/frozen_context_hashes.json')==profile['context_hashes_sha256'],'Frozen prepared-coordinate identity changed')
    return profile

def named_process(work):
    """Name the actual executable as well as argv0/comm, preserving the venv."""
    need(sys.platform.startswith('linux'),'Physical TMol reproduction uses Linux')
    executable=Path('/proc/self/exe').resolve()
    if not executable.name.startswith('NecTo'):
        binary=work/'runtime/bin/NecToTMolRaw';binary.parent.mkdir(parents=True,exist_ok=True)
        if not binary.exists() or sha(binary)!=sha(executable):
            temporary=binary.with_suffix('.pending');shutil.copyfile(executable,temporary)
            temporary.chmod(0o755);os.replace(temporary,binary)
        environment=dict(os.environ,PYTHONHOME=sys.base_prefix,
                         PYTHONPATH=os.pathsep.join(str(Path(x or os.getcwd()).resolve()) for x in sys.path))
        os.execve(binary,[str(binary),str(Path(__file__).resolve()),*sys.argv[1:]],environment)
    ctypes.CDLL(None).prctl(15,b'NecToTMolRaw',0,0,0)
    proc=Path('/proc/self')
    receipt=dict(pid=os.getpid(),start_ticks=(proc/'stat').read_text().rsplit(')',1)[1].split()[19],
                 argv0=(proc/'cmdline').read_bytes().split(b'\0')[0].decode(),
                 comm=(proc/'comm').read_text().strip(),executable=str(executable),
                 slurm_job_id=os.environ.get('SLURM_JOB_ID'),execution='Slurm' if os.environ.get('SLURM_JOB_ID') else 'explicit local workstation')
    need(Path(receipt['argv0']).name.startswith('NecTo') and receipt['comm'].startswith('NecTo'),'Process identity failed')
    put(work/'runtime/startups'/f'{os.getpid()}.json',receipt)

def gpu_gate(repository,device):
    import torch
    need(device=='cuda:0','The frozen mutation protocol uses one CUDA device, cuda:0')
    need(torch.cuda.is_available() and torch.cuda.device_count()==1,'Expose exactly one CUDA device')
    torch.cuda.set_device(0);torch.empty(1,device=device);torch.cuda.synchronize()
    sys.path.insert(0,str(repository/'code/src'))
    from necto.process import verify_gpu_process_name
    return verify_gpu_process_name()

def batch_key(identifiers,split_path):
    return hashlib.sha256(json.dumps({'unit_ids':identifiers,'split_path':split_path},sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

def terminal_batches(batches,plan,order=None):
    """Recreate archived failure branches before any new physical calculation."""
    failed={x['batch_key']:x['ids'] for x in plan['failed_nodes']};seen=set();leaves=[]
    def visit(ids,path):
        key=batch_key(ids,path)
        if key in failed:
            need(failed[key]==ids,'Archived failed-node membership differs');seen.add(key)
            if len(ids)>1:
                cut=len(ids)//2;visit(ids[:cut],path+'L');visit(ids[cut:],path+'R');return
            repair=True
        else:repair=False
        leaves.append(dict(unit_ids=ids,split_path=path,batch_key=key,repair=repair))
    for index in (range(len(batches)) if order is None else order):visit(batches[index]['unit_ids'],'')
    need(seen==set(failed),'A frozen failed branch is not reachable from the base layout')
    need(sum(x['repair'] for x in leaves)==plan['original_repaired_singletons'],'Repair-member count differs')
    return leaves

def owned_paths(work,*paths):
    for path in paths:
        need(Path(path).resolve().is_relative_to(work),'Writable path escapes its work directory: '+str(path))

def work_paths(args):
    repository=Path(args.repository).resolve();work=Path(args.work).resolve()
    need((repository/'data/paper/result_02').is_dir(),'Expected a complete NecTo-main repository')
    frozen=(repository/'data').resolve()
    need(not work.is_relative_to(frozen) and not frozen.is_relative_to(work),'Work directory must be separate from the frozen data tree')
    if work.is_relative_to(repository):
        parts=work.relative_to(repository).parts
        need(parts and parts[0] in ('output','.runtime'),'Use a separate work directory or a directory under repository/output')
    work.mkdir(parents=True,exist_ok=True)
    writable=('runtime','runtime/bin','runtime/startups','code','code/prepare','code/atom_export','code/atom_export/upstream',
              'inputs','inputs/stability','inputs/binding','cache','cache/metadata','cache/gpu_references','cache/atom_extension',
              'outputs','outputs/atoms','outputs/events','outputs/contacts','outputs/closure','outputs/official_pair_references',
              'receipts','receipts/structures','logs','results','metrics','compile_cache','cache_home')
    owned_paths(work,*(work/name for name in writable))
    return repository,work

def prepare2(args):
    repository,work=work_paths(args);verify_sources()
    for task in ('stability','binding'):
        target=work/'inputs'/task
        manifest=repository/'data/paper/result_02/inference'/task/'scoring_manifest.json.gz'
        if target.exists():
            receipt=read(target/'preparation_receipt.json')
            need(receipt['all_units_ready'] and receipt['manifest_sha256']==sha(manifest)
                 and receipt['units_sha256']==sha(target/'units.jsonl'),'Existing prepared-input identity differs')
        else:
            subprocess.run([sys.executable,str(HERE/'source/figure2/NecTo_prepare_tmol.py'),
                            '--root',str(repository),'--out',str(target),'--task',task],check=True)
        expected=read(HERE/'assets/frozen_context_hashes.json')['contexts'][task]
        contexts=read(target/'contexts.json')
        identity=lambda x:(x['context_id'],x['context_key'],x['pdb_sha256'])
        need(list(map(identity,contexts))==list(map(identity,expected)),'Regenerated TMol coordinate contexts differ from the original run')
        for row in contexts:need(sha(row['pdb_path'])==row['pdb_sha256'],'Prepared complex PDB bytes changed')
        artifact=target/'portable_geometry_files.json'
        if artifact.exists():
            for row in read(artifact):need(sha(target/row['path'])==row['sha256'],'Prepared geometry changed: '+row['path'])
        else:
            put(artifact,[dict(path=p.relative_to(target).as_posix(),sha256=sha(p)) for p in sorted((target/'contexts').glob('*.pdb'))])

def layout(base,units,profile,output):
    batches=list(base.request_batches(units,profile['max_variants'],profile['residue_budget']))
    value=[dict(index=i,unit_ids=[x['id'] for x in batch]) for i,batch in enumerate(batches)]
    base.write_json(output,value)
    need(sha(output)==profile['batch_layout_sha256'],'Rebuilt batch membership/order differs from the original run')
    return batches,value

def infer2(args):
    repository,work=work_paths(args);profile=verify_sources();named_process(work)
    need(os.environ.get('SLURM_JOB_ID') or args.execution=='local','Use one Slurm allocation, or explicitly select --execution local')
    prepare2(args)
    put(work/'runtime/gpu_gate.json',gpu_gate(repository,args.device))
    base=load(HERE/'source/figure2/NecTo_tmol_worker.py','NecToTMolFrozenBase')
    repair=load(HERE/'source/figure2/NecTo_tmol_repair.py','NecToTMolFrozenRepair')
    plan=read(HERE/'assets/binding_batch_plan.json.gz')
    for task,label in (('stability','folding'),('binding','binding')):
        if args.task not in ('all',label):continue
        input_file=work/'inputs'/task/'units.jsonl'
        with input_file.open(encoding='utf-8-sig') as stream:units=[json.loads(line) for line in stream if line.strip()]
        registered=profile[label]
        need(len(units)==registered['source_ids'] and len({x['id'] for x in units})==len(units)
             and all(x['task']==task and x['status']=='ready' for x in units),'Incomplete prepared input roster')
        output=work/'results'/task;output.mkdir(parents=True,exist_ok=True)
        owned_paths(work,output,output/'predictions',output/'protocol.json',output/'batch_layout.json',output/'progress.json',output/'COMPLETE.json')
        batches,original_layout=layout(base,units,registered,output/'batch_layout.json')
        order=base.execution_indices(len(batches))
        if task=='binding':leaves=terminal_batches(original_layout,plan,order)
        else:leaves=[dict(unit_ids=original_layout[i]['unit_ids'],split_path='',batch_key=batch_key(original_layout[i]['unit_ids'],''),repair=True) for i in order]
        contract=dict(base.PROTOCOL,input_manifest_sha256=sha(input_file),max_variants=registered['max_variants'],
                      residue_budget=16000,cuda_graph=True,worker_sha256=sha(HERE/'source/figure2/NecTo_tmol_worker.py'),
                      portable_driver_sha256=sha(__file__),repair_worker_sha256=sha(HERE/'source/figure2/NecTo_tmol_repair.py'),
                      replay='Original batch order and terminal failure branches; original base scorer except the archived 21 binding failures; folding repair scorer')
        protocol_path=output/'protocol.json'
        if protocol_path.exists():need(read(protocol_path)==contract,'Existing physics output belongs to another contract')
        else:put(protocol_path,contract)
        protocol_hash=base.object_hash(contract);by_id={x['id']:x for x in units};scorers={}
        for number,leaf in enumerate(leaves):
            chosen=[by_id[x] for x in leaf['unit_ids']]
            paths=[base.result_path(output,x) for x in chosen]
            if all(base.assert_completed(p,u,protocol_hash) for p,u in zip(paths,chosen)):continue
            kind='repair' if leaf['repair'] else 'base'
            if kind not in scorers:scorers[kind]=(repair.RepairScorer if kind=='repair' else base.Scorer)(args.device,args.threads,True)
            records={x['id']:[] for x in chosen}
            seeds=[(x+int(leaf['batch_key'][:8],16))%(2**31-1) for x in base.PROTOCOL['trajectory_seeds']]
            for seed in seeds:
                values=scorers[kind].score(chosen,seed)
                for unit in chosen:records[unit['id']].append(values[unit['id']])
            for path,unit in zip(paths,chosen):
                values=records[unit['id']]
                base.write_json(path,dict(status='complete',id=unit['id'],context_id=unit['context_id'],task=task,
                    protocol_sha256=protocol_hash,batch_key=leaf['batch_key'],batch_size=len(chosen),trajectories=values,
                    score=math.fsum(x['score'] for x in values)/3,ddg=math.fsum(x['ddg'] for x in values)/3,
                    original_split_path=leaf['split_path'],scorer=kind,completed_utc=base.utcnow()))
            put(output/'progress.json',dict(terminal_batches_complete=number+1,terminal_batches=len(leaves),source_ids=len(units),full_cohort=False))
        need(all(base.assert_completed(base.result_path(output,x),x,protocol_hash) for x in units),'Incomplete physical prediction roster')
        put(output/'COMPLETE.json',dict(status='complete',source_ids=len(units),protocol_sha256=protocol_hash,
                                       batch_layout_sha256=sha(output/'batch_layout.json'),archived_terminal_batch_seeds_preserved=True))
        evaluate2(repository,work,label)

def evaluate2(repository,work,task):
    evaluator=load(HERE/'source/figure2/NecTo_evaluate_tmol_selected_guard.py','NecToTMolFinalEvaluator')
    original=Path('/cluster/data/hushantong/ProteinPotts/tmol_fig2_20261205/inputs/stability')
    evaluator.Path=lambda value: work/'inputs/stability' if str(value)==str(original) else Path(value)
    arguments=SimpleNamespace(root=repository,results=work/'results',output=work/'metrics',task=task)
    coverage=dict(task=task,status='validating',full_cohort=False,metrics_generated=False)
    evaluator.run(arguments,coverage)

def local_execution_adapter(text):
    """Change only operational guards and receipt access in a generated copy."""
    direct='os.environ["SLURM_JOB_ID"]'
    need(text.count(direct)==1,'Unexpected Slurm receipt access in frozen source')
    text=text.replace(direct,'os.environ.get("SLURM_JOB_ID")')
    condition='os.environ.get("SLURM_JOB_ID") or os.environ.get("NECTO_TMOL_LOCAL_EXECUTION") == "1"'
    before='if not os.environ.get("SLURM_JOB_ID"):'
    assertion='require(os.environ.get("SLURM_JOB_ID"),'
    need(text.count(before)+text.count(assertion)==1,'Unexpected cluster execution guard')
    return text.replace(before,'if not ('+condition+'):').replace(assertion,'require('+condition+',')

def structure_locator_hash_adapter(text,structure_sha256):
    original='0ef3dcaeff958ee84d0f6db385667d6d9b45eb3c210f2e063ef30f94f8302471'
    need(text.count(original)==1,'Unexpected original structure-locator fingerprint')
    return text.replace(original,structure_sha256)

def stage4(repository,work,execution):
    import csv
    source=repository/'data/paper/result_04/tmol'
    need(not (work/'code').exists(),'Refusing to overwrite a pre-existing work/code tree without its staging receipt')
    shutil.copytree(HERE/'source/figure4',work/'code')
    (work/'inputs').mkdir(exist_ok=True)
    for path in (source/'inputs').iterdir():
        if path.is_file():
            destination=work/'inputs'/path.name;owned_paths(work,destination);shutil.copyfile(path,destination)
    for folder in ('logs','cache','outputs','receipts'):(work/folder).mkdir(exist_ok=True)
    path=work/'inputs/structures.csv'
    with path.open(encoding='utf-8-sig',newline='') as stream:reader=csv.DictReader(stream);rows=list(reader);fields=reader.fieldnames
    for row in rows:
        original=Path(row['remote_path']);resolved=original if original.is_absolute() else repository/original
        need(resolved.is_file() and sha(resolved)==row['coordinate_sha256'],'Original PDB bytes unavailable: '+row['pdb'])
        for field in ('remote_path','local_path','archive_path'):row[field]=str(resolved)
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(rows)
    contract=read(work/'inputs/contract.json');contract['outputs']['structures']['sha256']=sha(path)
    inventory=read(repository/'release_manifest.json')['files'];by_sha={}
    for row in inventory:by_sha.setdefault(row['sha256'],[]).append(repository/row['path'])
    for refs in contract['necto_reference']['sources'].values():
        for record in refs.values():
            candidates=by_sha.get(record['sha256'],[])
            match=next((p for p in candidates if p.is_file() and sha(p)==record['sha256']),None)
            need(match is not None,'Original NecTo NPZ reference is unavailable: '+record['sha256'])
            record['path']=str(match)
    put(work/'inputs/contract.json',contract)
    # Adapt only output containment and the author-cluster execution guard in
    # the generated work copy. Original scientific sources stay byte-identical.
    impl=work/'code/prepare/NecTo_prepare_fig4_impl.py';text=impl.read_text(encoding='utf-8')
    old='REMOTE_ROOT = Path("/cluster/data/hushantong/ProteinPotts/tmol_fig4_20261208")'
    need(text.count(old)==1,'Unexpected preparation path guard')
    text=text.replace(old,'REMOTE_ROOT = Path('+repr(str(work))+')')
    if execution=='local':
        text=local_execution_adapter(text)
    impl.write_text(text,encoding='utf-8')
    audit=work/'code/atom_export/NecTo_audit_fig4_atoms.py'
    audit_text=structure_locator_hash_adapter(audit.read_text(encoding='utf-8'),sha(path))
    if execution=='local':audit_text=local_execution_adapter(audit_text)
    audit.write_text(audit_text,encoding='utf-8')
    put(work/'receipts/portable_path_adaptations.json',dict(original_preparer_sha256=sha(HERE/'source/figure4/prepare/NecTo_prepare_fig4_impl.py'),
        generated_preparer_sha256=sha(impl),changes=['work-output containment path','explicit local execution capability' if execution=='local' else 'Slurm guard retained'],
        execution_context='explicit local workstation; slurm_job_id remains null' if execution=='local' else 'actual Slurm allocation',
        original_event_auditor_sha256=sha(HERE/'source/figure4/atom_export/NecTo_audit_fig4_atoms.py'),
        generated_event_auditor_sha256=sha(audit),
        original_structure_locator_sha256='0ef3dcaeff958ee84d0f6db385667d6d9b45eb3c210f2e063ef30f94f8302471',
        generated_structure_locator_sha256=sha(path),
        portable_driver_sha256=sha(__file__),execution=execution,
        scientific_energy_code_changed=False,structure_source_ids_and_sha256_unchanged=True,
        source_manifest_sha256=sha(HERE/'source/source_manifest.json'),
        files=[dict(path=p.relative_to(work).as_posix(),sha256=sha(p)) for folder in ('code','inputs') for p in sorted((work/folder).rglob('*')) if p.is_file()]))

def check_staging_identity(adaptation,execution):
    need(adaptation.get('portable_driver_sha256')==sha(__file__) and adaptation.get('execution')==execution,
         'Staged driver/execution identity differs; preserve this run and select a new work directory')
    need(adaptation['source_manifest_sha256']==sha(HERE/'source/source_manifest.json'),'Staged source version differs')

def child(work,args,name):
    environment=dict(os.environ,NECTO_TMOL_ATOM_CACHE_DIR=str(work/'cache/atom_extension'),
                     PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (work/'logs'/(name+'.out')).open('a') as out,(work/'logs'/(name+'.err')).open('a') as err:
        subprocess.run([sys.executable,str(__file__),'_script',*map(str,args)],env=environment,stdout=out,stderr=err,check=True)

def run4(args):
    repository,work=work_paths(args);verify_sources();named_process(work)
    need(os.environ.get('SLURM_JOB_ID') or args.execution=='local','Use one CPU Slurm allocation, or explicitly select --execution local')
    if args.execution=='local':os.environ['NECTO_TMOL_LOCAL_EXECUTION']='1'
    if not (work/'receipts/portable_path_adaptations.json').exists():stage4(repository,work,args.execution)
    adaptation=read(work/'receipts/portable_path_adaptations.json')
    check_staging_identity(adaptation,args.execution)
    for row in adaptation['files']:need(sha(work/row['path'])==row['sha256'],'A staged source/input changed: '+row['path'])
    if not (work/'cache/prepare_receipt.json').exists():
        child(work,[work/'code/prepare/NecTo_prepare_fig4.py','--task-root',work,'--atom-names-json',work/'inputs/atom_slot_names.json',
                    '--allow-mse-as-met','--complete-missing-context','--optimize-h-only','--h-only-seed','42'],'prepare')
    need(read(work/'cache/prepare_receipt.json')['complete'],'Incomplete198-structure preparation')
    import csv
    with (work/'inputs/contacts.csv').open() as stream:pdbs=sorted({row['pdb'] for row in csv.DictReader(stream)})
    need(len(pdbs)==197,'Frozen contact-bearing structure roster differs')
    def score(pdb):
        receipt=work/'receipts/structures'/(pdb+'.json')
        if receipt.exists() and read(receipt).get('status')=='complete':return
        child(work,[work/'code/NecTo_tmol_fig4_worker.py','--root',work,'--pdb',pdb],'score_'+pdb)
    workers=min(args.workers,24,max(1,int(os.environ.get('SLURM_CPUS_PER_TASK',str(args.workers)))-2))
    with ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(score,pdbs))
    child(work,[work/'code/NecTo_tmol_fig4_aggregate.py','--root',work],'aggregate')
    need(read(work/'receipts/COMPLETE.json')['status']=='complete','Final atom audit did not complete')

def main():
    if len(sys.argv)>1 and sys.argv[1]=='_script':
        path=Path(sys.argv[2]).resolve();sys.path.insert(0,str(path.parent));sys.argv=[str(path),*sys.argv[3:]]
        runpy.run_path(str(path),run_name='__main__');return
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('verify-source')
    for command in ('prepare2','infer2','run4'):
        p=sub.add_parser(command);p.add_argument('--repository',default=str(REPOSITORY));p.add_argument('--work',required=True)
        if command!='prepare2':p.add_argument('--execution',choices=('slurm','local'),default='slurm')
        if command=='infer2':
            p.add_argument('--task',choices=('all','folding','binding'),default='all');p.add_argument('--device',default='cuda:0');p.add_argument('--threads',type=int,default=2)
        if command=='run4':p.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.command=='verify-source':print(json.dumps(dict(status='passed',profile=verify_sources(),physics_executed=False)))
    else:globals()[args.command](args)

if __name__=='__main__':main()
