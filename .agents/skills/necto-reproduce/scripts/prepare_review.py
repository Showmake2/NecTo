"""Prepare reviewer-local plans/configs. No installation, downloads or model execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[4]
REQUIRED = {
    'NecTo': [],
    'ProteinMPNN': ['source_dir','checkpoint'],
    'PottsMPNN': ['source_dir','checkpoint'],
    'COORDinator': ['source_dir','checkpoint'],
    'Caliby': ['source_dir','checkpoint'],
    'ESM-2': ['weights'], 'ESM-1v': ['weights'], 'ESM-IF1': ['weight'],
    'SaProt': ['model_dir','foldseek'],
    'ProSST-4096': ['model_dir','source_dir'], 'MIF': ['weight','source_dir'],
    'Pythia': ['source_dir','weights'],
    'StructureDCA': ['source_root','input_assets'],
    'VenusREM': ['source_root','model_root','quantizer_checkpoint','cluster_root','msas'],
    'FoldX': ['binary','rotabase'],
    'FAMPNN': ['source_root','checkpoint'],
    'CarbonDesign': ['source_root','checkpoint','esm_checkpoint'],
}
PATH_KEYS = {'source_dir','source_root','checkpoint','weight','model_dir','model_root',
    'model_hparams','foldseek','binary','rotabase','quantizer_checkpoint','cluster_root',
    'esm_checkpoint','score_config','model_config','data_config','path','msa_path',
    'coefficients_path','cache_dir','scratch_dir'}
DIRECTORIES = {'source_dir','source_root','model_dir','model_root','cluster_root'}
WRITABLE_PATHS = {'cache_dir','scratch_dir'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def read(path):
    value=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(value,dict):raise ValueError('Expected a JSON object: '+str(path))
    return value


def put(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.write('\n')


def path_value(value,base):
    path=Path(value).expanduser()
    return str((base/path).resolve() if not path.is_absolute() else path.resolve())


def normalize(value,base,key=''):
    # Provenance describes the source, including historical paths or URLs;
    # it must not be rewritten as a reviewer-local executable asset path.
    if key=='provenance':return value
    if isinstance(value,dict):return {k:normalize(v,base,k) for k,v in value.items()}
    if isinstance(value,list):return [normalize(v,base,'weight' if key=='weights' else key) for v in value]
    if isinstance(value,str) and key in PATH_KEYS:return path_value(value,base) if value.strip() else value
    return value


def check_paths(value,issues,key=''):
    if key=='provenance':return
    if key in PATH_KEYS and value is not None and not isinstance(value,str):
        issues.append('Asset path '+key+' must be a string');return
    if isinstance(value,dict):
        for k,v in value.items():check_paths(v,issues,k)
    elif isinstance(value,list):
        for v in value:check_paths(v,issues,'weight' if key=='weights' else key)
    elif isinstance(value,str) and key in PATH_KEYS:
        if not value.strip():issues.append('Empty asset path: '+key);return
        if key in WRITABLE_PATHS:return
        valid=Path(value).is_dir() if key in DIRECTORIES else Path(value).is_file()
        if not valid:issues.append('Missing '+key+': '+value)


def check_msa_config(method,config,issues):
    if method not in ('VenusREM','StructureDCA'):return
    mapping=config.get('msas' if method=='VenusREM' else 'input_assets')
    if not isinstance(mapping,dict) or not mapping:
        issues.append('Genuine input-specific MSA mapping is absent');return
    def hash_present(value):
        return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdefABCDEF' for c in value)
    for key,entry in mapping.items():
        prefix='MSA '+str(key)+': '
        if not hash_present(key):issues.append(prefix+'mapping key must be the registered sequence/input SHA256')
        if not isinstance(entry,dict):issues.append(prefix+'entry must be an object');continue
        path_key,hash_key=('path','sha256') if method=='VenusREM' else ('msa_path','msa_sha256')
        if not isinstance(entry.get(path_key),str) or not entry[path_key]:issues.append(prefix+path_key+' is required')
        if not hash_present(entry.get(hash_key)):issues.append(prefix+hash_key+' must record the actual file SHA256')
        provenance=entry.get('provenance')
        if not isinstance(provenance,dict) or not provenance or provenance.get('synthetic'):
            issues.append(prefix+'genuine search/database provenance is required')
        if method=='StructureDCA':
            coefficients=entry.get('coefficients_path')
            valid_coefficients=isinstance(coefficients,str) and bool(coefficients.strip())
            if coefficients is not None and not valid_coefficients:
                issues.append(prefix+'coefficients_path must be a nonempty string')
            if not config.get('allow_fit',False) and not valid_coefficients:
                issues.append(prefix+'registered coefficients required when allow_fit is false')
            if valid_coefficients and (Path(coefficients).exists() or not config.get('allow_fit',False)):
                if not hash_present(entry.get('coefficients_sha256')):
                    issues.append(prefix+'existing fitted coefficients require SHA256')


def plan(args):
    repo=args.repo.resolve();registry=repo/'reproduction/baselines/methods.json'
    catalog=read(registry);available={v['method']:v for v in catalog['methods']}
    roster=['NecTo']
    tasks=('folding','binding') if args.task=='both' else (args.task,)
    for task in tasks:
        for method in catalog['main_figure_rosters'][task]:
            if method not in roster:roster.append(method)
    methods=roster if args.methods=='all' else args.methods.split(',')
    if not methods or len(methods)!=len(set(methods)) or set(methods)-set(roster):
        raise ValueError('Select distinct canonical methods in the requested task roster: '+','.join(roster))
    work=args.workdir.resolve()
    if work.is_relative_to(repo/'data') or work.is_relative_to(repo/'code'):
        raise ValueError('Keep reviewer runtimes outside immutable data/code; use .runtime/reviewer-session')
    work.mkdir(parents=True,exist_ok=False)
    gpu=None
    if shutil.which('nvidia-smi'):
        try:gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.free,memory.total',
            '--format=csv,noheader,nounits'],text=True,timeout=10).strip().splitlines()
        except (OSError,subprocess.SubprocessError):gpu=None
    resources=dict(os=platform.platform(),python=sys.version,python_executable=sys.executable,
        cpu_count=os.cpu_count(),disk_free_bytes=shutil.disk_usage(work).free,gpu_inventory=gpu,
        note='Observed resources, not an environment or model readiness certificate.')
    entries=[];assets={};environments={}
    for method in methods:
        item=available.get(method,{})
        entries.append(dict(method=method,required_config_keys=REQUIRED[method],
            official_entry=item.get('official_entry'),revisions=item.get('revisions',{}),
            weight_pins=[{k:v for k,v in pin.items() if k in ('name','bytes','sha256','url','download_url')}
                         for pin in item.get('weight_asset_pins',[])],
            extra_weight_pin=item.get('new_recovered_weight_identity'),
            setup_reference='.agents/skills/necto-reproduce/references/baseline_setup.md',
            device='cpu' if method in ('COORDinator','StructureDCA','FoldX') else 'choose_after_runtime_check'))
        assets[method]={key:None for key in REQUIRED[method]}
        if method=='NecTo':assets[method]['checkpoint']=str(repo/'code/weights/necto_BB150k.pt')
        if method=='FoldX':assets[method]['license_confirmed']=False
        if method=='StructureDCA':assets[method].update(allow_fit=False,reweight_by_rsa=False,input_assets={})
        if method=='VenusREM':assets[method]['msas']={}
        slug=method.lower().replace('-','_')
        environments[method]=str(work/'envs'/slug/('Scripts/python.exe' if os.name=='nt' else 'bin/python'))
    value=dict(schema='NecTo-reviewer-plan-v1',repo=str(repo),workdir=str(work),task=args.task,
        methods=methods,registry_sha256=sha(registry),resources=resources,method_plans=entries,
        asset_pin_indexes=['reproduction/baselines/methods.json','reproduction/baselines/adapters/sequence/asset_pins.json'],
        labels_required_for_inference=False,model_forward=False,
        stages=['resource_inventory','install_isolated_environments','acquire_and_verify_assets',
                'generate_local_configuration','real_small_forward','CSV_and_receipt_validation'],
        setup_actions_executed=False)
    put(work/'review_plan.json',value);put(work/'assets.local.example.json',{'methods':assets})
    put(work/'environments.local.example.json',{'methods':environments})
    print(json.dumps(dict(plan=str(work/'review_plan.json'),methods=methods,model_forward=False)))
    return 0


def configure(args):
    plan_path=args.plan.resolve();p=read(plan_path);repo=Path(p['repo'])
    if sha(repo/'reproduction/baselines/methods.json')!=p['registry_sha256']:
        raise ValueError('Method registry changed since plan; create a new reviewer plan')
    assets=read(args.assets);assets=assets.get('methods',assets)
    envs=read(args.environments);envs=envs.get('methods',envs)
    configs={};reports={}
    for method in p['methods']:
        issues=[];raw=assets.get(method,{})
        if not isinstance(raw,dict):issues.append('Method assets must be an object');raw={}
        config=normalize({k:v for k,v in raw.items() if k!='python' and v is not None},args.assets.resolve().parent)
        interpreter=envs.get(method)
        if not isinstance(interpreter,str) or not interpreter.strip():
            interpreter=None;issues.append('Python environment is not registered')
        else:
            interpreter=path_value(interpreter,args.environments.resolve().parent)
            if not Path(interpreter).is_file():issues.append('Python executable is absent: '+interpreter)
        for key in REQUIRED[method]:
            if not config.get(key):issues.append('Required asset/config is missing: '+key)
        if method=='NecTo' and not config.get('checkpoint'):config['checkpoint']=str(repo/'code/weights/necto_BB150k.pt')
        for name,count in (('ESM-2',1),('ESM-1v',5),('Pythia',2)):
            if method==name and (not isinstance(config.get('weights'),list) or len(config['weights'])!=count):
                issues.append('Exactly '+str(count)+' native checkpoint member(s) are required')
        if method=='FoldX':
            config['license_confirmed']=config.get('license_confirmed') is True
            if not config['license_confirmed']:issues.append('Reviewer supplied FoldX licence confirmation is required')
        if method=='StructureDCA':
            for option in ('allow_fit','reweight_by_rsa'):
                config.setdefault(option,False)
                if not isinstance(config[option],bool):
                    issues.append(option+' must be a JSON boolean; using false')
                    config[option]=False
        if method in ('COORDinator','StructureDCA','FoldX'):config['device']='cpu'
        check_msa_config(method,config,issues)
        check_paths(config,issues)
        configs[method]=dict(config,python=interpreter)
        reports[method]=dict(file_configuration_present=not issues,issues=issues,
            asset_hash_validation='Required in acquisition records and again by native adapter; not performed by this helper.',
            environment_imports_verified=False,model_forward=False)
    output=args.output.resolve();report=output.with_name(output.name+'.inspection.json')
    if output.is_relative_to(repo/'data') or output.is_relative_to(repo/'code'):
        raise ValueError('Keep local configurations outside immutable data/code')
    if output.exists() or report.exists():raise FileExistsError('Choose a new config output path')
    put(output,dict(schema='NecTo-unified-inference-config-v1',methods=configs))
    put(report,dict(schema='NecTo-reviewer-configuration-inspection-v1',plan_sha256=sha(plan_path),
        config_sha256=sha(output),methods=reports,model_forward=False,
        stage='local path/configuration inspection only; real import and forward still required'))
    gaps=sum(bool(v['issues']) for v in reports.values())
    print(json.dumps(dict(config=str(output),inspection=str(report),methods_with_configuration_gaps=gaps,model_forward=False)))
    return 2 if gaps else 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('plan');p.add_argument('--repo',type=Path,default=REPO)
    p.add_argument('--task',choices=['folding','binding','both'],default='both');p.add_argument('--methods',default='all')
    p.add_argument('--workdir',type=Path,required=True);p.set_defaults(handler=plan)
    p=sub.add_parser('configure');p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--environments',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.set_defaults(handler=configure)
    args=parser.parse_args()
    runtime_repo=args.repo.resolve() if args.command=='plan' else Path(read(args.plan)['repo'])
    sys.path.insert(0,str(runtime_repo/'reproduction/baselines/adapters'))
    from runtime import establish_identity
    establish_identity('NecTo-Review',__file__)
    return args.handler(args)


if __name__=='__main__':raise SystemExit(main())
