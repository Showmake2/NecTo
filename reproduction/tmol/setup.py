"""Create or inspect a separate, pinned TMol environment."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

PINS={'torch':'2.14.1','numpy':'2.2.6','pandas':'2.3.3','scipy':'1.13.1',
      'tmol':'1.0.0','atomworks':'3.1.0','biotite':'2.0.0','ninja':'1.13.0','setproctitle':'1.3.7'}

def commands(target,backend):
    target=Path(target).resolve();python=target/('Scripts/python.exe' if sys.platform=='win32' else 'bin/python')
    packages=[f'{name}=={version}' for name,version in PINS.items() if name!='tmol']
    packages.append('tmol[cu13]==1.0.0' if backend=='cu13' else 'tmol==1.0.0')
    return [[sys.executable,'-m','venv',str(target)],[str(python),'-m','pip','install',*packages]],python

def check(backend):
    result={}
    pins=dict(PINS)
    if backend=='cu13':pins['tmol-ops-cu13']='1.0.0'
    for name,expected in pins.items():
        actual=importlib.metadata.version(name)
        if actual.split('+',1)[0]!=expected:raise ValueError(f'{name}: expected {expected}, found {actual}')
        result[name]=actual
    return dict(status='passed',python=sys.version,prefix=sys.prefix,backend=backend,packages=result,model_execution=False)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--environment',default='.venv-tmol')
    p.add_argument('--backend',choices=('cpu','cu13'),default='cu13');g=p.add_mutually_exclusive_group()
    g.add_argument('--create',action='store_true');g.add_argument('--check',action='store_true');a=p.parse_args()
    if a.check:print(json.dumps(check(a.backend),indent=2));return
    plan,python=commands(a.environment,a.backend)
    if not a.create:print(json.dumps(dict(commands=plan,installs_performed=False),indent=2));return
    if not sys.platform.startswith('linux'):raise ValueError('Create the physical TMol environment inside Linux or WSL2')
    if sys.version_info[:2]!=(3,12):raise ValueError('Create the frozen environment with Python 3.12')
    target=Path(a.environment).resolve()
    if target.exists():raise FileExistsError('Choose a new environment directory: '+str(target))
    for command in plan:subprocess.run(command,check=True)
    subprocess.run([str(python),str(Path(__file__).resolve()),'--check','--backend',a.backend],check=True)

if __name__=='__main__':main()
