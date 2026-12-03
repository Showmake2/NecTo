"""Inspect author runtime and resources without loading a model or modifying it."""
from pathlib import Path
import datetime
import importlib.metadata as metadata
import importlib.util
import json
import os
import socket
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from runtime import establish_identity
identity=establish_identity('NecTo-EnvProbe',__file__)
packages=['torch','fair-esm','transformers','numpy','scipy','pandas','biopython','biotite','torch-geometric','torch-scatter','torch-cluster','torch-sparse','scikit-learn','joblib','einops','opt-einsum','omegaconf']
observed={}
for name in packages:
    try:observed[name]=metadata.version(name)
    except metadata.PackageNotFoundError:observed[name]=None
commands={}
for name,argv in {
    'mount':['findmnt','-T','/cluster/data/hushantong','-n','-o','SOURCE,FSTYPE,TARGET'],
    'disk':['df','-h','/cluster/data/hushantong'],
    'quota':['quota','-s'],
    'gpu':['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.used','--format=csv,noheader'],
}.items():
    try:
        r=subprocess.run(argv,capture_output=True,text=True,timeout=20)
        commands[name]=dict(argv=argv,exit=r.returncode,stdout=r.stdout,stderr=r.stderr)
    except FileNotFoundError:commands[name]=dict(argv=argv,status='command_unavailable')
result=dict(schema='NecTo-sequence-author-environment-observation-v1',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),host=socket.gethostname(),python=sys.version,process=identity,packages=observed,resource_observation=commands,notes=['Read-only current observation, not a historical execution state.','Shared NFS capacity is not a personal quota.','No model weights loaded or downloads performed.'])
(HERE/'environment_observed.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(packages=observed,quota=commands['quota'])))
