#!/usr/bin/env python3
"""Bind a frozen scientific config to a verified portable pack and initialization."""
import argparse,hashlib,json
from pathlib import Path
from protocol import validate_settings

def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def prepare(args):
    source=Path(args.scientific_config).resolve();config=json.loads(source.read_text())
    validate_settings(config)
    if not isinstance(config.get('base_config'),dict):raise ValueError('Exact scientific base_config is required, not the unfilled example')
    pack=Path(args.pack).resolve();manifest=json.loads((pack/'manifest.json').read_text())
    if manifest.get('status')!='complete' or manifest.get('schema')!='necto_portable_training_pack_v1':raise ValueError('Expected completed exact portable export manifest')
    seals={}
    for name in ['index.sqlite','inputs.pack','draws_A1.npy','schedule.npy']:
        expected=manifest['files'][name]['sha256']
        if sha(pack/name)!=expected:raise ValueError('Portable pack seal mismatch: '+name)
        seals[name]=expected
    initial=Path(args.initial).resolve()
    if not config.get('initial_checkpoint_sha256') or sha(initial)!=config['initial_checkpoint_sha256']:raise ValueError('Initialization does not match the frozen original SHA')
    config.update(initial_checkpoint=str(initial),data_files=seals,
                  portable_manifest_sha256=sha(pack/'manifest.json'),scientific_config_source_sha256=sha(source))
    config.pop('note',None)
    output=Path(args.output).resolve()
    with output.open('x',encoding='utf-8') as f:json.dump(config,f,indent=2);f.write('\n')
    print(json.dumps({'status':'prepared','config_sha256':sha(output),'portable_pack':str(pack),'training_started':False}))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['scientific-config','pack','initial','output']:parser.add_argument('--'+key,required=True)
    prepare(parser.parse_args())
