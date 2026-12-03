"""Evaluation-only SC10 source-path alias bridge; frozen trainer unchanged."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ORIGINAL_FACTORY_SHA='c58ccb0157d647d88e86815fb3451382b9ec06b5c4acd7a8b869160ed189ea88'
ATOMS_SHA='39ff09f59a98a31a4541729a4aedd3b2d42e9779683bf3943d37b2e5b59429b1'
WITNESS_SHA='0844b5fa87e942dd68013da2c20b7e4054f1c63d48c49e7662a97a4e6f8e196d'
STORED_PATH='/vdb/projects/hst/workspace/Hst/ProteinPotts/runs/full_100k/campaign_source/src/proteinpotts/atoms.py'
REBUILT_PATH='/vdb/projects/hst/outputs/ProteinPotts/necto_node2_migration_20261021_v1/payload'+STORED_PATH


def need(value,message):
    if not bool(value):raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def compare_spec(stored,fresh,alias,source):
    """One explicitly witnessed path only. No normalization of other leaves."""
    if stored==fresh:return dict(applied=False)
    need(alias['schema']=='NecTo_SC10_source_path_alias_v1','Explicit single source-path alias required')
    need(alias['stored_path']==STORED_PATH and alias['rebuilt_path']==REBUILT_PATH and alias['declared_path']==STORED_PATH,'Only the actual witnessed migration alias is permitted')
    ref=alias['witness'];need(ref['sha256']==WITNESS_SHA and sha(ref['path'])==WITNESS_SHA,'Actual metadata witness changed');w=read(ref['path'])
    need(w['schema']=='NecTo_A10_loader_metadata_witness_v1' and w['identity_exact'] is True and w['base_config_exact'] is True
        and w['only_expected_SC10_source_path_diff'] is True,'Witness does not isolate one path alias')
    need(len(w['differences'])==1 and w['differences'][0]==dict(path='model_spec.expected_SC10_source.path',checkpoint=alias['stored_path'],fresh=alias['rebuilt_path']),
        'Alias differs from actual single-leaf witness')
    old=stored['expected_SC10_source'];new=fresh['expected_SC10_source'];evidence=w['atoms_alias_evidence']
    need(old==dict(path=alias['stored_path'],sha256=ATOMS_SHA) and new==dict(path=alias['rebuilt_path'],sha256=ATOMS_SHA)
        and evidence['stored']==old and evidence['fresh']==new and alias['source_sha256']==ATOMS_SHA,'Pinned original SC10 source identity differs')
    need(alias['declared_path']==source['atoms']==evidence['declared_atoms_source'] and str(Path(source['atoms']).resolve())==alias['rebuilt_path']
        and evidence['declared_resolved']==alias['rebuilt_path'],'Alias is not the actual declared atoms source')
    need(sha(source['atoms'])==sha(new['path'])==evidence['declared_raw_sha256']==evidence['fresh_raw_sha256']==ATOMS_SHA,'Atoms raw bytes differ across alias')
    if Path(old['path']).is_file():need(sha(old['path'])==ATOMS_SHA,'Stored alias exists with different raw bytes')
    expected=dict(fresh);expected['expected_SC10_source']=dict(old)
    need(stored==expected,'Additional model specification difference; not a source-path alias')
    return dict(schema='NecTo_SC10_source_path_alias_applied_v1',applied=True,witness=ref,stored_path=old['path'],rebuilt_path=new['path'],
        declared_path=source['atoms'],source_sha256=ATOMS_SHA,all_other_model_spec_fields_exact=True,checkpoint_metadata_not_modified=True)


def load_checkpoint(checkpoint_path,*,device,config):
    ref=config['original_factory_source'];need(ref['sha256']==ORIGINAL_FACTORY_SHA and sha(ref['path'])==ORIGINAL_FACTORY_SHA,'Frozen training factory changed')
    name='NecTo_A10_frozen_training_factory_for_eval_v2'
    if name in sys.modules:
        f=sys.modules[name];need(Path(f.__file__).resolve()==Path(ref['path']).resolve(),'Factory module collision')
    else:
        spec=importlib.util.spec_from_file_location(name,ref['path']);f=importlib.util.module_from_spec(spec);sys.modules[name]=f;spec.loader.exec_module(f)
    training=config['formal_training_config'];need(sha(training['path'])==training['sha256'],'Frozen formal training config changed');cfg=read(training['path'])
    import torch
    payload=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    need(payload['schema']==f.CHECKPOINT_SCHEMA and payload['variant']==cfg['variant'] and payload['seed']==cfg['seed'],'Not the formal atom checkpoint')
    model,base,model_spec,_,source,_,_,_=f.build_fresh(cfg,device)
    need(payload['identity']==f.make_identity(cfg,training['sha256'],source),'Formal checkpoint identity differs')
    need(payload['base_config']==base,'Base config differs; alias cannot waive this')
    bridge=compare_spec(payload['model_spec'],model_spec,config.get('SC10_path_alias',{}),source)
    need(type(payload['step']) is int and 0<=payload['step']<=100000 and payload['step']%10000==0,'Not a real initial/completed10k checkpoint')
    model.load_state_dict(payload['model'],strict=True);model.eval()
    need(all(not t.is_floating_point() or bool(torch.isfinite(t).all()) for t in model.state_dict().values()),'Loaded model nonfinite')
    model.formal_eval_metadata_bridge=bridge
    return model,payload
