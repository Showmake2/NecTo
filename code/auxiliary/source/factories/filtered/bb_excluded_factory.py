"""New data/identity bindings; reuse frozen BB model and whole16 DDP mathematics."""
from collections import OrderedDict
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import socket
import sys

VARIANT='H30_atom_bb_allKreg'
SCHEMA='NecTo_BB150k_excluded_fresh_config_v1'
END=150000
INTERVAL=10000
WORLD_SIZES=(2,)
NAME='formal_BB150k_excluded_20261116_v1'
PARENT_SHA='1efe568050cbbb3e442be405ef1a5ad04a61d53eaaa653f8b9e458077a89f35c'
FACTORY_SHA='9477f5b4661233b0d89b8d41aaaeb0de95df4a72c7f25d7aed6014aad8dda0c6'
DDP_SHA='4da297083eb409a99a46b1a42591ec7751a3c37b5610d48ec35f2c49ffcd796f'
PROXY_SHA='6ee94b19a439a80b6b1446335586e99ab89ebb70f2cd17db466cac33d854459a'
INSTALLER_SHA='09415bd9ba893ebf7bb3186277139d0206b3b16af3238ba682a9ca80d929d01b'
RULE=dict(min_seq_identity=.3,min_query_coverage=.8,min_target_coverage=.8,coverage_mode='bidirectional')
FILES=('bb_excluded_factory.py','NecTo_make_BB_excluded_config.py','NecTo_H30_atom_bb_rank.py',
       'NecTo_launch_BB_excluded.py','eval_factory.py','NecTo_validate_BB_excluded.py')
_PARENT=None


def need(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def ref(path,digest=None):return dict(path=str(Path(path).resolve()),sha256=sha(path) if digest is None else digest)
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def pin(item):
    path=Path(item['path']);need(path.is_absolute() and sha(path)==item['sha256'],'Pinned bytes differ: '+str(path));return path


def imported(item,name,package=False):
    path=pin(item).resolve()
    if name in sys.modules:
        module=sys.modules[name];need(Path(module.__file__).resolve()==path,'Module source collision: '+name);return module
    spec=importlib.util.spec_from_file_location(name,path,submodule_search_locations=[str(path.parent)] if package else None)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module


def parent(cfg):
    global _PARENT
    item=cfg['parent_factory'];need(item['sha256']==FACTORY_SHA,'Frozen BB factory differs')
    _PARENT=imported(item,'NecToExcludedOriginalBBFactory');return _PARENT


def dataset(cfg):
    d=read(pin(cfg['dataset_receipt']))
    need(d['schema']=='NecTo_BB150k_exclusion_dataset_v1' and d['state']=='complete','Exclusion dataset is not complete')
    built=read(pin(d['config']))
    need(built['schema']=='NecTo_BB150k_exclusion_build_config_v1'
         and (built['thresholds']['identity_min'],built['thresholds']['qcov_min'],built['thresholds']['tcov_min'])==(.3,.8,.8)
         and built['parent_propagation']=='direct_seed_parents_one_hop'
         and built['unknown_full_parent_scope_policy']=='exclude_train_keep_monitor','Dataset exclusion rule/scope differs')
    need(set(d['files'])=={'manifest','pool','draw_index','draws','schedule'},'Incomplete data-file bindings')
    counts=d['counts'];need(counts['original_train']==1281209 and counts['monitor']==1280
        and type(counts['train']) is int and counts['train']>0 and type(counts['excluded']) is int
        and counts['train']+counts['excluded']==counts['original_train'],'Eligible/excluded denominator differs')
    sampler=d['sampler']
    need((sampler['updates'],sampler['structures_per_update'],sampler['draws'])==(END,16,END*16)
         and sampler['seed']==42 and sampler['uniform_seed']==4242,'New sampler budget/seeds differ')
    need(sampler['source_quotas']==dict(zip(('canonical','pdb','plinder','afdb','teddymer'),(.3,.1,.1,.25,.25))),
         'Original source quotas differ')
    return d


def load_config(path,digest):
    cfg=read(pin(dict(path=str(Path(path).resolve()),sha256=digest)))
    root=Path(cfg['project_root']).resolve();new=root/NAME
    need(cfg['schema']==SCHEMA and cfg['variant']==VARIANT and cfg['seed']==42
         and cfg['max_steps']==END and cfg['checkpoint_interval']==INTERVAL and cfg['world_sizes']==[2],
         'Wrong fresh150k/two-rank configuration')
    need(Path(path).resolve()==new/'configs'/f'{VARIANT}.json' and Path(cfg['run_dir'])==new/'runs'/VARIANT,
         'New experiment path escaped its independent root')
    need(cfg['homology_rule']==RULE,'Only approved30% identity/bidirectional80% coverage')
    need(cfg['expected_host'] in ('pro6000-1','pro6000-2'),'Unknown actual training host')
    need(cfg['parent_training_config']['sha256']==PARENT_SHA,'Parent BB scientific configuration changed')
    base=read(pin(cfg['parent_training_config']));original=parent(cfg).validate_config(base,cfg['parent_training_config']['path'])
    unchanged=('regularizer','owner_code_root','source_config','parent_sources','a10_config','a10_sources',
               'model_directory','model_source_pins','scoring_package','scoring_source_pins','proxy_contract','directions','dropout_policy')
    need(all(cfg[k]==base[k] for k in unchanged),'Model/loss/geometry source changed beyond new training data')
    need(cfg['runtime_sources']['proxy']['sha256']==PROXY_SHA and cfg['runtime_sources']['installer']['sha256']==INSTALLER_SHA,
         'Use the already qualified exact batched proxy/installer')
    need(cfg['runtime_sources']['original_rank']==base['train_sources']['NecTo_H30_atom_bb_rank.py']
         and cfg['runtime_sources']['original_launcher']==base['train_sources']['NecTo_launch_H30_atom_bb.py'],
         'Original two-rank engine/supervisor binding differs')
    for item in cfg['runtime_sources'].values():pin(item)
    need(cfg['train_sources']['ddp_update.py']==base['train_sources']['ddp_update.py']
         and cfg['train_sources']['ddp_update.py']['sha256']==DDP_SHA,'Frozen numerical DDP update differs')
    for name in FILES:
        need(pin(cfg['train_sources'][name]).resolve()==new/'code/train'/name,'New wrapper source/path changed: '+name)
    need(cfg['factory_source']==cfg['train_sources']['eval_factory.py'],'New evaluation factory pin differs')
    authorization=read(pin(cfg['exclusion_contract']))
    need(authorization['schema']=='NecTo_BB150k_benchmark_exclusion_authorization_v1'
         and authorization['homology_definition']['approved']==dict(min_identity=.3,min_query_coverage=.8,min_target_coverage=.8)
         and authorization['fixed']['architecture']==VARIANT and authorization['fixed']['seed']==42
         and authorization['fixed']['steps']==END,'Actual user-authorized exclusion contract differs')
    d=dataset(cfg)
    cache=cfg.get('runtime_metadata_cache',{})
    need(isinstance(cache,dict) and (not cache or set(cache)=={'manifest','pool','draw_index'}),'Only all three SQLite cache refs are allowed')
    for key,item in cache.items():
        need(Path(item['path']).is_absolute() and item['sha256']==d['files'][key]['sha256'],
             'Node-cache bytes must match canonical dataset: '+key)
    # Do NOT pin/open node-local cache here. pro1 evaluation calls load_config
    # and build_model but cannot see pro2 ext4. Only training data APIs use it.
    need(d['files']['pool']==base['data_location']['pool'] or
         d['files']['pool']['sha256']==base['data_location']['pool']['sha256'],'Original raw pool changed')
    need(cfg['data_location']=={k:d['files'][k] for k in ('pool','draw_index')}
         and cfg['sampler']=={k:d['files'][k] for k in ('draws','schedule')},'Config/data-receipt refs differ')
    need(Path(cfg['initial_reference']['path']).resolve()==Path(base['run_dir'])/'checkpoints/step000000.pt',
         'Only original fresh step0 may be used as initialization comparison')
    return cfg,original


def new_source(cfg):
    source=read(pin(cfg['source_config']));d=dataset(cfg)
    result=dict(source)
    for field,key in [('pool','pool'),('draw_index','draw_index'),('data_manifest','manifest'),('draws','draws'),('schedule','schedule')]:
        result[field]=d['files'][key]['path'];result[field+'_sha256']=d['files'][key]['sha256']
    return result


def configure(cfg,original):
    base=read(pin(cfg['parent_training_config']));values=parent(cfg).configure(base,original)
    return (values[0],new_source(cfg),*values[2:])


def build_model(cfg,configured,device,*,atoms=None,verify_initial=False):
    import torch
    base_cfg=read(pin(cfg['parent_training_config']));p=parent(cfg)
    model,base,spec,initial=p.build_model(base_cfg,configured,device,atoms=atoms,verify_initial=verify_initial)
    spec=dict(spec,exclusion_dataset=cfg['dataset_receipt'],parent_training_config=cfg['parent_training_config'])
    if verify_initial:
        # Comparison only. NEVER load this state into the freshly built model.
        value=torch.load(pin(cfg['initial_reference']),map_location='cpu',weights_only=False)
        need(value['step']==0 and value['variant']==VARIANT and value['seed']==42,'Reference is not original BB fresh step0')
        owning=configured[2];actual=owning.state_digest(model.state_dict());expected=owning.state_digest(value['model'])
        need(actual==expected and list(model.state_dict())==list(value['model']),'Fresh seed42 model differs from original step0')
        initial=dict(initial,old_fresh_step0=cfg['initial_reference'],old_state_sha256=expected,
                     new_state_sha256=actual,all_parameters_exact=True,old_parameters_copied=False,new_optimizer_empty=True)
    return model,base,spec,initial


def identity(cfg,config_sha,original,configured,world_size):
    base_cfg=read(pin(cfg['parent_training_config']))
    value=parent(cfg).identity(base_cfg,cfg['parent_training_config']['sha256'],original,configured,world_size)
    return dict(value,config_sha256=config_sha,max_steps=END,training_host=cfg['expected_host'],
        authorization='user_BB150k_eval_exclusion_fresh_20261116',parent_training_config=cfg['parent_training_config'],
        dataset_receipt_sha256=cfg['dataset_receipt']['sha256'],exclusion_contract_sha256=cfg['exclusion_contract']['sha256'],
        homology_rule=cfg['homology_rule'],data_location=cfg['data_location'],
        draws_sha256=cfg['sampler']['draws']['sha256'],schedule_sha256=cfg['sampler']['schedule']['sha256'],
        formal_source_sha256={k:v['sha256'] for k,v in cfg['train_sources'].items()},fresh_run=True)


def compare_model_spec(cfg,stored,rebuilt,source):
    need(stored==rebuilt,'New excluded-data model specification differs');return dict(applied=False)


def sql_open(path):
    connection=sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    connection.row_factory=sqlite3.Row;connection.execute('PRAGMA temp_store=MEMORY');return connection


def sqlite_locator(cfg,d,key):
    need(key in ('manifest','pool','draw_index'),'Only SQLite locators may use node-local cache')
    cache=cfg.get('runtime_metadata_cache',{})
    if cache:
        need(socket.gethostname()==cfg['expected_host'],'Node-local SQLite cache belongs to a different host')
        need(set(cache)=={'manifest','pool','draw_index'} and cache[key]['sha256']==d['files'][key]['sha256'],
             'Cache is incomplete or differs from canonical data')
        return pin(cache[key])
    return pin(d['files'][key])


def verify_manifest(cfg):
    need(socket.gethostname()==cfg['expected_host'],'Training data QA must run on its actual configured host')
    d=dataset(cfg);m=sql_open(sqlite_locator(cfg,d,'manifest'))
    try:
        counts=dict(m.execute('SELECT split,count(*) FROM samples GROUP BY split'))
        need(counts=={'train':d['counts']['train'],'monitor':d['counts']['monitor']},'Actual eligible/monitor manifest counts differ')
        need(m.execute('SELECT count(*) FROM excluded').fetchone()[0]==d['counts']['excluded'],'Actual exclusions count differs')
        need(m.execute('SELECT count(*) FROM eligible').fetchone()[0]==d['counts']['train'],'Eligible index count differs')
        need(m.execute("SELECT count(*) FROM (SELECT id FROM samples WHERE split='train' EXCEPT SELECT input_id FROM eligible)").fetchone()[0]==0
             and m.execute("SELECT count(*) FROM (SELECT input_id FROM eligible EXCEPT SELECT id FROM samples WHERE split='train')").fetchone()[0]==0,
             'Eligible table differs from manifest training IDs')
        need(m.execute('SELECT count(*) FROM samples s JOIN excluded e ON s.id=e.input_id').fetchone()[0]==0,'Excluded ID is loadable in manifest')
        pool=sqlite_locator(cfg,d,'pool');m.execute('ATTACH DATABASE ? AS parent',(pool.resolve().as_uri()+'?mode=ro&immutable=1',))
        need(m.execute("SELECT count(*) FROM parent.samples WHERE split='train'").fetchone()[0]==d['counts']['original_train'],'Original pool denominator differs')
        mismatch=' OR '.join('s.'+k+' IS NOT p.'+k for k in ('sample_id','split','length','blob_sha','content_sha','nbytes','valid_residues'))
        need(m.execute('SELECT count(*) FROM samples s LEFT JOIN parent.samples p ON s.id=p.id WHERE p.id IS NULL OR '+mismatch).fetchone()[0]==0,
             'Eligible raw identities or original split changed')
        need(m.execute("SELECT count(*) FROM excluded e LEFT JOIN parent.samples p ON e.input_id=p.id WHERE p.id IS NULL OR p.split!='train'").fetchone()[0]==0,
             'Exclusions contain non-original-training IDs')
        need(m.execute("SELECT count(*) FROM (SELECT id FROM parent.samples WHERE split='monitor' EXCEPT SELECT id FROM samples WHERE split='monitor')").fetchone()[0]==0,
             'Original monitor membership changed')
        return d
    finally:m.close()


class EligibleSource:
    def __init__(self,original,manifest):self.original,self.manifest=original,manifest
    def rows(self,input_id):
        row=self.manifest.execute('SELECT * FROM samples WHERE id=?',(int(input_id),)).fetchone()
        need(row is not None and row['split'] in ('train','monitor')
             and self.manifest.execute('SELECT 1 FROM excluded WHERE input_id=?',(int(input_id),)).fetchone() is None,
             'Input excluded or absent from new immutable manifest')
        parent,export=self.original.rows(input_id)
        need(all(parent[k]==row[k] for k in ('sample_id','split','length','blob_sha','content_sha','nbytes','valid_residues')),'Raw input provenance differs')
        return parent,export
    def load(self,input_id):self.rows(input_id);return self.original.load(input_id)
    def close(self):self.original.close()


def open_data(cfg,source,owning):
    from adapter.d0_adapter import D0Dataset,dependencies
    d=verify_manifest(cfg);index=sqlite_locator(cfg,d,'draw_index');pool=sqlite_locator(cfg,d,'pool')
    legacy,atoms=dependencies(source['legacy'],source['atoms'])
    data=owning.Data.__new__(owning.Data)
    data.manifest=sql_open(sqlite_locator(cfg,d,'manifest'));data.atoms=atoms;data.cache=OrderedDict()
    data.source=EligibleSource(D0Dataset(pool,index,legacy,atoms),data.manifest)
    return data


def sampling_arrays(cfg,source):
    import numpy as np
    d=verify_manifest(cfg)
    draws=np.load(pin(d['files']['draws']),mmap_mode='r',allow_pickle=False)
    schedule=np.load(pin(d['files']['schedule']),mmap_mode='r',allow_pickle=False)
    need(draws.dtype==schedule.dtype==np.int64 and draws.shape==(END*16,) and schedule.shape==(END*16,3),'Wrong150k sampler dtype/shape')
    need(bool(np.isin(schedule[:,0],range(4)).all()) and bool(np.isin(schedule[:,1],range(5)).all())
         and bool((schedule[:,2]>=0).all()),'Invalid task/source/cell IDs')
    blocks=schedule.reshape(END,16,3)
    need(bool((blocks[:,:,0]==blocks[:,0:1,0]).all()),'One update mixes masking tasks')
    need(np.bincount(schedule[:,0],minlength=4).tolist()==[600000]*4,'Mask quotas changed')
    for mode in range(4):
        need(np.bincount(schedule[schedule[:,0]==mode,1],minlength=5).tolist()==[180000,60000,60000,150000,150000],
             'Mask/source quotas changed')
    m=sql_open(sqlite_locator(cfg,d,'manifest'))
    try:
        eligible=np.fromiter((r[0] for r in m.execute("SELECT id FROM samples WHERE split='train'")),dtype=np.int64)
        need(bool(np.isin(np.unique(draws),eligible).all()),'Draw samples excluded/non-training ID')
    finally:m.close()
    return draws,schedule


def __getattr__(name):
    # Original rank uses metadata utility parent_factory; numerical routines are
    # never reimplemented here. Configure/load_config set _PARENT before use.
    if _PARENT is not None and hasattr(_PARENT,name):return getattr(_PARENT,name)
    raise AttributeError(name)
