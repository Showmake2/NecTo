"""Formal direct-atom constructor/loader; original R2 and RC3 files untouched."""
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

CONFIG_SCHEMA='NecTo_formal_atom_training_config_v1'
CHECKPOINT_SCHEMA='NecTo_R2_formal_atom_checkpoint_v1'
RECOVERY_SCHEMA='NecTo_R2_formal_atom_recovery_v1'
VARIANTS=('A10_existingHHonly','A10_allKreg')
MODEL_PINS={'model.py':'a13e6bbafc143fd89e5695717477bc56e070c7078b5bededb0d16d76d517dd9b',
 'atom_head.py':'e892a84d6ebbf4fe731c6dd72fd8f31ff2476229b89544c6a5b78793075719fb',
 '__init__.py':'65750ee72580d3877352638082a724ee5b5cb10957e14339e0bb875c48194ae9'}


def need(x,message):
    if not bool(x):raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def json_safe(value):return json.loads(json.dumps(value))


def module(ref,name):
    need(sha(ref['path'])==ref['sha256'],'Pinned helper changed: '+ref['path'])
    if name in sys.modules:
        value=sys.modules[name];need(Path(value.__file__).resolve()==Path(ref['path']).resolve(),'Helper import collision');return value
    spec=importlib.util.spec_from_file_location(name,ref['path']);value=importlib.util.module_from_spec(spec);sys.modules[name]=value;spec.loader.exec_module(value);return value


def configure(cfg):
    need(cfg['schema']==CONFIG_SCHEMA and cfg['variant'] in VARIANTS and cfg['seed']==42,'Fixed formal atom configuration required')
    need(cfg['authorization']=='user_direct_formal_training_20261108' and cfg['max_steps']==100000 and cfg['checkpoint_interval']==10000,'New user-authorized100k/10k execution contract required')
    scope='actual_HH_only' if cfg['variant']=='A10_existingHHonly' else 'all_generated_K'
    need(cfg['regularizer']==dict(scope=scope,coefficient=1e-4,whole_batch_denominator=True,zero_denominator='exact_zero'),'Declared regularizer differs')
    owner=Path(cfg['owner_code_root']).resolve()
    if str(owner) not in sys.path:sys.path.insert(0,str(owner))
    from validation.runtime import verify_config
    from training.factory import verify_code_pins
    source=verify_config(Path(cfg['source_config']['path']),cfg['source_config']['sha256'],'NecTo_R1_longest_QA_config_v1',sources=())
    verify_code_pins(owner,source['model_code_sha256'])
    need(cfg['model_source_sha256']==MODEL_PINS,'Actual R2 model/head differs')
    binding=module(cfg['runtime_imports'],'NecTo_formal_atom_model_imports')
    model_module,_,proof=binding.model_package(cfg['model_directory'],MODEL_PINS)
    native=module(cfg['native_worker'],'NecTo_formal_atom_native_whole16')
    need(cfg['native_worker']['sha256']=='37df2a349db64557907462f4e8c2e919b9a3f8e8becff49545da373f9aac1efa','Use original actual whole16 prepare/objective')
    import training.NecTo_train_R1 as owning
    need(sha(owning.__file__)==source['model_code_sha256']['training/NecTo_train_R1.py'],'Use actual RC3 helpers')
    return source,owning,native,model_module,proof


def make_identity(cfg,config_sha,source):
    return dict(schema='NecTo_R2_formal_atom_identity_v1',variant=cfg['variant'],seed=cfg['seed'],config_sha256=config_sha,
        authorization=cfg['authorization'],ranking_eligible=True,engineering_pilot=False,
        parent_self='H20',regularizer=cfg['regularizer'],scientific_contract_sha256=source['scientific_contract_sha256'],
        data_manifest_sha256=source['data_manifest_sha256'],draws_sha256=source['draws_sha256'],schedule_sha256=source['schedule_sha256'],
        model_sha256=MODEL_PINS['model.py'],head_sha256=MODEL_PINS['atom_head.py'],
        source_config_sha256=cfg['source_config']['sha256'],code_sha256=source['model_code_sha256'],
        formal_source_sha256=cfg['formal_source_sha256'],model_source_sha256=MODEL_PINS,
        initialization='shared_fresh_H20_seed42_plus_direct_atom_head_seed72043_not_engineering_step1',
        optimizer_state_policy='conditional_grad_is_not_None; initialized_state_counters_may_differ_from_global_step')


def build_fresh(cfg,device,*,atoms=None,configured=None):
    source,owning,native,model_module,proof=configure(cfg) if configured is None else configured
    from training.factory import BuildSpec,build_model,owning_paths
    if atoms is None:
        from adapter.d0_adapter import dependencies
        _,atoms=dependencies(source['legacy'],source['atoms'])
    expected=atoms.element_table()[:,4:];need(expected.shape==(21,10),'Owning RF10 expected atoms required')
    spec=BuildSpec.from_json(source['build_spec']);owning_paths(spec)
    parent,base_config,deps=build_model(spec,'H20',cfg['seed'],device)
    import torch
    parent_parts={key:owning.state_digest(getattr(parent,key).state_dict()) for key in ('base','context_features','self_net')}
    model=model_module.R2AtomModel(parent,expected.to(device),seed=cfg['seed'],record_chunk=4096).to(device)
    copied={key:owning.state_digest(getattr(model,key).state_dict()) for key in parent_parts}
    need(copied==parent_parts,'Fresh shared modules did not copy H20 exactly');del parent
    need(sum(p.numel() for p in model.parameters())==8123405,'Original direct atom architecture differs')
    model_spec=dict(owner_code_root=cfg['owner_code_root'],model_directory=cfg['model_directory'],BuildSpec=json_safe(asdict(spec)),
        source_config=cfg['source_config'],expected_SC10_source=dict(path=str(Path(atoms.__file__).resolve()),sha256=sha(atoms.__file__)),
        expected_SC10_sha256=native.tensor_sha(expected),dependencies=json_safe(deps))
    initialization=dict(fresh_shared_H20_module_sha256=parent_parts,copied_shared_module_sha256=copied,shared_modules_exact=True,
        model_initial_sha256=owning.state_digest(model.state_dict()),atom_head_initial_sha256=owning.state_digest(model.atom_head.state_dict()),
        canonical_parameter_names=[name for name,_ in model.named_parameters()],
        differences_from_H20=['old visible-residue J fold replaced by direct atom c','new atom head']+(['regularizer actual_HH_only rather than R1 all-generated K'] if cfg['regularizer']['scope']=='actual_HH_only' else []),
        formal_regularizer=cfg['regularizer'],
        constructor_architecture_contract_historical=model.architecture_contract,formal_authorization=cfg['authorization'],private_engineering_checkpoint_loaded=False)
    return model,base_config,model_spec,initialization,source,owning,native,proof


def load_checkpoint(checkpoint_path,*,device,config):
    """Evaluation API: arm contains formal_training_config={path,sha256}."""
    ref=config['formal_training_config'];need(sha(ref['path'])==ref['sha256'],'Formal training config changed');cfg=read(ref['path'])
    import torch
    payload=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    need(payload['schema']==CHECKPOINT_SCHEMA and payload['variant']==cfg['variant'] and payload['seed']==cfg['seed'],'Not a formal atom checkpoint')
    model,base,model_spec,_,source,_,_,_=build_fresh(cfg,device)
    need(payload['identity']==make_identity(cfg,ref['sha256'],source),'Formal checkpoint identity differs')
    need(payload['model_spec']==model_spec and payload['base_config']==base,'Formal model/dependency specification differs')
    need(payload['step']>=0 and payload['step']%10000==0 and payload['step']<=100000,'Not a real initial or completed formal10k node')
    model.load_state_dict(payload['model'],strict=True);model.eval()
    need(all(not x.is_floating_point() or bool(torch.isfinite(x).all()) for x in model.state_dict().values()),'Nonfinite loaded model')
    return model,payload
