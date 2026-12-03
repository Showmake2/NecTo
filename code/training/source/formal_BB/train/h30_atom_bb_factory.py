"""Frozen configuration and model construction for H30 direct atoms plus backbone."""

from collections import OrderedDict
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


VARIANT = 'H30_atom_bb_allKreg'
SCHEMA = 'NecTo_H30_atom_bb_formal200k_config_v1'
END = 200000
INTERVAL = 10000
WORLD_SIZES = (2, 4, 8)
DROPOUT_POLICY = 'per_global_microbatch; original sequential stream when one microbatch'
TRAIN_FILES = (
    'h30_atom_bb_factory.py', 'NecTo_make_H30_atom_bb_config.py', 'eval_factory.py',
    'NecTo_launch_H30_atom_bb.py', 'NecTo_H30_atom_bb_rank.py', 'ddp_update.py',
)
MODEL_PINS = {
    '__init__.py': 'edbf9826604bc06b0a7d9e1596db08baf56a583cdd94e2785ad514ef3c63c177',
    'model.py': '422bfcf9845310d3b272701ef86d85c54550f5791c738564bdac64c3dfd83042',
    'atom_head.py': '64cdc68c444ea168141ab92a3989343d0b0a0e0ff68f209f4bb65d9589fbf0eb',
    'h30_parent.py': '0b77c87059adb9aa8e892b2d856380f35cf753217f55565cabc132d5de2fdf60',
    'proxy_bmm.py': '98d6bae2fc5310c8a4f9dbeff97488d0a48098ee2d9e14c6e8fe056848ff1447',
    'proxy_aabb_v3.py': '78d36a332bc039a2f6c4b813e3acee219054c42dd9796250183b641afde7a55e',
}
MODEL_FILES = tuple(MODEL_PINS)
SCORING_PINS = {
    '__init__.py': '96ec02239aa5eaef623dfd57310e7c6a5c390de96d745ddc7bffddc7dceb9d67',
    'readout.py': 'ff2600e92347ca3b1cf1dd266dc093c743198c27613ee557a2f3010df2a4de46',
    'selection.py': '8ac5b78b7a7160dadb05db5d0fe199234219d9e6c94cbf4ede23e5d0aa624d68',
    'scoring.py': 'f47c19424bd6d5f443b0fd9193b4c22a418831a2d0ac5b4c0d613977ac57ab79',
}
SCORING_FILES = tuple(SCORING_PINS)
PARENT_CODE = {
    'h30_atom_factory.py': '9c9ba63cb8dbf23ebd469cffceeb4394b988e9a46e71524b1e1334c29022e13b',
    'NecTo_train_H30_atom.py': 'dc94a30c24bd1215fe07bca10e1646c3b94eaff3d671aba806e56b50cbfbf09c',
}
DDP_SHA = '4da297083eb409a99a46b1a42591ec7751a3c37b5610d48ec35f2c49ffcd796f'
ATOMS_SHA = '39ff09f59a98a31a4541729a4aedd3b2d42e9779683bf3943d37b2e5b59429b1'
POOL_SHA = '9ddfdc195858a3a3c52fe3a1ac1644437dcdf644edcace79f9887eae6ef50871'
INDEX_SHA = '3cf8d963aafa265d091dce89e64b51e313f8cd2fbeceade26b0ddd753fa22f90'
EXTENDED_INDEX_SHA = '92cfadb25f9d714fe63ee6f8e4ff5b8a424f18c0db888550402742943d08a7ef'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def ref(path, digest=None):
    return dict(path=str(path), sha256=sha(path) if digest is None else digest)


def pin(item):
    path = Path(item['path'])
    need(path.is_absolute() and sha(path) == item['sha256'], 'Pinned file differs: '+str(path))
    return path


def imported(item, name, *, package=False):
    path = pin(item).resolve()
    if name in sys.modules:
        module = sys.modules[name]
        need(Path(module.__file__).resolve() == path, 'Module source collision: '+name)
        return module
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=[str(path.parent)] if package else None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parent_sources(root):
    return {name: ref(root/'formal_H30_atom_20261110/code/train'/name, digest)
            for name, digest in PARENT_CODE.items()}


def parent_factory(parent):
    return imported(parent['h30_atom_factory.py'], 'h30_atom_factory')


def frozen_inputs(root, parent):
    old = parent_factory(parent)
    a10, a10_sources, sampler, proxy = old.frozen_inputs(root)
    directions = ref(root/'future/H30_frozen_CPU960_v1/directions960.f64le', old.DIRECTIONS_SHA)
    return dict(a10_config=a10, a10_sources=a10_sources, sampler=sampler, proxy_contract=proxy, directions=directions)


def data_locations(root, source, pool, index):
    pool = Path(pool or source['pool']).resolve()
    index = Path(index or source['draw_index']).resolve()
    extended = (root.parent/'fixed_fields_20261106/extension200k/data/index.sqlite').resolve()
    return dict(pool=ref(pool, POOL_SHA), draw_index=ref(index, EXTENDED_INDEX_SHA if index == extended else INDEX_SHA))


def validate_config(cfg, path):
    root = Path(cfg['project_root']).resolve()
    new = root/'formal_H30_atom_bb_20261111'
    need(cfg['schema'] == SCHEMA and cfg['variant'] == VARIANT and cfg['seed'] == 42, 'Wrong H30 backbone arm')
    need(cfg['expected_host'] in ('pro6000-1', 'pro6000-2'), 'Unrecognized training host')
    need((cfg['max_steps'], cfg['checkpoint_interval'], cfg['recovery_interval_seconds'])
         == (END, INTERVAL, 1800) and cfg['world_sizes'] == list(WORLD_SIZES)
         and cfg['dropout_policy'] == DROPOUT_POLICY, 'Wrong budget or parallel policy')
    need(Path(path).resolve() == new/'configs'/f'{VARIANT}.json' and Path(cfg['run_dir']) == new/'runs'/VARIANT,
         'Wrong independent config/run path')
    parent = parent_sources(root)
    need(cfg['parent_sources'] == parent, 'Frozen parent trainer source differs')
    for item in parent.values():
        pin(item)
    frozen = frozen_inputs(root, parent)
    need(all(cfg[key] == item for key, item in frozen.items()), 'Frozen A10, proxy, or sampler binding differs')
    original = read(pin(frozen['a10_config']))
    need(cfg['owner_code_root'] == original['owner_code_root'] and cfg['source_config'] == original['source_config'],
         'Frozen training data or code binding differs')
    need(cfg['regularizer'] == original['regularizer'] and cfg['regularizer']['scope'] == 'all_generated_K'
         and cfg['minimum_free_mib'] == original['minimum_free_mib'], 'Original all-K settings differ')
    for item in frozen['a10_sources'].values():
        pin(item)
    pin(frozen['directions'])
    pin(frozen['proxy_contract'])
    locations = cfg['data_location']
    need(set(locations) == {'pool', 'draw_index'}, 'Wrong D0 location fields')
    source = read(pin(cfg['source_config']))
    expected_locations = data_locations(root, source, locations['pool']['path'], locations['draw_index']['path'])
    need(locations == expected_locations, 'Wrong D0 locator SHA or path')
    train = cfg['train_sources']
    need(set(train) == set(TRAIN_FILES) and cfg['factory_source'] == train['eval_factory.py']
         and train['ddp_update.py']['sha256'] == DDP_SHA, 'Wrong train/eval/DDP source pins')
    for name, item in train.items():
        need(pin(item).resolve() == new/'code/train'/name, 'Wrong trainer source path: '+name)
    need(cfg['model_source_pins'] == MODEL_PINS and cfg['scoring_source_pins'] == SCORING_PINS,
         'H30 backbone model or scoring source digest differs')
    for key, directory, files in (('model', 'model', MODEL_FILES), ('scoring', 'scoring', SCORING_FILES)):
        path_key = 'model_directory' if key == 'model' else 'scoring_package'
        pins = cfg[key+'_source_pins']
        expected = new/'code'/directory
        need(Path(cfg[path_key]) == expected and set(pins) == set(files), 'Incomplete '+key+' package pins')
        for name, digest in pins.items():
            pin(ref(expected/name, digest))
    return original


def load_config(path, digest):
    cfg = read(pin(ref(path, digest)))
    return cfg, validate_config(cfg, path)


def configure(cfg, original):
    a10 = imported(cfg['a10_sources']['factory.py'], 'factory')
    source, owning, native, r2_module, _ = a10.configure(original)
    directory = Path(cfg['model_directory'])
    pins = cfg['model_source_pins']
    name = 'NecToFormalH30AtomBB'
    imported(ref(directory/'__init__.py', pins['__init__.py']), name, package=True)
    model = imported(ref(directory/'model.py', pins['model.py']), name+'.model')
    need(issubclass(model.H30AtomBBModel, r2_module.R2AtomModel), 'Wrong frozen A10 base model')
    return a10, source, owning, native, r2_module, model


def build_model(cfg, configured, device, *, atoms=None, verify_initial=False):
    import torch
    from training.factory import BuildSpec, build_model as build_parent

    a10, source, owning, native, r2_module, bb = configured
    if atoms is None:
        from adapter.d0_adapter import dependencies
        _, atoms = dependencies(source['legacy'], source['atoms'])
    expected = atoms.element_table()[:, 4:]
    need(expected.shape == (21, 10), 'Wrong owning side-chain atom table')
    declared = Path(source['atoms'])
    loaded = Path(atoms.__file__).resolve()
    need(loaded == declared.resolve() and sha(loaded) == ATOMS_SHA, 'Wrong resolved owning atom-table bytes')
    spec = BuildSpec.from_json(source['build_spec'])
    parent, base, dependencies = build_parent(spec, 'H20', cfg['seed'], device)
    directions = bb.load_frozen_directions(pin(cfg['directions']))
    expected_device = expected.to(device)
    model = bb.H30AtomBBModel(parent, expected_device, frozen_directions=directions,
                             seed=cfg['seed'], record_chunk=4096).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    need(parameters == 8123469, 'H30 backbone parameter count differs')
    initialization = None
    if verify_initial:
        devices = [torch.cuda.current_device()] if torch.device(device).type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            reference = r2_module.R2AtomModel(parent, expected_device, seed=cfg['seed'], record_chunk=4096).to(device)
            ref_state = reference.state_dict()
            actual = model.state_dict()
            extra = set(actual)-set(ref_state)
            need(extra == {'atom_head.backbone_role.weight'} and actual['atom_head.backbone_role.weight'].shape == (4, 16),
                 'Unexpected independent backbone parameters')
            actual_shared = {name: actual[name] for name in ref_state}
            reference_sha = owning.state_digest(ref_state)
            shared_sha = owning.state_digest(actual_shared)
            need(shared_sha == reference_sha, 'Shared fresh H30/A10 initialization differs')
        initialization = dict(fresh_A10_state_sha256=reference_sha, shared_state_sha256=shared_sha,
                              new_parameter_names=sorted(extra), exact_shared_match=True,
                              parameters=parameters,
                              actual_loaded_SC10_source=ref(loaded, ATOMS_SHA))
    model_spec = dict(owner_code_root=cfg['owner_code_root'], model_directory=cfg['model_directory'],
                      BuildSpec=a10.json_safe(asdict(spec)), source_config=cfg['source_config'],
                      expected_SC10_source=ref(declared, ATOMS_SHA), expected_SC10_sha256=native.tensor_sha(expected),
                      dependencies=a10.json_safe(dependencies), model_source_pins=cfg['model_source_pins'],
                      directions=cfg['directions'], proxy_contract=cfg['proxy_contract'],
                      atom_slots=dict(sidechain=list(range(10)), backbone=dict(N=10, CA=11, C=12, O=13)))
    return model, base, model_spec, initialization


def identity(cfg, config_sha, original, configured, world_size):
    need(type(world_size) is int and world_size in WORLD_SIZES, 'Wrong replica count in model identity')
    a10, source, _, _, _, _ = configured
    base = a10.make_identity(original, cfg['a10_config']['sha256'], source)
    return dict(base, variant=VARIANT, config_sha256=config_sha,
                authorization='user_direct_formal_H30_atom_bb_200k_20261111',
                parent_self='fresh_H20_weights_with_H30_exposure',
                initialization='shared_fresh_H30_atom_seed42_plus_backbone_role',
                model_sha256=cfg['model_source_pins']['model.py'], head_sha256=cfg['model_source_pins']['atom_head.py'],
                model_source_sha256=cfg['model_source_pins'], base_model_sha256=base['model_sha256'],
                formal_source_sha256={name: item['sha256'] for name, item in cfg['train_sources'].items()},
                draws_sha256=cfg['sampler']['draws']['sha256'], schedule_sha256=cfg['sampler']['schedule']['sha256'],
                frozen_directions_sha256=cfg['directions']['sha256'], proxy_contract_sha256=cfg['proxy_contract']['sha256'],
                max_steps=END, training_host=cfg['expected_host'], world_size=world_size,
                dropout_policy=DROPOUT_POLICY, data_location=cfg['data_location'])


def sampling_arrays(cfg, source):
    return parent_factory(cfg['parent_sources']).sampling_arrays(cfg, source)


def compare_model_spec(cfg, stored, rebuilt, source):
    need(stored == rebuilt, 'Canonical H30 backbone checkpoint model specification differs')
    return dict(applied=False, canonical_declared_SC10_path=source['atoms'], source_sha256=ATOMS_SHA)


def open_data(cfg, source, owning):
    """Same D0 loader and manifest checks, with byte-pinned SQLite locations."""
    from adapter.d0_adapter import D0Dataset, dependencies, open_readonly

    pool = pin(cfg['data_location']['pool'])
    index = pin(cfg['data_location']['draw_index'])
    manifest = open_readonly(source['data_manifest'])
    try:
        counts = dict(manifest.execute('SELECT split,count(*) FROM samples GROUP BY split'))
        need(counts == {'train': 1281209, 'monitor': 1280}, 'Frozen D0 manifest denominator differs')
        need(manifest.execute('SELECT count(*) FROM excluded').fetchone()[0] == 0, 'Frozen D0 exclusions differ')
        binding = {row[0]: json.loads(row[1]) for row in manifest.execute('SELECT key,value FROM contract')}
        for key in ('pool', 'draw_index', 'draws', 'schedule'):
            need(Path(binding[key]).resolve() == Path(source[key]).resolve(), 'Frozen manifest path differs: '+key)
        legacy, atoms = dependencies(source['legacy'], source['atoms'])
        data = owning.Data.__new__(owning.Data)
        data.source = D0Dataset(pool, index, legacy, atoms)
        data.manifest = manifest
        data.atoms = atoms
        data.cache = OrderedDict()
        return data
    except BaseException:
        manifest.close()
        raise
