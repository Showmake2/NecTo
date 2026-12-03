"""Frozen inputs, fresh initialization and identity for H30 plus direct atoms."""
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

VARIANT = 'H30_atom_allKreg'
SCHEMA = 'NecTo_H30_atom_formal200k_config_v1'
END = 200000
INTERVAL = 10000
A10_CONFIG_SHA = 'c81b30d9364eb94f04a1ab81773c8cb0647ad891790b0b339a2929073344aa3e'
A10_CODE = {
    'factory.py': 'c58ccb0157d647d88e86815fb3451382b9ec06b5c4acd7a8b869160ed189ea88',
    'NecTo_train_formal_atom.py': 'ca15238e17cfa7627fb6b3a92d15ebb127192306e3de80ded284d74f94611d9d',
    'eval_factory_v2.py': '0936df0b74ff398651858761e51bdce0f21df876f0bc9c255c2af168a674ca5d',
}
A10_MODEL = 'a13e6bbafc143fd89e5695717477bc56e070c7078b5bededb0d16d76d517dd9b'
MODEL = {
    '__init__.py': '39e906d660550d3a358e529750e69030856cb97fbd736da46db0b4ad7d34fde5',
    'model.py': '0b77c87059adb9aa8e892b2d856380f35cf753217f55565cabc132d5de2fdf60',
    'proxy_bmm.py': '98d6bae2fc5310c8a4f9dbeff97488d0a48098ee2d9e14c6e8fe056848ff1447',
    'proxy_aabb_v3.py': '78d36a332bc039a2f6c4b813e3acee219054c42dd9796250183b641afde7a55e',
}
ORIGINAL_SCORING = {
    '__init__.py': '96ec02239aa5eaef623dfd57310e7c6a5c390de96d745ddc7bffddc7dceb9d67',
    'readout.py': 'ff2600e92347ca3b1cf1dd266dc093c743198c27613ee557a2f3010df2a4de46',
    'selection.py': '8ac5b78b7a7160dadb05db5d0fe199234219d9e6c94cbf4ede23e5d0aa624d68',
    'scoring.py': 'd0f605d445cc2b0809e2b9112b5936f7930fd61db72b7ffbba5b1757d131407c',
}
DIRECTIONS_SHA = '1243626c33f3f95ee81c1518f15190a1140aa090acedcc6b89db27a92b39c0d1'
PROXY_CONTRACT_SHA = '18760d1d759c2cff9da9da9f7de54eb572d56ce8e64bb61195c535bf1c222f51'
SAMPLER = {
    'draws': ('draws_A1.npy', '4c18244780ac0c60421bf76a14ccc33fd5205616ac18384d7842a7fba0ff13bb'),
    'schedule': ('schedule.npy', 'fd1accbbc86cdc089504403d76a37d72c93ce6f625e1f9bc213aebd33acf8c14'),
}
TRAIN_FILES = ('h30_atom_factory.py', 'NecTo_make_H30_atom_config.py', 'NecTo_train_H30_atom.py', 'eval_factory.py')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def ref(path, digest=None):
    return dict(path=str(path), sha256=digest if digest is not None else sha(path))


def pin(item):
    path = Path(item['path'])
    need(path.is_absolute() and sha(path) == item['sha256'], 'Pinned file differs: '+str(path))
    return path


def imported(item, name, *, package=False):
    path = pin(item).resolve()
    if name in sys.modules:
        value = sys.modules[name]
        need(Path(value.__file__).resolve() == path, 'Module source collision: '+name)
        return value
    locations = [str(path.parent)] if package else None
    spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=locations)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def frozen_inputs(root):
    originals = {name: ref(root/'formal_20261108/ATOM'/name, digest) for name, digest in A10_CODE.items()}
    config = ref(root/'contracts/A10_allKreg_formal100k_20261108.json', A10_CONFIG_SHA)
    sampler_dir = root.parent/'fixed_fields_20261106/extension200k/data'
    sampler = {key: ref(sampler_dir/name, digest) for key, (name, digest) in SAMPLER.items()}
    proxy_contract = ref(root/'future/H30_frozen_CPU960_v1/contract.json', PROXY_CONTRACT_SHA)
    return config, originals, sampler, proxy_contract


def scoring_bytes(root):
    directory = root/'future/R2_prepared_closure_source_v3/candidates/r2_prepared_runtime_v3'
    result = {name: pin(ref(directory/name, digest)).read_bytes() for name, digest in ORIGINAL_SCORING.items()}
    old = A10_MODEL.encode('ascii')
    need(result['scoring.py'].count(old) == 1, 'Expected exactly one model source pin in original scoring')
    result['scoring.py'] = result['scoring.py'].replace(old, MODEL['model.py'].encode('ascii'), 1)
    return result


def validate_config(cfg, path):
    root = Path(cfg['project_root']).resolve()
    new = root/'formal_H30_atom_20261110'
    need(cfg['schema'] == SCHEMA and cfg['variant'] == VARIANT and cfg['seed'] == 42, 'Wrong H30 atom config identity')
    need((cfg['max_steps'], cfg['checkpoint_interval'], cfg['recovery_interval_seconds']) == (END, INTERVAL, 1800), 'Wrong formal budget or cadence')
    need(Path(path).resolve() == new/'configs'/f'{VARIANT}.json' and Path(cfg['run_dir']).resolve() == new/'runs'/VARIANT, 'Wrong independent config/run path')
    a10, originals, sampler, proxy_contract = frozen_inputs(root)
    need(cfg['a10_config'] == a10 and cfg['a10_sources'] == originals and cfg['sampler'] == sampler and cfg['proxy_contract'] == proxy_contract, 'Frozen A10/sampler/proxy input differs')
    original = read(pin(a10))
    need(cfg['regularizer'] == original['regularizer'] and cfg['regularizer']['scope'] == 'all_generated_K', 'Wrong all-K objective')
    need(cfg['owner_code_root'] == original['owner_code_root'] and cfg['source_config'] == original['source_config'], 'Frozen model/data builder changed')
    for item in originals.values():
        pin(item)
    need(cfg['directions']['sha256'] == DIRECTIONS_SHA, 'Frozen CPU960 direction SHA differs')
    pin(cfg['directions'])
    pin(proxy_contract)
    model_directory = new/'code/model'
    need(cfg['model_directory'] == str(model_directory) and cfg['model_source_pins'] == MODEL, 'Wrong model package binding')
    for name, digest in MODEL.items():
        pin(ref(model_directory/name, digest))
    train_sources = cfg['train_sources']
    need(set(train_sources) == set(TRAIN_FILES) and cfg['factory_source'] == train_sources['eval_factory.py'], 'Incomplete trainer/factory pins')
    for name, item in train_sources.items():
        need(pin(item).resolve() == new/'code/train'/name, 'Wrong trainer source location')
    expected_score = {name: hashlib.sha256(raw).hexdigest() for name, raw in scoring_bytes(root).items()}
    need(cfg['scoring_package'] == str(new/'code/scoring') and cfg['scoring_source_pins'] == expected_score, 'Scoring source derivation differs')
    for name, digest in expected_score.items():
        pin(ref(new/'code/scoring'/name, digest))
    return original


def load_config(path, digest):
    cfg = read(pin(ref(path, digest)))
    return cfg, validate_config(cfg, path)


def configure(cfg, original):
    a10 = imported(cfg['a10_sources']['factory.py'], 'factory')
    source, owning, native, r2_module, _ = a10.configure(original)
    directory = Path(cfg['model_directory'])
    imported(ref(directory/'__init__.py', MODEL['__init__.py']), 'NecToFormalH30Atom', package=True)
    model = imported(ref(directory/'model.py', MODEL['model.py']), 'NecToFormalH30Atom.model')
    need(issubclass(model.H30AtomModel, r2_module.R2AtomModel), 'H30 atom model has wrong A10 base')
    return a10, source, owning, native, r2_module, model


def build_model(cfg, configured, device, *, atoms=None, verify_initial=False):
    a10, source, owning, native, r2_module, h30 = configured
    import torch
    from training.factory import BuildSpec, build_model

    if atoms is None:
        from adapter.d0_adapter import dependencies
        _, atoms = dependencies(source['legacy'], source['atoms'])
    expected = atoms.element_table()[:, 4:]
    need(expected.shape == (21, 10), 'Wrong owning RF side-chain atom table')
    spec = BuildSpec.from_json(source['build_spec'])
    parent, base, dependencies = build_model(spec, 'H20', cfg['seed'], device)
    directions = h30.load_frozen_directions(pin(cfg['directions']))
    expected_device = expected.to(device)
    model = h30.H30AtomModel(parent, expected_device, frozen_directions=directions, seed=cfg['seed'], record_chunk=4096).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    need(parameters == 8123405, 'H30 atom parameter count differs from A10')
    initialization = None
    if verify_initial:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.device(device).type == 'cuda' else []):
            reference = r2_module.R2AtomModel(parent, expected_device, seed=cfg['seed'], record_chunk=4096).to(device)
            actual_sha = owning.state_digest(model.state_dict())
            reference_sha = owning.state_digest(reference.state_dict())
            need(actual_sha == reference_sha, 'H30 atom initialization differs from fresh A10')
        initialization = dict(fresh_A10_state_sha256=reference_sha, H30_atom_state_sha256=actual_sha, exact_match=True, parameters=parameters)
    model_spec = dict(owner_code_root=cfg['owner_code_root'], model_directory=cfg['model_directory'],
                      BuildSpec=a10.json_safe(asdict(spec)), source_config=cfg['source_config'],
                      expected_SC10_source=ref(Path(atoms.__file__).resolve()), expected_SC10_sha256=native.tensor_sha(expected),
                      dependencies=a10.json_safe(dependencies), model_source_pins=MODEL,
                      directions=cfg['directions'], proxy_contract=cfg['proxy_contract'])
    return model, base, model_spec, initialization


def identity(cfg, config_sha, original, configured):
    a10, source, _, _, _, _ = configured
    result = a10.make_identity(original, A10_CONFIG_SHA, source)
    return dict(result, variant=VARIANT, config_sha256=config_sha, authorization='user_direct_formal_H30_atom_200k_20261110',
                parent_self='fresh_H20_weights_with_H30_exposure', model_sha256=MODEL['model.py'],
                model_source_sha256=MODEL, base_model_sha256=A10_MODEL,
                formal_source_sha256={name: item['sha256'] for name, item in cfg['train_sources'].items()},
                draws_sha256=SAMPLER['draws'][1], schedule_sha256=SAMPLER['schedule'][1],
                frozen_directions_sha256=DIRECTIONS_SHA, proxy_contract_sha256=PROXY_CONTRACT_SHA, max_steps=END)


def sampling_arrays(cfg, source):
    import numpy as np

    arrays = []
    for key, shape in (('draws', (END*16,)), ('schedule', (END*16, 3))):
        old = np.load(source[key], mmap_mode='r', allow_pickle=False)
        new = np.load(pin(cfg['sampler'][key]), mmap_mode='r', allow_pickle=False)
        need(old.dtype == new.dtype == np.int64 and new.shape == shape and old.shape == (2400000, *shape[1:]), 'Wrong sampler dtype/shape: '+key)
        need(np.array_equal(old, new[:len(old)]), 'Original 150k sampler prefix differs: '+key)
        arrays.append(new)
    return tuple(arrays)


def compare_model_spec(cfg, stored, rebuilt, source):
    bridge = imported(cfg['a10_sources']['eval_factory_v2.py'], 'NecTo_H30_atom_existing_alias_bridge')
    witness = Path(cfg['project_root'])/'future/A10_loader_metadata_witness_v2.json'
    alias = dict(schema='NecTo_SC10_source_path_alias_v1', witness=ref(witness, bridge.WITNESS_SHA),
                 stored_path=bridge.STORED_PATH, rebuilt_path=bridge.REBUILT_PATH,
                 declared_path=bridge.STORED_PATH, source_sha256=bridge.ATOMS_SHA)
    return bridge.compare_spec(stored, rebuilt, alias, source)
