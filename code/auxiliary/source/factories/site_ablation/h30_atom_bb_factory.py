"""Figure 4e model/config binding around the original full BB trainer."""

import importlib.util
from pathlib import Path
import sys


ROOT = Path('/cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3')
ORIGINAL = ROOT / 'formal_H30_atom_bb_20261111'
EXPERIMENT = ROOT / 'figure4e_self_ablation_20261124_v1'
ORIGINAL_CONFIG = ORIGINAL / 'configs/H30_atom_bb_allKreg.json'
ORIGINAL_CONFIG_SHA = '1efe568050cbbb3e442be405ef1a5ad04a61d53eaaa653f8b9e458077a89f35c'
STEP_ZERO = ORIGINAL / 'runs/H30_atom_bb_allKreg/checkpoints/step000000.pt'
STEP_ZERO_SHA = '4c28fb46ccae5b0e26a034bbc882c1604b3ced7668f90800267853b7887a13bc'
FULL_FINAL = ORIGINAL / 'runs/H30_atom_bb_allKreg/checkpoints/step150000.pt'
FULL_FINAL_SHA = 'a51395cc5e4d4862c163e2ffb0e9a65422153b3e9f4ee16ffe896906a306d890'
ARMS = {'node': 'H30BB150k_NodeSiteEnergy', 'none': 'H30BB150k_NoSiteEnergy'}
END = 150000
INTERVAL = 10000
WORLD_SIZES = (2,)
VARIANT = 'NecTo_Fig4e_SiteEnergyAblation'


def _original_factory():
    name = 'NecToOriginalH30AtomBBFactory'
    if name not in sys.modules:
        import hashlib

        path = ORIGINAL / 'code/train/h30_atom_bb_factory.py'
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != '9477f5b4661233b0d89b8d41aaaeb0de95df4a72c7f25d7aed6014aad8dda0c6':
            raise ValueError('Original H30 BB factory source differs')
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_original = _original_factory()
need = _original.need
read = _original.read
sha = _original.sha
ref = _original.ref
pin = _original.pin
imported = _original.imported
parent_factory = _original.parent_factory
sampling_arrays = _original.sampling_arrays
compare_model_spec = _original.compare_model_spec


def open_data(cfg, source, owning):
    return _original.open_data(cfg, source, owning)


def load_config(path, digest):
    cfg = read(pin(ref(path, digest)))
    mode = cfg['site_energy_kind']
    need(mode in ARMS, 'Unknown site-energy ablation')
    arm = ARMS[mode]
    need(Path(path).resolve() == EXPERIMENT / 'configs' / f'{arm}.json'
         and Path(cfg['run_dir']) == EXPERIMENT / 'runs' / arm,
         'Ablations use isolated configuration and run directories')
    need(cfg['expected_host'] in ('pro6000-1', 'pro6000-2'), 'Unrecognized training host')
    base_cfg, original = _original.load_config(ORIGINAL_CONFIG, ORIGINAL_CONFIG_SHA)
    expected_pins = read(EXPERIMENT / 'code_pins.json')
    need(cfg['code_pins_sha256'] == sha(EXPERIMENT / 'code_pins.json'), 'Ablation source manifest changed')
    for relative, source_hash in expected_pins.items():
        pin(ref(EXPERIMENT / relative, source_hash))
    expected = updated_config(base_cfg, mode, cfg['expected_host'], expected_pins)
    need(cfg == expected, 'Ablation differs from the frozen full-data training contract')
    # The checkpoint payload is unique to one arm for downstream dispatch.
    global VARIANT
    VARIANT = arm
    return cfg, original


def updated_config(base, mode, host, code_pins):
    arm = ARMS[mode]
    expected = dict(
        base,
        schema='NecTo_Fig4e_SiteEnergyAblation_v1',
        variant=arm,
        site_energy_kind=mode,
        max_steps=END,
        world_sizes=list(WORLD_SIZES),
        expected_host=host,
        run_dir=str(EXPERIMENT / 'runs' / arm),
        model_directory=str(EXPERIMENT / 'code/model'),
        code_pins_sha256=sha(EXPERIMENT / 'code_pins.json'),
        original_training_config=ref(ORIGINAL_CONFIG, ORIGINAL_CONFIG_SHA),
        original_step0=ref(STEP_ZERO, STEP_ZERO_SHA),
        full_reference_step150000=ref(FULL_FINAL, FULL_FINAL_SHA),
    )
    expected['model_source_pins'] = {
        name: code_pins[f'code/model/{name}'] for name in base['model_source_pins']
    }
    expected['train_sources'] = dict(base['train_sources'])
    for name in ('h30_atom_bb_factory.py', 'NecTo_H30_atom_bb_rank.py',
                 'NecTo_launch_H30_atom_bb.py', 'ddp_update.py'):
        expected['train_sources'][name] = ref(
            EXPERIMENT / 'code/train' / name, code_pins[f'code/train/{name}']
        )
    return expected


def configure(cfg, original):
    return _original.configure(cfg, original)


def build_model(cfg, configured, device, *, atoms=None, verify_initial=False):
    import torch

    model, base, spec, initialization = _original.build_model(
        cfg, configured, device, atoms=atoms, verify_initial=verify_initial
    )
    checkpoint = torch.load(pin(cfg['original_step0']), map_location='cpu', weights_only=False)
    need(checkpoint['step'] == 0 and checkpoint['seed'] == 42, 'Original scratch seed or step differs')
    values = checkpoint['model']
    state = model.state_dict()
    need(set(values) == set(state), 'Full scratch tensor keys differ')
    for name, value in state.items():
        need(torch.equal(value.detach().cpu(), values[name]), 'Full scratch tensor differs: '+name)
    mode = cfg['site_energy_kind']
    model.necto_site_energy_kind = mode
    del model.self_net
    if mode == 'node':
        # Allocate the new head in a forked CPU stream; keep training RNG unchanged.
        devices = [torch.cuda.current_device()] if torch.device(device).type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(cfg['seed'] + 74107)
            model.node_site_energy_head = torch.nn.Linear(model.base.node_init.numel(), 20).to(model.base.node_init)
    spec = dict(spec, site_energy_kind=mode, site_energy_head='masked_post_message_node_linear_20' if mode == 'node' else 'zero',
                original_step0=cfg['original_step0'], ablation_factory=cfg['train_sources']['h30_atom_bb_factory.py'])
    if verify_initial:
        retained = {name: value for name, value in model.state_dict().items() if name in values}
        removed = sorted(set(values) - set(retained))
        need(removed and all(name.startswith('self_net.') for name in removed), 'A non-SelfNet state key was removed')
        need(all(torch.equal(value.detach().cpu(), values[name]) for name, value in retained.items()),
             'An original retained tensor differs after ablation construction')
        initialization.update(
            site_energy_kind=mode,
            parameters=sum(value.numel() for value in model.parameters()),
            retained_tensors_exact=len(retained),
            removed_self_net_tensors=removed,
            new_parameter_names=sorted(set(model.state_dict()) - set(retained)),
            original_step0=cfg['original_step0'],
        )
    return model, base, spec, initialization


def identity(cfg, config_sha, original, configured, world_size):
    original_identity = _original.identity(cfg, config_sha, original, configured, world_size)
    return dict(original_identity, variant=cfg['variant'], max_steps=END,
                initialization='exact_retained_tensors_from_original_full_seed42_step0',
                authorization='user_approved_figure4d_e_20261124',
                site_energy_kind=cfg['site_energy_kind'],
                original_step0=cfg['original_step0'],
                full_reference_step150000=cfg['full_reference_step150000'])
