"""Load an exact H30 backbone-atom checkpoint for the native R2 PPI scorer."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_checkpoint(checkpoint_path, *, device, config):
    reference = config['formal_training_config']
    path = Path(reference['path'])
    if sha(path) != reference['sha256']:
        raise ValueError('H30 backbone training config SHA differs')
    cfg = json.loads(path.read_text(encoding='utf-8-sig'))
    helper = cfg['train_sources']['h30_atom_bb_factory.py']
    local = Path(__file__).resolve().with_name('h30_atom_bb_factory.py')
    if Path(helper['path']).resolve() != local or sha(local) != helper['sha256']:
        raise ValueError('H30 backbone factory helper pin differs')
    name = 'NecToH30AtomBBEvalHelpers'
    spec = importlib.util.spec_from_file_location(name, local)
    f = importlib.util.module_from_spec(spec)
    sys.modules[name] = f
    spec.loader.exec_module(f)
    original = f.validate_config(cfg, path)
    for field in ('factory_source', 'scoring_package', 'scoring_source_pins', 'run_dir'):
        if field in config:
            f.need(config[field] == cfg[field], 'PPI arm binding differs: '+field)
    configured = f.configure(cfg, original)
    a10, source, _, _, _, _ = configured

    import torch

    payload = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    step = payload['step']
    f.need(payload['schema'] == a10.CHECKPOINT_SCHEMA and payload['variant'] == f.VARIANT
           and payload['seed'] == cfg['seed'] and payload['training_config'] == f.ref(path.resolve(), reference['sha256']),
           'Wrong H30 backbone checkpoint identity')
    f.need(type(step) is int and 0 <= step <= f.END and step % f.INTERVAL == 0
           and Path(checkpoint_path).resolve() == Path(cfg['run_dir'])/'checkpoints'/f'step{step:06d}.pt',
           'Wrong H30 backbone checkpoint node')
    world_size = payload['identity']['world_size']
    f.need(payload['identity'] == f.identity(cfg, reference['sha256'], original, configured, world_size),
           'H30 backbone checkpoint provenance differs')
    model, base, model_spec, _ = f.build_model(cfg, configured, device)
    f.need(payload['base_config'] == base, 'H30 backbone base config differs')
    bridge = f.compare_model_spec(cfg, payload['model_spec'], model_spec, source)
    model.load_state_dict(payload['model'], strict=True)
    model.eval()
    f.need(all(not value.is_floating_point() or bool(torch.isfinite(value).all())
               for value in model.state_dict().values()), 'Nonfinite H30 backbone checkpoint')
    model.formal_eval_metadata_bridge = bridge
    return model, payload
