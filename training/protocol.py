"""Frozen merged A1 optimizer/update schedule; no model or GPU imports."""
import math

KINDS = ('single', 'pair', 'block', 'all')

def learning_rate(step):
    """Zero-based update. Original <=100k cosine, then constant endpoint."""
    if not isinstance(step, int) or step < 0:
        raise ValueError('step must be a nonnegative integer')
    step = min(step, 100000)
    scale = ((step + 1) / 1000 if step < 1000 else
             .1 + .9 * .5 * (1 + math.cos(math.pi * (step - 1000) / 99000)))
    return 3e-4 * scale

def stage(step):
    return 'base_100k' if step < 100000 else 'continuation_100k_to_150k'

def validate_settings(config):
    expected = {'seed': 42, 'effective_batch': 16, 'microbatch_tokens': 3000,
                'coordinate_noise': .2, 'regularizer': 1e-4, 'grad_clip': 1.,
                'learning_rate_horizon': 100000, 'target_steps': 150000}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f'Frozen main-model setting changed: {key}={config.get(key)!r}; expected {value!r}')
    if config.get('sampling_arm') != 'A1':
        raise ValueError('This entry point implements the merged A1 main model only')
    return expected
