#!/usr/bin/env python3
"""Publish the independent H30-atom 200k config and model-pinned scorer."""
import argparse
import hashlib
import json
from pathlib import Path
import h30_atom_factory as f


def main(args):
    root = args.root.resolve()
    new = root/'formal_H30_atom_20261110'
    code = Path(__file__).resolve().parent
    f.need(code == new/'code/train', 'Deploy trainer under the independent code/train directory')
    config_path = new/'configs'/f'{f.VARIANT}.json'
    run = new/'runs'/f.VARIANT
    f.need(not config_path.exists() and not run.exists(), 'Fresh config/run already exists')
    a10, originals, sampler, proxy_contract = f.frozen_inputs(root)
    original = f.read(f.pin(a10))
    directions = args.directions or root/'future/H30_frozen_CPU960_v1/directions960.f64le'
    f.need(args.directions_sha256 == f.DIRECTIONS_SHA, 'Use the frozen H30 CPU960 directions SHA')
    directions = f.ref(directions.resolve(), args.directions_sha256)
    f.pin(directions)
    f.pin(proxy_contract)
    for item in originals.values():
        f.pin(item)
    model_directory = new/'code/model'
    for name, digest in f.MODEL.items():
        f.pin(f.ref(model_directory/name, digest))
    sources = {name: f.ref(code/name) for name in f.TRAIN_FILES}
    scoring_dir = new/'code/scoring'
    scoring_pins = {}
    for name, raw in f.scoring_bytes(root).items():
        scoring_pins[name] = hashlib.sha256(raw).hexdigest()
        target = scoring_dir/name
        if target.exists():
            f.pin(f.ref(target, scoring_pins[name]))
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(raw)
    cfg = dict(schema=f.SCHEMA, project_root=str(root), variant=f.VARIANT, seed=42, max_steps=f.END,
               checkpoint_interval=f.INTERVAL, recovery_interval_seconds=1800,
               minimum_free_mib=original['minimum_free_mib'], run_dir=str(run),
               owner_code_root=original['owner_code_root'], source_config=original['source_config'],
               a10_config=a10, a10_sources=originals, sampler=sampler, regularizer=original['regularizer'],
               directions=directions, proxy_contract=proxy_contract, model_directory=str(model_directory), model_source_pins=f.MODEL,
               train_sources=sources, factory_source=sources['eval_factory.py'],
               scoring_package=str(scoring_dir), scoring_source_pins=scoring_pins)
    f.validate_config(cfg, config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open('x', encoding='utf-8') as stream:
        json.dump(cfg, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(path=str(config_path), sha256=f.sha(config_path), run_dir=str(run),
                          variant=f.VARIANT, factory_source=cfg['factory_source'],
                          scoring_package=cfg['scoring_package'], scoring_source_pins=scoring_pins)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--directions', type=Path)
    parser.add_argument('--directions-sha256', default=f.DIRECTIONS_SHA)
    main(parser.parse_args())
