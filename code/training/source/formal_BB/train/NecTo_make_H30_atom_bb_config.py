#!/usr/bin/env python3
"""Publish the seed-42 H30 backbone-atom training configuration."""

import argparse
import json
from pathlib import Path

import h30_atom_bb_factory as f


def build(args):
    root = args.root.resolve()
    new = root/'formal_H30_atom_bb_20261111'
    code = new/'code/train'
    f.need(Path(__file__).resolve().parent == code, 'Deploy the builder under the new code/train directory')
    path = new/'configs'/f'{f.VARIANT}.json'
    run = new/'runs'/f.VARIANT
    f.need(not path.exists() and not run.exists(), 'Fresh config or run already exists')
    parents = f.parent_sources(root)
    frozen = f.frozen_inputs(root, parents)
    original = f.read(f.pin(frozen['a10_config']))
    source = f.read(f.pin(original['source_config']))
    locations = f.data_locations(root, source, args.pool, args.draw_index)
    for item in locations.values():
        f.pin(item)
    train_sources = {name: f.ref(code/name) for name in f.TRAIN_FILES}
    model_dir = new/'code/model'
    score_dir = new/'code/scoring'
    model_pins = {name: f.sha(model_dir/name) for name in f.MODEL_FILES}
    score_pins = {name: f.sha(score_dir/name) for name in f.SCORING_FILES}
    cfg = dict(schema=f.SCHEMA, project_root=str(root), expected_host=args.host, variant=f.VARIANT, seed=42,
               max_steps=f.END, checkpoint_interval=f.INTERVAL, recovery_interval_seconds=1800,
               world_sizes=list(f.WORLD_SIZES), dropout_policy=f.DROPOUT_POLICY, run_dir=str(run),
               minimum_free_mib=original['minimum_free_mib'], regularizer=original['regularizer'],
               owner_code_root=original['owner_code_root'], source_config=original['source_config'],
               parent_sources=parents, data_location=locations, train_sources=train_sources,
               factory_source=train_sources['eval_factory.py'], model_directory=str(model_dir),
               model_source_pins=model_pins, scoring_package=str(score_dir), scoring_source_pins=score_pins, **frozen)
    f.validate_config(cfg, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(cfg, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return dict(path=str(path), sha256=f.sha(path), run_dir=str(run), variant=f.VARIANT,
                factory_source=cfg['factory_source'], scoring_package=str(score_dir), scoring_source_pins=score_pins)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--host', choices=('pro6000-1', 'pro6000-2'), required=True)
    parser.add_argument('--pool', type=Path)
    parser.add_argument('--draw-index', type=Path)
    print(json.dumps(build(parser.parse_args())), flush=True)
