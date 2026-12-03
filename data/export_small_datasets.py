"""Export the small folding datasets from the frozen Result 2 tables."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import hashlib
import json
from pathlib import Path
import gzip

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT / 'data/small_datasets/folding')
    args = p.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError('Choose a new output directory: ' + str(out))
    base = ROOT / 'data/paper/result_02'
    inputs = [base / 'folding/raw_backgrounds.csv.gz', base / 'folding/raw_units_scores.csv.gz',
              base / 'inference/stability/source_row_membership.csv.gz']
    with gzip.open(inputs[0], 'rt', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        background_fields = reader.fieldnames
        backgrounds = [r for r in reader if r['family'] != 'MegaScale']
    family_by_group = {r['group']: r['family'] for r in backgrounds}
    families = sorted(set(family_by_group.values()))
    out.mkdir(parents=True)
    records = {family: {'backgrounds': 0, 'units': 0, 'source_rows': 0} for family in families}
    for family in families:
        dest = out / family
        dest.mkdir()
        with (dest / 'backgrounds.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=background_fields)
            writer.writeheader()
            for row in backgrounds:
                if row['family'] == family:
                    writer.writerow(row)
                    records[family]['backgrounds'] += 1
    selected = {}
    total_units = 0
    with ExitStack() as stack:
        f = stack.enter_context(gzip.open(inputs[1], 'rt', encoding='utf-8', newline=''))
        reader = csv.DictReader(f)
        writers = {}
        for family in families:
            dst = stack.enter_context(gzip.open(out / family / 'units_scores.csv.gz', 'wt', encoding='utf-8', newline=''))
            writers[family] = csv.DictWriter(dst, fieldnames=reader.fieldnames)
            writers[family].writeheader()
        for row in reader:
            total_units += 1
            family = family_by_group.get(row['group'])
            if family:
                assert row['unit_id'] not in selected, 'Unit identity must be unique'
                selected[row['unit_id']] = family
                writers[family].writerow(row)
                records[family]['units'] += 1
    with ExitStack() as stack:
        f = stack.enter_context(gzip.open(inputs[2], 'rt', encoding='utf-8', newline=''))
        reader = csv.DictReader(f)
        writers = {}
        for family in families:
            dst = stack.enter_context(gzip.open(out / family / 'source_rows.csv.gz', 'wt', encoding='utf-8', newline=''))
            writers[family] = csv.DictWriter(dst, fieldnames=reader.fieldnames)
            writers[family].writeheader()
        for row in reader:
            family = selected.get(row['unit_id'])
            if family:
                writers[family].writerow(row)
                records[family]['source_rows'] += 1
    files = [{'path': f.relative_to(out).as_posix(), 'bytes': f.stat().st_size, 'sha256': sha256(f)}
             for f in sorted(out.rglob('*')) if f.is_file()]
    receipt = {'schema': 'NecTo-small-folding-datasets-v1', 'selection': 'raw_backgrounds.family != MegaScale',
               'numeric_conversion': 'none; original CSV field strings and within-dataset row order retained',
               'inputs': [{'path': f.relative_to(ROOT).as_posix(), 'sha256': sha256(f)} for f in inputs],
               'original_units': total_units, 'selected_units': len(selected), 'families': records, 'files': files}
    (out / 'manifest.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: receipt[k] for k in ['original_units', 'selected_units', 'families']}, indent=2))


if __name__ == '__main__':
    main()
