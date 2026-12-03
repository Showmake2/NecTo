"""Read frozen BB150k single-mask contact contributions on registered structures."""

import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path
import sys


AA = 'ACDEFGHIKLMNPQRSTVWY'
PROJECT = Path('/cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3')
PAPER = PROJECT / 'paper_results_BB150k_20261115_v1'
CASE_HELPER = PAPER / 'result4_atom/p53/code_v2'
KERNEL = PAPER / 'code_v2/result2/NecTo_score_BB150k_stability.py'
RUNTIME = PAPER / 'result2/inputs/runtime.json'


def key(row):
    return row['chain'], int(row['residue']), row['insertion_code'], row['atom_name']


def atom_label(atom):
    chain, res, insertion, name = atom
    return f'{chain}:{res}{insertion}:{name}'


def atom_results(case, spec, environment):
    chain, residue, _ = spec['partner']
    first, second = spec['alternatives']
    wild = spec['target'][2]
    index = tuple(AA.index(code) for code in (wild, first, second))
    opposite = {key(row): [row['c20'][idx] for idx in index]
                for row in environment['atom_tables'] if row['chain'] in spec.get('peer_chains', chain)}
    support = {key(row): row for row in environment['membership'] if row['chain'] in spec.get('peer_chains', chain)}
    anchors = [(chain, residue, '', atom) for atom in spec['partner_atoms']]
    gaps = {atom: candidate[1] - candidate[2] for atom, candidate in opposite.items()}
    within_partner = {atom: gap for atom, gap in gaps.items() if atom[:3] == anchors[0][:3]}
    partner_l1 = math.fsum(abs(gap) for gap in within_partner.values())
    same_residue = {atom: gap for atom, gap in within_partner.items() if atom not in anchors}
    partner_absolute_state = [math.fsum(abs(opposite[atom][i]) for atom in within_partner) for i in range(3)]
    same_residue_best = max(same_residue, key=same_residue.get) if same_residue else None
    results = []
    for atom, distance in zip(anchors, spec['author_native_distance_A']):
        member = support.get(atom)
        if atom in opposite:
            status = 'supported'
        elif member is None:
            status = 'not_in_common48'
        elif member['missing']:
            status = 'missing_coordinate'
        else:
            status = 'out_of_support'
        wt, loss, retain = opposite.get(atom, (None, None, None))
        gap = gaps.get(atom)
        results.append(dict(
            pdb=case, contact=spec['case'], category=spec['category'],
            target=f'{spec["target"][0]}:{spec["target"][1]}:{wild}',
            partner_atom=atom_label(atom), distance_A=distance, loss_aa=first, retain_aa=second,
            status=status, c_wt=wt, c_loss=loss, c_retain=retain, loss_minus_retain=gap,
            rank_opposite=1 + sum(score > gap for score in gaps.values()) if gap is not None else None,
            n_opposite=len(gaps), n_partner_other=len(same_residue),
            n_partner_supported=len(within_partner), partner_l1_delta=partner_l1,
            n_partner_observed=spec.get('n_partner_observed'),
            n_partner_common48=sum(1 for candidate_atom in support if candidate_atom[:3] == anchors[0][:3]),
            partner_signed_delta=math.fsum(within_partner.values()),
            rank_partner_abs=1 + sum(abs(score) > abs(gap) for score in within_partner.values()) if gap is not None else None,
            frac_partner_abs_delta=abs(gap) / partner_l1 if gap is not None and partner_l1 else None,
            frac_partner_abs_wt=abs(wt) / partner_absolute_state[0] if wt is not None and partner_absolute_state[0] else None,
            frac_partner_abs_retain=abs(retain) / partner_absolute_state[2] if retain is not None and partner_absolute_state[2] else None,
            max_partner_other=same_residue.get(same_residue_best),
            max_partner_other_atom=atom_label(same_residue_best) if same_residue_best else None,
        ))
    return results


def group_result(case, spec, environment):
    """Summarize a predefined atom group only when all its anchors are supported."""
    chain, residue, partner_aa = spec['partner']
    wild = spec['target'][2]
    loss, retain = spec['alternatives']
    indices = tuple(AA.index(code) for code in (wild, loss, retain))
    opposite = {key(row): tuple(row['c20'][index] for index in indices)
                for row in environment['atom_tables'] if row['chain'] in spec.get('peer_chains', chain)}
    partner = {atom: values for atom, values in opposite.items()
               if atom[:3] == (chain, residue, '')}
    anchors = [(chain, residue, '', atom) for atom in spec['partner_atoms']]
    scored = [partner[atom] for atom in anchors if atom in partner]

    def totals(values):
        return tuple(math.fsum(terms) for terms in zip(*values)) if values else (None,) * 3

    complete = len(scored) == len(anchors)
    partner_l1 = math.fsum(abs(values[1]-values[2]) for values in partner.values())
    group_l1 = math.fsum(abs(values[1]-values[2]) for values in scored) if complete else None
    c_wt, c_loss, c_retain = totals(scored) if complete else (None,) * 3
    p_wt, p_loss, p_retain = totals(list(partner.values()))
    member = [key(row) for row in environment['membership']
              if row['chain'] == chain and int(row['residue']) == residue
              and row['insertion_code'] == '']
    return dict(
        pdb=case, contact=spec['case'], category=spec['category'],
        target=f'{spec["target"][0]}:{spec["target"][1]}:{wild}',
        partner=f'{chain}:{residue}:{partner_aa}', group_atoms=';'.join(spec['partner_atoms']),
        missing_group_atoms=';'.join(atom[-1] for atom in anchors if atom not in partner),
        status='supported' if complete else 'incomplete_group_support',
        n_group_supported=len(scored), n_group_total=len(anchors),
        n_partner_supported=len(partner), n_partner_in_common48=len(member),
        n_partner_observed=spec.get('n_partner_observed'),
        n_opposite_supported=len(opposite),
        partner_l1_delta=partner_l1, group_l1_delta=group_l1,
        frac_partner_abs_delta=group_l1 / partner_l1 if complete and partner_l1 else None,
        loss_aa=loss, retain_aa=retain,
        c_wt=c_wt, c_loss=c_loss, c_retain=c_retain,
        loss_minus_wt=c_loss-c_wt if complete else None,
        loss_minus_retain=c_loss-c_retain if complete else None,
        loss_minus_retain_mean=(c_loss-c_retain)/len(anchors) if complete else None,
        partner_c_wt=p_wt, partner_c_loss=p_loss, partner_c_retain=p_retain,
    )


def main():
    args = argparse.ArgumentParser()
    for name in ('contract', 'pdb', 'startup', 'output'):
        args.add_argument(f'--{name}', type=Path, required=True)
    args = args.parse_args()
    args.output.mkdir(exist_ok=False)
    sys.path.insert(0, str(CASE_HELPER))
    from p53_common import load, need, read, ref, sha
    from NecTo_score_p53_BB150k import geometry_parser, poison_gate, process_gate
    import torch

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    need(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8', 'deterministic CUDA configuration required')
    process = process_gate(args.startup, torch)
    contract = read(args.contract)
    pdb = contract['pdb_id']
    need(sha(args.pdb) == contract['structure_sha256'], 'deposited input hash changed')
    kernel = load(KERNEL, 'NecToFig3MultiBB150kKernel')
    runtime = read(RUNTIME)
    checkpoint, factory, r1, scoring, config = kernel.bind_runtime(runtime)
    model, payload = factory.load_checkpoint(checkpoint, device='cuda:0',
                                             config={'formal_training_config': runtime['formal_training_config']})
    need((payload['step'], payload['variant'], payload['seed']) == (150000, 'H30_atom_bb_allKreg', 42), 'checkpoint identity')
    request = read(Path(config['run_dir']) / 'evaluation_queue/step150000.json')
    need(request['checkpoint_sha256'] == contract['checkpoint_sha256'] and payload['identity'] == request['identity'], 'checkpoint request')
    need(scoring.ALPHABET == AA and not model.training and model.base.features.augment_eps == 0, 'scoring assumptions')
    from proteinpotts import atoms
    from evaluation import production_inputs

    elements = atoms.element_table()
    scoring.validate_atom_source(atoms.ATOM_NAMES, elements, ref(atoms.__file__))
    parser_path = CASE_HELPER / 'ppi_geometry_source.py'
    geometry = geometry_parser(parser_path, torch, atoms)
    groups = contract.get('partner_chain_groups', contract['chains'])
    need(len(groups) == 2 and sorted(''.join(groups)) == contract['chains'], 'invalid partner-chain grouping')
    chain_to_partner = {chain: i for i, group in enumerate(groups) for chain in group}
    if not groups[1]:
        import inspect
        import textwrap
        geometry.load_complex_item.__globals__['load_upstream']()
        from pottsenergy import ppi
        # Reuse the owning parser, with only its requirement for a second chain group relaxed.
        code = textwrap.dedent(inspect.getsource(ppi.load_complex))
        old = "if not left or not right or len(set(left + right))"
        need(code.count(old) == 1, 'owning geometry parser changed')
        mode_globals = dict(vars(ppi))
        exec(compile(code.replace(old, "if not left or len(set(left + right))"),
                     ppi.__file__, "exec"), mode_globals)
        code = textwrap.dedent(inspect.getsource(geometry.load_complex_item))
        old = "    from pottsenergy.ppi import load_complex"
        need(code.count(old) == 1, 'owning atom loader changed')
        atom_globals = dict(geometry.load_complex_item.__globals__, load_complex=mode_globals['load_complex'])
        exec(compile(code.replace(old, "    # The scoped loader handles a native monomer."), str(parser_path),
                     "exec"), atom_globals)
        item, structure = atom_globals['load_complex_item'](str(args.pdb), *groups)
    else:
        item, structure = geometry.load_complex_item(str(args.pdb), *groups)
    residues = list(structure.residue_ids)
    need(sorted({res[0] for res in residues}) == contract['chains'], 'wrong author chain selection')
    need(all(int(item['partner'][i]) == chain_to_partner[res[0]] for i, res in enumerate(residues)), 'wrong partner assignment')
    ids, changes, positions = [], [], {}
    for spec in contract['contrasts']:
        chain, residue, native, _ = spec['target']
        pos = residues.index((chain, residue, ''))
        partner = residues.index((*spec['partner'][:2], ''))
        need(structure.sequence[pos] == native and structure.sequence[partner] == spec['partner'][2], 'registered identity differs')
        need(bool(item['mask'][pos]) and bool(item['mask'][partner]), 'incomplete target or partner backbone')
        same_chain = chain == spec['partner'][0]
        need(same_chain == bool(spec['geometry']['same_chain']), 'registered chain scope differs')
        if same_chain:
            need(pos != partner and abs(pos-partner) >= 4, 'registered intrachain contact is too local')
        spec['peer_chains'] = spec['partner'][0]
        need(bool(spec['partner_atoms']) and len(set(spec['partner_atoms'])) == len(spec['partner_atoms'])
             and len(spec['partner_atoms']) == len(spec['author_native_distance_A']), 'invalid atom-group registration')
        need(len(spec['alternatives']) == 2 and len(set((native, *spec['alternatives']))) == 3,
             'contrast requires WT, removal, and retaining identities')
        if pos in positions:
            positions[pos].append(spec)
            continue
        positions[pos] = [spec]
        for choice, code in enumerate(AA):
            ids.append(f'{chain}:{residue}:{native}>{code}')
            changes.append({pos: choice})
    graph = production_inputs.common_g1_from_relaxed_wt(item, 'cuda:0')
    owner_graph = model.base.features._dist(item['X'][None, :, 1].cuda(), item['mask'][None].float().cuda())[1]
    need(torch.equal(graph, owner_graph), 'geometry common48 differs from owning model')
    pins = {'contract': ref(args.contract), 'pdb': ref(args.pdb), 'runtime': ref(RUNTIME), 'kernel': ref(KERNEL),
            'parser': ref(parser_path), 'script': ref(Path(__file__)), 'graph_sha256': r1.tensor_sha(graph)}
    chain_pair = '_'.join(groups)
    prepared = production_inputs.PreparedContext(f'{pdb}_{chain_pair}_native', tuple(ids), tuple(changes), item, structure, item, item, graph, pins)
    poison = {str(pos): poison_gate(item, pos, graph, r1, scoring, elements, torch) for pos in positions}
    digest = scoring.model_state_sha(model)
    prediction, detail = scoring.score_context(model, prepared, elements, atoms.ATOM_NAMES, 'cuda:0')
    nsite = len(positions)
    need(len(prediction) == 20 * nsite and len(detail['masks']) == nsite and detail['forward_calls'] == 2 * nsite, 'single-mask coverage')
    need(all(row['unique_HH_pairs'] == 0 for mask in detail['masks'] for row in mask['environments'].values() if not row.get('empty_target_partner')), 'unexpected HH score')
    need(all(param.grad is None for param in model.parameters()) and scoring.model_state_sha(model) == digest, 'model changed')
    need(sha(checkpoint) == contract['checkpoint_sha256'], 'checkpoint bytes changed')

    rows, groups = [], []
    for mask in detail['masks']:
        pos, = mask['target_positions']
        environment = mask['environments']['C']
        for spec in positions[pos]:
            rows.extend(atom_results(pdb, spec, environment))
            groups.append(group_result(pdb, spec, environment))
    for filename, records in (('readout.csv', rows), ('group_readout.csv', groups)):
        with (args.output / filename).open('x', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    with gzip.open(args.output / 'raw_atom_output.json.gz', 'wt', encoding='utf-8') as handle:
        json.dump(dict(context=detail, predictions=prediction, author_residues=residues,
                       sequence=structure.sequence), handle, allow_nan=False)
    with (args.output / 'completion.json').open('x', encoding='utf-8') as handle:
        json.dump(dict(state='complete', pdb=pdb, checkpoint=ref(checkpoint), pins=pins, process=process,
                       fixed_singlemask_checks=poison, targets=nsite, candidate_states=len(prediction),
                       forward_calls=detail['forward_calls'], max_closure_error=detail['maximum_closure_error'],
                       files={p.name: ref(p) for p in sorted(args.output.iterdir()) if p.name != 'completion.json'}), handle,
                  allow_nan=False, indent=2)
        handle.write('\n')


if __name__ == '__main__':
    main()

