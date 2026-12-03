"""Scientific function copied unchanged from archived source; see SOURCE_PINS.json."""
from pathlib import Path
import time
CARBON_MAXLEN=600
CARBON_AUTHOR_CHECK_MAXLEN=150
def carbon(state, source, structure, rows, bridge, scratch):
    import torch
    import numpy as np
    result = {row['input_id']: dict(score=0.0, status='ok', chain_scores={}) for row in rows}
    proofs = []
    for chain in dict.fromkeys(key[0] for key in structure.residue_ids):
        involved = [(row, [(site, aa) for site, aa in bridge.effective_changes(row, structure)
                     if structure.residue_ids[site][0] == chain]) for row in rows]
        involved = [(row, changes) for row, changes in involved if changes]
        if not involved:
            continue
        ids = [i for i, key in enumerate(structure.residue_ids) if key[0] == chain]
        positions = structure.residue_index[ids].copy()
        positions -= positions[0]
        length = int(positions[-1])+1
        assert len(set(positions)) == len(ids)
        unsupported = length > CARBON_MAXLEN
        invalid = {row['input_id'] for row, changes in involved if unsupported or any(not structure.mask[i]
                   or structure.sequence[i] not in bridge.AA for i, _ in changes)}
        for identity in invalid:
            result[identity] = dict(score=None, status='NA_native_input_unsupported', reasons=[dict(chain=chain,
                reason=('native_chain_length_gt%d' % CARBON_MAXLEN) if unsupported else 'native_mutation_target_backbone_or_AA_unavailable')])
        valid = [(row, changes) for row, changes in involved if row['input_id'] not in invalid]
        if not valid:
            continue
        started = time.time()
        rc = state['rc']
        xyz, mask = torch.zeros(length, 14, 3), torch.zeros(length, 14, dtype=torch.bool)
        wt, lookup = np.full(length, rc.restype_order_with_x['X'], dtype=int), {}
        for i, j in zip(ids, positions):
            lookup[i] = int(j)
            wt[j] = rc.restype_order_with_x[structure.sequence[i]]
            if structure.mask[i] and structure.sequence[i] in bridge.AA:
                xyz[j, :4] = torch.tensor(structure.coordinates[i])
                mask[j, :4] = True
        feat = dict(name=source['structure']['sha256']+'_'+chain, str_seq='G'*length,
            seq=torch.full((length,), rc.restype_order_with_x['G'], dtype=torch.long), mask=mask[:, 1],
            aatype_unk_mask=torch.ones(length, dtype=torch.bool), atom14_gt_positions=xyz, atom14_gt_exists=mask,
            chain_id=torch.zeros(length, dtype=torch.int32), residue_ids=torch.arange(length), geo_global=xyz[:, 1].mean(0))
        batch = state['collator']([feat], feat_builder=state['builder'])
        with torch.no_grad():
            ret = state['model'](batch, compute_loss=True)
        forward_seconds = time.time()-started
        peak_MB = int(torch.cuda.max_memory_allocated()/2**20) if torch.cuda.is_available() else 0
        site = ret['heads']['seqhead']['logits'][0].cpu().numpy()
        pair = ret['heads']['pairhead']['logits'][0].cpu().numpy().reshape(length, length, 21, 21)
        sm, pm = batch['mask'][0].cpu().numpy(), batch['pair_mask'][0].cpu().numpy()
        assert np.isfinite(site).all() and np.isfinite(pair).all()
        def energy(sequence):
            return float(np.sum(site[np.arange(length), sequence]*sm, dtype=np.float64)+.5*np.sum(
                pair[np.arange(length)[:, None], np.arange(length)[None, :], sequence[:, None], sequence[None, :]]*pm,
                dtype=np.float64))
        ew, first = energy(wt), True
        assert energy(wt.copy())-ew == 0
        for row, changes in valid:
            identity = row['input_id']
            if result[identity]['score'] is None:
                continue
            mutant = wt.copy()
            for i, aa in changes:
                j = lookup[i]
                assert sm[j] and wt[j] == rc.restype_order_with_x[structure.sequence[i]]
                mutant[j] = rc.restype_order_with_x[bridge.AA[aa]]
            value = energy(mutant)-ew
            if first and length <= CARBON_AUTHOR_CHECK_MAXLEN:
                author = float(state['native_mrf'](mutant, site, pair.reshape(length, length, 441), sm, pm)
                    - state['native_mrf'](wt, site, pair.reshape(length, length, 441), sm, pm))
                assert abs(author-value) < 1e-4
                first = False
            result[identity]['score'] += value
            result[identity]['chain_scores'][chain] = value
        proofs.append(dict(chain=chain, native_length=length, simultaneous_MRF=True, native_full_forward=True,
            readout='sum_mutated_chains_MRF_mutant_minus_WT_not_binding_cycle',
            carbon_maxlen=CARBON_MAXLEN, forward_seconds=round(forward_seconds, 3),
            peak_gpu_allocated_MB=peak_MB, n_mutated_rows=len(valid)))
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        del ret, batch, site, pair
    return result, dict(chains=proofs, native_full_recycles_and_feature_builder=True, binding_cycle_claimed=False)
