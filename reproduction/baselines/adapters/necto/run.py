"""Current BB150k adapter, keeping generic PDB and frozen-paper graph protocols explicit."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE.parent),str(ROOT/'code/src')]
from runtime import digest, establish_identity


def main():
    identity = establish_identity('NecTo-BB150k',__file__)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=['NecTo'],required=True)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--device',default='cpu')
    args = p.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8-sig'))
    from necto.api import Engine,AA
    from necto import stability_reference
    from proteinpotts import atoms
    import torch
    engine = None; load_error = None; prepared_cache = {}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.input.open(encoding='utf-8') as stream,args.output.open('w',encoding='utf-8') as output:
        for line in stream:
            request=json.loads(line)
            result=dict(id=request['id'],method='NecTo',input_sha256=request['input_sha256'],
                status='error',score=None,model_forward=False,reason=None,protocol_id=None,
                metadata=dict(process=identity,adapter_sha256=digest(__file__),paper_prediction_parity_verified=False))
            try:
                if digest(request['input_path']) != request['input_sha256']: raise ValueError('Input changed after planning')
                if engine is None:
                    if load_error: raise RuntimeError(load_error)
                    try: engine=Engine(config.get('checkpoint'),args.device)
                    except Exception as exc:
                        load_error=f'{type(exc).__name__}: {exc}'; raise
                context=request.get('paper_context',{})
                if request['task']=='binding' and context.get('NecTo_frozen_prepared'):
                    source=Path(context['source_base'])/context['prepared_path']
                    if digest(source)!=context['prepared_sha256']: raise ValueError('Frozen prepared input SHA differs')
                    if str(source) not in prepared_cache:
                        prepared_cache[str(source)]=torch.load(source,map_location='cpu',weights_only=False)
                    pack=prepared_cache[str(source)]
                    if pack['context']!=context['reference_context_id']: raise ValueError('Prepared context differs')
                    metadata=SimpleNamespace(sequence=context['sequence'],residue_ids=tuple(tuple(v) for v in context['residue_keys']))
                    native=''.join(AA[int(v)] if int(v)<20 else 'X' for v in pack['x0']['S'])
                    if native != metadata.sequence or len(metadata.residue_ids) != len(native):
                        raise ValueError('Prepared sequence/residue metadata differs')
                    lookup={key:i for i,key in enumerate(metadata.residue_ids)}
                    if len(lookup) != len(metadata.residue_ids): raise ValueError('Prepared residue map is not unique')
                    changes={}
                    for m in request['mutations']:
                        index=lookup[(m['chain'],m['number'],m['insertion'])]
                        if metadata.sequence[index]!=m['wt']: raise ValueError('Prepared WT differs')
                        changes[index]=AA.index(m['mutant'])
                    value=engine.score_prepared(pack['x0'],changes,metadata=metadata,task='binding',protocol='I',graph=pack['common_g1'].to(args.device))
                    protocol='BB150k-binding-I-frozen-x0-common-g1'
                elif request['input_kind']=='rf14':
                    source=dict(kind='payload',path=request['input_path'],sha256=request['input_sha256'],reference=request['reference_sequence'])
                    item,sequence=stability_reference.load_item(source,atoms,torch)
                    changes={m['sequence_index']:AA.index(m['mutant']) for m in request['mutations']}
                    value=engine.score_prepared(item,changes,task='stability',protocol='interaction_only')
                    protocol='BB150k-folding-RF14-joint-declared-mask-atom-plus-HH'
                else:
                    value=engine.score(request['input_path'],request['mutations'],
                        task='stability' if request['task']=='folding' else 'binding',left=request['left'],right=request['right'],
                        protocol='interaction_only' if request['task']=='folding' else 'I')
                    protocol='BB150k-'+request['task']+'-PDB-WT48-'+('atom-plus-HH' if request['task']=='folding' else 'cross-partner-I-all-orders')
                result.update(score=value['score'],status=value['status'],protocol_id=protocol,
                    model_forward=value['status']!='noop',metadata=dict(result['metadata'],identity=engine.identity,
                    components=value['components'],graph_sha256=value.get('graph_sha256'),maximum_closure_error=value.get('maximum_closure_error')))
            except (FileNotFoundError,ModuleNotFoundError) as exc:result.update(status='missing_asset',reason=f'{type(exc).__name__}: {exc}')
            except Exception as exc:result.update(status='error',reason=f'{type(exc).__name__}: {exc}')
            output.write(json.dumps(result,allow_nan=False)+'\n');output.flush()


if __name__=='__main__':main()
