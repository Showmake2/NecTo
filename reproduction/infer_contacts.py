"""Generate native atom contributions for the 198-structure contact cohort.

Real model forwards; the registered target/partner/atom sets are frozen.
Outputs use the same 48,338 query indices as the supplied reference NPZ files.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def load_registry():
    root=ROOT/'data/paper/result_03/inference/contacts'
    registry={}
    for name in ['contacts_native_v1','contacts_yeast_enzyme_v2','NecTo_full_response_132_v1']:
        with gzip.open(root/name/'roster.json.gz','rt') as f:r=json.load(f)
        for pdb,m in r['proteins'].items():
            path=root/name/'inputs'/f'{pdb}.pdb'
            if m.get('state')=='eligible' and path.is_file():
                if digest(path)!=m['sha256']:raise ValueError('PDB SHA differs: '+str(path))
                registry[pdb]=(path,m)
    with gzip.open(root/'physical_queries.csv.gz','rt') as f:queries=list(csv.DictReader(f))
    groups=defaultdict(list)
    for row in queries:groups[row['pdb']].append(row)
    if len(groups)!=198 or len(queries)!=48338:raise ValueError('Frozen contact registry differs')
    return registry,groups


def merged_context(context,positions,torch):
    # Batched independent single masks, matching the original trajectory scorer.
    n=len(positions)
    out={k:v.expand(n,*v.shape[1:]) for k,v in context.items()}
    batches=torch.arange(n,device=positions.device)
    for key,fill in [('targets',True),('visible',False),('sequence',20),
                     ('sidechain_coordinates',0),('atom_visible',False),('elements',0)]:
        out[key]=out[key].clone();out[key][batches,positions]=fill
    return out


def score_structure(engine,path,meta,rows,batch_size):
    import numpy as np
    import torch
    from necto.pdb_reference import load_complex_item
    from evaluation.r1_scoring_v2 import context_from_prepared
    from necto.bb150k.scoring.scoring import attach_backbone_mask
    from proteinpotts import atoms
    item,st=load_complex_item(path,meta['chain'],'')
    ids={tuple(k):i for i,k in enumerate(st.residue_ids)}
    native=item['S'].to(engine.device)
    _,graph=engine.model.base.features._dist(item['X'][None,:,1].to(engine.device),item['mask'][None].float().to(engine.device))
    context,_,_=context_from_prepared(item,(),'C',graph,engine.elements,engine.device)
    attach_backbone_mask(context,item)
    from reproduction.atom_forward import atom_branch
    geometry_fn,head=atom_branch(engine.model)
    cached=geometry_fn(engine.model,context)
    groups=defaultdict(list)
    for row in rows:
        i=ids[(row['chain'],int(row['target']),'')];j=ids[(row['chain'],int(row['partner']),'')]
        names=atoms.ATOM_NAMES[st.sequence[j]].split()
        slots=[k+10 if k<4 else k-4 for k in [names.index(a) for a in row['partner_atoms'].split()]]
        groups[i].append((int(row['query_index']),j,slots))
    result={};positions=sorted(groups)
    for off in range(0,len(positions),batch_size):
        selected=positions[off:off+batch_size]
        target=torch.tensor(selected,device=engine.device)
        masked=merged_context(context,target,torch)
        bb,ii,jj,ss,channels=head(engine.model,masked,cached)
        if off==0:
            full=engine.model(masked,export_membership=False)
            for key,value in zip(['atom_batch','atom_target','atom_residue','atom_slot'],[bb,ii,jj,ss]):
                if not torch.equal(full[key],value):raise ValueError('Cached atom branch index differs from full forward')
            if not torch.allclose(full['atom_energy'],channels,rtol=0,atol=2e-6):
                raise ValueError('Cached atom branch values differ from full forward')
        if not torch.equal(ii,target[bb]):raise ValueError('Unexpected atom target order')
        values=channels.gather(1,native[ii,None]).flatten().double().cpu().numpy()
        bi,pj,sl=torch.stack((bb,jj,ss)).cpu().numpy()
        unique=(bi*len(st.sequence)+pj)*14+sl
        if len(np.unique(unique))!=len(unique) or not np.isfinite(values).all():raise ValueError('Invalid raw atom output')
        tables=np.full((len(selected),len(st.sequence),14),np.nan,dtype=np.float64)
        tables[bi,pj,sl]=values
        for b,i in enumerate(selected):
            for index,j,slots in groups[i]:
                vals=tables[b,j,slots];partner=tables[b,j];present=np.isfinite(partner)
                n=int(np.isfinite(vals).sum());den=float(np.nansum(np.abs(partner))) if present.any() else np.nan
                signed=float(vals.sum());num=float(np.abs(vals).sum())
                share=num/den if n==len(slots) and den>0 else np.nan
                mask=int(sum(1<<int(s) for s in np.flatnonzero(present)))
                result[index]=(num,den,share,signed,n,int(present.sum()),len(slots),mask)
    indices=np.array(sorted(result),dtype=np.int32);table=np.array([result[i] for i in indices])
    return {'query_index':indices,**{k:table[:,i].astype(np.float64 if i<4 else np.uint16)
            for i,k in enumerate(['num','den','share','wt_signed','n_atoms','n_partner_atoms','n_expected','partner_mask'])}}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--steps',default='150000',help='Comma-separated steps or all (0:10000:150000)')
    ap.add_argument('--device',default='cpu');ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--max-structures',type=int);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--resume',action='store_true',help='Verify and reuse this script\'s existing per-structure shards')
    args=ap.parse_args()
    from reproduction.run import process_identity
    process=process_identity()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import numpy as np
    import torch
    torch.use_deterministic_algorithms(True)
    from necto.api import Engine
    if args.batch_size<1:raise ValueError('batch-size must be positive')
    args.output=args.output.resolve()
    if args.output.is_relative_to(ROOT/'data'):raise ValueError('Output must be separate from data')
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:raise FileExistsError('Choose a new output directory or --resume')
    args.output.mkdir(parents=True,exist_ok=True)
    registry,groups=load_registry();pdbs=sorted(groups)
    if args.max_structures is not None:
        if args.max_structures<1:raise ValueError('max-structures must be positive')
        pdbs=pdbs[:args.max_structures]
    steps=list(range(0,150001,10000)) if args.steps=='all' else [int(s) for s in args.steps.split(',')]
    ckroot=ROOT/'data/model/trajectory'
    index=json.loads((ckroot/'checkpoints.json').read_text())
    config={'script_sha256':digest(__file__),'steps':steps,'pdbs':pdbs,
            'checkpoint_sha256':{str(s):index[str(s)]['sha256'] for s in steps},'device':args.device,'batch_size':args.batch_size}
    config_path=args.output/'run_config.json'
    if config_path.is_file():
        if json.loads(config_path.read_text())!=config:raise ValueError('Resume configuration differs')
    elif args.resume and any(args.output.iterdir()):raise ValueError('Cannot resume an output without run_config.json')
    else:config_path.write_text(json.dumps(config,indent=2)+'\n')
    engine=Engine(device=args.device);receipts=[]
    if sys.platform.startswith('linux') and args.device.startswith('cuda'):
        import subprocess
        rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader,nounits'],text=True)
        own=[r for r in rows.splitlines() if r.split(',',1)[0].strip()==str(os.getpid())]
        if not own or not all(Path(r.split(',',1)[1].strip()).name.startswith('NecTo') for r in own):
            raise RuntimeError('Actual GPU process name lacks NecTo identification')
        process['gpu_process_rows']=own
    with torch.inference_mode():
        for step in steps:
            info=index[str(step)];path=ROOT/'data'/info['path']
            if digest(path)!=info['sha256']:raise ValueError('Trajectory checkpoint hash differs')
            loaded=torch.load(path,map_location='cpu',weights_only=False)
            if (loaded['step'],loaded['seed'],loaded['variant'])!=(step,42,'H30_atom_bb_allKreg'):raise ValueError('Trajectory checkpoint identity differs')
            engine.model.load_state_dict(loaded['model'],strict=True);del loaded
            parts=[]
            for pdb in pdbs:
                dest=args.output/f'step{step:06d}_{pdb}.npz'
                source,meta=registry[pdb]
                if dest.is_file():
                    with np.load(dest,allow_pickle=False) as z:values={k:z[k].copy() for k in z.files}
                    expected=np.array(sorted(int(r['query_index']) for r in groups[pdb]))
                    if not np.array_equal(values['query_index'],expected):raise ValueError('Resume shard query set differs')
                else:
                    values=score_structure(engine,source,meta,groups[pdb],args.batch_size)
                    with dest.open('xb') as f:np.savez_compressed(f,**values)
                parts.append(values)
                print(json.dumps({'step':step,'pdb':pdb,'queries':len(values['query_index'])}),flush=True)
            combined={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
            order=np.argsort(combined['query_index']);combined={k:v[order] for k,v in combined.items()}
            np.savez_compressed(args.output/f'step{step:06d}.npz',**combined)
            comparison={}
            reference=ROOT/f'data/paper/result_04/raw/step{step:06d}.npz'
            if reference.is_file():
                with np.load(reference,allow_pickle=False) as z:
                    lookup={int(i):j for j,i in enumerate(z['query_index'])}
                    select=[lookup[int(i)] for i in combined['query_index']]
                    for key in ['num','den','share','wt_signed']:
                        a=combined[key];b=z[key][select]
                        same=bool(np.array_equal(np.isfinite(a),np.isfinite(b)))
                        valid=np.isfinite(a)&np.isfinite(b)
                        error=float(np.max(np.abs(a[valid]-b[valid]))) if valid.any() else 0.
                        comparison[key]={'finite_mask_equal':same,'max_abs_error':error,'passed':same and error<=3e-5}
            receipts.append({'step':step,'checkpoint_sha256':info['sha256'],'structures':len(pdbs),'queries':len(combined['query_index']),'reference_comparison':comparison})
            receipt={'schema':'NecTo-contact-forward-v1','model_forward':True,'process':process,'steps':receipts,
                     'full_cohort':len(pdbs)==198,'all_checkpoints':len(steps)==16,'device':args.device}
            (args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if any(not c['passed'] for r in receipts for c in r['reference_comparison'].values()):return 1
    return 0


if __name__=='__main__':
    if sys.platform.startswith('linux') and not os.environ.get('NECTO_CONTACT_PROCESS_NAMED'):
        environment=dict(os.environ,NECTO_CONTACT_PROCESS_NAMED='1')
        # A custom argv0 can change Python's virtual-environment discovery.
        # Carry the already resolved paths from the originating interpreter.
        paths=[str(ROOT),str(ROOT/'code/src')]+[p for p in sys.path if p and Path(p).is_absolute()]
        environment['PYTHONPATH']=os.pathsep.join(dict.fromkeys(paths+[environment.get('PYTHONPATH','')]))
        os.execve(sys.executable,['NecTo-Contacts','-m','reproduction.infer_contacts',*sys.argv[1:]],environment)
    sys.exit(main())
