"""Portable merged-A1 training primitives, extracted from the frozen execution source.

Pack normalization, mask sampling and noise preserve historical tensor/RNG rules.
See training/source_provenance.json for source hashes and packaging changes.
"""
from pathlib import Path
from types import SimpleNamespace
from collections import OrderedDict
import contextlib,hashlib,io,json,random,sqlite3,time
import numpy as np
import torch
from proteinpotts.data import make_context,to_device

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"

ATOM_NAMES = {
    'A':'N CA C O CB','R':'N CA C O CB CG CD NE CZ NH1 NH2',
    'N':'N CA C O CB CG OD1 ND2','D':'N CA C O CB CG OD1 OD2',
    'C':'N CA C O CB SG','Q':'N CA C O CB CG CD OE1 NE2',
    'E':'N CA C O CB CG CD OE1 OE2','G':'N CA C O',
    'H':'N CA C O CB CG ND1 CD2 CE1 NE2','I':'N CA C O CB CG1 CG2 CD1',
    'L':'N CA C O CB CG CD1 CD2','K':'N CA C O CB CG CD CE NZ',
    'M':'N CA C O CB CG SD CE','F':'N CA C O CB CG CD1 CD2 CE1 CE2 CZ',
    'P':'N CA C O CB CG CD','S':'N CA C O CB OG','T':'N CA C O CB OG1 CG2',
    'W':'N CA C O CB CG CD1 CD2 CE2 CE3 NE1 CZ2 CZ3 CH2',
    'Y':'N CA C O CB CG CD1 CD2 CE1 CE2 CZ OH','V':'N CA C O CB CG1 CG2',
    'X':'N CA C O'}

def normalize(payload):
    """Preserve observed atoms, author numbering, insertion IDs and chain breaks."""
    seq=str(payload['seq']);n=len(seq)
    x=torch.as_tensor(payload['xyz'],dtype=torch.float32).contiguous()
    mask=torch.as_tensor(payload['mask'],dtype=torch.bool).contiguous()
    if x.shape!=(n,14,3) or mask.shape!=(n,14):raise ValueError('Expected RoseTTAFold atom14 [L,14,3]')
    chemical=torch.zeros(n,14,dtype=torch.bool)
    for i,a in enumerate(seq):chemical[i,:len(ATOM_NAMES.get(a,ATOM_NAMES['X']).split())]=True
    mask=mask & chemical & x.isfinite().all(-1)
    x=torch.where(mask[...,None],x,torch.zeros_like(x))
    ci=torch.as_tensor(payload.get('chain_idx',torch.ones(n)),dtype=torch.long).contiguous()
    ri=torch.as_tensor(payload.get('residue_idx',torch.arange(n)),dtype=torch.long).contiguous()
    if ci.shape!=(n,) or ri.shape!=(n,):raise ValueError('Invalid residue/chain index shape')
    insertion=list(payload.get('insertion_code',['']*n))
    if len(insertion)!=n:raise ValueError('Invalid insertion-code length')
    # chain_breaks marks starts, nonconsecutive author numbering, or explicit gaps.
    breaks=torch.zeros(n,dtype=torch.bool)
    if n:breaks[0]=True
    if n>1:
        for i in range(1,n):
            consecutive_number=bool(ri[i]==ri[i-1]+1)
            consecutive_insertion=bool(ri[i]==ri[i-1]) and bool(insertion[i]) and (
                not insertion[i-1] or (len(insertion[i])==len(insertion[i-1])==1 and ord(insertion[i])==ord(insertion[i-1])+1))
            breaks[i]=ci[i]!=ci[i-1] or not(consecutive_number or consecutive_insertion)
    if 'chain_breaks' in payload:breaks |= torch.as_tensor(payload['chain_breaks'],dtype=torch.bool)
    return dict(seq=seq,xyz=x,mask=mask,chain_idx=ci,residue_idx=ri,
                insertion_code=insertion,chain_breaks=breaks,
                chain_id_map=payload.get('chain_id_map',{'1':'single_chain_payload'}),
                residue_annotations=payload.get('residue_annotations',[]),
                atom_order='RoseTTAFold_atom14_TRP_NE1_index10')

def content_hash(p):
    # Sequence/topology/observed coordinates, independent of serialization metadata.
    # Frozen F11 maps non-alphabet symbols such as O/U to X21. Raw source symbols
    # remain in payload/provenance, but cannot make identical model inputs distinct.
    model_seq=''.join(a if a in ALPHABET else 'X' for a in p['seq'])
    h=hashlib.sha256(model_seq.encode())
    for k in ['xyz','mask','chain_idx','residue_idx','chain_breaks']:
        h.update(k.encode());h.update(p[k].contiguous().numpy().tobytes())
    h.update(json.dumps(p['insertion_code'],separators=(',',':')).encode())
    return h.hexdigest()

def collate(items):
    """Frozen tensor contract plus actual multichain numbering; padding stays invalid."""
    b,n=len(items),max(len(x['S']) for x in items)
    result=dict(X=torch.zeros(b,n,4,3),X14=torch.zeros(b,n,14,3),S=torch.full((b,n),20,dtype=torch.long),
                atom_mask=torch.zeros(b,n,14,dtype=torch.bool),mask=torch.zeros(b,n,dtype=torch.bool),
                residue_idx=torch.zeros(b,n,dtype=torch.long),chain_idx=torch.zeros(b,n,dtype=torch.long),chain_breaks=torch.ones(b,n,dtype=torch.bool))
    for row,item in enumerate(items):
        for key in result:result[key][row,:len(item['S'])]=item[key]
    for key,name in [('chain_ids','chain_id'),('source_hashes','source_sha256'),('sources','source'),('group_ids','group_id')]:result[key]=[x[name] for x in items]
    result['lengths']=[len(x['S']) for x in items]
    return result

def sample_targets_default(batch, kind, seed, k_neighbors=48):
    """CPU RNG independent of model RNG. Pairs prefer nonlocal reciprocal contacts."""
    valid=batch["mask"].detach().cpu().bool()
    ca=batch["X"][:,:,1].detach().cpu()
    generator=torch.Generator().manual_seed(int(seed))
    targets=torch.zeros_like(valid)
    for row in range(len(valid)):
        sites=valid[row].nonzero().flatten()
        if not len(sites): raise ValueError("Chain has no valid residues")
        order=sites[torch.randperm(len(sites),generator=generator)]
        if kind=="all": chosen=sites
        elif kind=="single": chosen=order[:1]
        elif kind=="pair":
            if len(sites)<2: raise ValueError("Pair requires two residues")
            distances=torch.cdist(ca[row,sites],ca[row,sites])
            idx=distances.topk(min(k_neighbors,len(sites)),largest=False).indices
            graph=torch.zeros_like(distances,dtype=torch.bool).scatter_(1,idx,True)
            graph=graph & graph.T & ~torch.eye(len(sites),dtype=torch.bool)
            contact=graph & (distances<10.) & ((sites[:,None]-sites[None,:]).abs()>2)
            pairs=torch.triu(contact if contact.any() else graph,diagonal=1).nonzero()
            if not len(pairs): raise ValueError("No reciprocal target pair")
            pair=pairs[torch.randint(len(pairs),(1,),generator=generator).item()]
            chosen=sites[pair]
        elif kind=="block":
            fraction=.15+.35*torch.rand((),generator=generator).item()
            chosen=order[:max(2,round(len(sites)*fraction))]
        else: raise ValueError(kind)
        targets[row,chosen]=True
    return targets.to(batch["mask"].device)

def sample_targets(batch,kind,seed,k_neighbors=48):
    """Linear-memory contact-pair sampler; only two local neighborhoods needed."""
    if kind!='pair':
        return sample_targets_default(batch,kind,seed,k_neighbors)
    mask=batch['mask'].cpu().bool();ca=batch['X'][:,:,1].cpu()
    generator=torch.Generator().manual_seed(int(seed));targets=torch.zeros_like(mask)
    for row in range(len(mask)):
        sites=mask[row].nonzero().flatten()
        if len(sites)<2:raise ValueError('Pair needs two valid sites')
        anchors=sites[torch.randperm(len(sites),generator=generator)]
        found=None
        for i in anchors.tolist():
            d=(ca[row,sites]-ca[row,i]).square().sum(-1)
            neighbors=sites[d.topk(min(k_neighbors,len(sites)),largest=False).indices]
            candidates=neighbors[(neighbors!=i)&((neighbors-i).abs()>2)&((ca[row,neighbors]-ca[row,i]).norm(dim=-1)<10)]
            if not len(candidates):candidates=neighbors[neighbors!=i]
            candidates=candidates[torch.randperm(len(candidates),generator=generator)]
            for j in candidates.tolist():
                reverse=(ca[row,sites]-ca[row,j]).square().sum(-1).topk(min(k_neighbors,len(sites)),largest=False).indices
                if (sites[reverse]==i).any():found=(i,j);break
            if found:break
        if not found:raise ValueError('No reciprocal pair')
        targets[row,list(found)]=True
    return targets.to(batch['mask'].device)

def noisy_context(batch,targets,eps,seed):
    context=make_context(batch,targets)
    if eps:
        generator=torch.Generator(device=batch['X'].device).manual_seed(seed)
        context['backbone']=batch['X']+eps*torch.randn(batch['X'].shape,device=batch['X'].device,generator=generator)
        xyz=context['sidechain_coordinates']
        noise=torch.randn(xyz.shape,device=xyz.device,generator=generator)
        context['sidechain_coordinates']=torch.where(context['atom_visible'][...,None],xyz+eps*noise,torch.zeros_like(xyz))
    return context


def file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


class PackedDataset:
    """Portable historical random-access pack; IDs never renumbered."""
    def __init__(self,root):
        self.root=Path(root).resolve()
        self.db=sqlite3.connect((self.root/'index.sqlite').as_uri()+'?mode=ro',uri=True)
        self.db.row_factory=sqlite3.Row
        self.members={r['id']:SimpleNamespace(chain_id=r['sample_id'],residue_count=r['length'],source=r['source'])
                      for r in self.db.execute('SELECT id,sample_id,length,source FROM samples')}
        self.f=(self.root/'inputs.pack').open('rb');self.cache=OrderedDict()

    def close(self):
        self.f.close();self.db.close()

    def load(self,index):
        index=int(index)
        if index in self.cache:
            self.cache.move_to_end(index);return self.cache[index]
        row=self.db.execute('SELECT * FROM samples WHERE id=?',(index,)).fetchone()
        if row is None:raise KeyError(f'Input ID absent from portable pack: {index}')
        self.f.seek(row['offset']);raw=self.f.read(row['nbytes'])
        if len(raw)!=row['nbytes'] or hashlib.sha256(raw).hexdigest()!=row['blob_sha']:
            raise ValueError(f'Blob size/SHA mismatch: {index}')
        # Training packs are trusted PyTorch pickle assets, not arbitrary uploads.
        p=normalize(torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False))
        if content_hash(p)!=row['content_sha']:raise ValueError(f'Content changed: {index}')
        item=dict(X=p['xyz'][:,:4].clone(),X14=p['xyz'],S=torch.tensor([ALPHABET.index(a) if a in ALPHABET else 20 for a in p['seq']],dtype=torch.long),
                  atom_mask=p['mask'],mask=p['mask'][:,:4].all(-1),chain_id=row['sample_id'],residue_idx=p['residue_idx'],chain_idx=p['chain_idx'],
                  chain_breaks=p['chain_breaks'],source_sha256=row['content_sha'],source=row['source'],group_id=row['sample_id'])
        if int(item['mask'].sum())!=row['valid_residues']:raise ValueError(f'Valid-residue count changed: {index}')
        self.cache[index]=item
        if len(self.cache)>64:self.cache.popitem(last=False)
        return item


def microbatches(data,ids,max_tokens=3000):
    groups=[];current=[];longest=0
    for index in ids:
        length=data.members[int(index)].residue_count
        if current and (len(current)+1)*max(longest,length)>max_tokens:
            groups.append(current);current=[];longest=0
        current.append(int(index));longest=max(longest,length)
    if current:groups.append(current)
    return groups


def autocast(device,amp):
    return torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp) if device.type=='cuda' else contextlib.nullcontext()


def prepare_batches(model,arch,data,ids,kind,step,device,*,amp=True,noise=.2):
    """Original seeds and regularizer denominator across effective batch16."""
    from pottsenergy.graph import reciprocal_slot,edge_mask
    batches=[];denom=0;mh=hashlib.sha256();nh=hashlib.sha256()
    for j,group in enumerate(microbatches(data,ids)):
        cpu=collate([data.load(i) for i in group]);seed=42000000+step*32+j
        targets=sample_targets(cpu,kind,seed);mh.update(targets.numpy().tobytes())
        batch=to_device(cpu,device);targets=targets.to(device)
        with torch.no_grad():batch['site']=arch.site_descriptors(batch['X'].float(),batch['mask'].float())
        context=noisy_context(batch,targets,noise,seed+100000000)
        nh.update(context['backbone'].detach().cpu().numpy().tobytes())
        with torch.no_grad(),autocast(device,amp):
            _,idx=model.base.features(context['backbone'],context['valid'].float(),context['residue_idx'],context['chain_idx'])
            keep=edge_mask(idx,reciprocal_slot(idx),context['valid'].float())
            keep=arch.coupling_support(context['backbone'],idx,keep,model.base.config.coupling_cutoff)
            count=int(keep.sum())*400
        denom+=count;batches.append((batch,context,count,len(group)))
    if denom<=0:raise ValueError('No active coupling slots in effective batch')
    return batches,denom,mh.hexdigest(),nh.hexdigest()


def compute_loss(model,batches,denom,total,device,*,backward=True,amp=True):
    """Per-structure target-mean PL21, plus original full-coupling penalty."""
    nll=reg=0.;correct=count=0
    for batch,context,d,n in batches:
        with autocast(device,amp):
            output=model(context);targets=output['targets']
            logits=model.logits(output,batch['S'])[...,:21]
            per=torch.nn.functional.cross_entropy(logits.transpose(1,2),batch['S'].clamp_max(20),reduction='none')
            batch_nll=((per*targets).sum(-1)/targets.sum(-1)).mean()
            loss=batch_nll*(n/total)+1e-4*output['reg']*(d/denom)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
        if backward:loss.backward()
        nll+=float(batch_nll.detach())*n/total;reg+=float(output['reg'].detach())*d/denom
        correct+=int(((logits.argmax(-1)==batch['S'])&targets).sum());count+=int(targets.sum())
    return dict(nll=nll,reg=reg,loss=nll+1e-4*reg,correct=correct,targets=count)


def update(model,arch,optimizer,data,ids,kind,step,device,lr,*,amp=True):
    if len(ids)!=16:raise ValueError('Frozen effective batch must have16 structures')
    model.train();optimizer.zero_grad(set_to_none=True);started=time.monotonic()
    batches,denom,mh,nh=prepare_batches(model,arch,data,ids,kind,step,device,amp=amp)
    torch.manual_seed(42000000+step)
    for group in optimizer.param_groups:group['lr']=lr
    metrics=compute_loss(model,batches,denom,16,device,amp=amp)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
    return dict(metrics,grad_norm=float(norm),lr=lr,microbatches=len(batches),regularizer_denominator=denom,target_sha=mh,noise_sha=nh,
                valid_residues=sum(int(b['mask'].sum()) for b,_,_,_ in batches),seconds=time.monotonic()-started)


def capture(model,optimizer,step,identity,trace_bytes=0):
    return dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=step,draw_offset=step*16,identity=identity,
                python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],trace_bytes=trace_bytes)


def restore(checkpoint,model,optimizer):
    required=['model','optimizer','step','draw_offset','identity','python_rng','numpy_rng','torch_rng','cuda_rng','trace_bytes']
    missing=[key for key in required if key not in checkpoint]
    if missing:raise ValueError('Not a complete training recovery checkpoint; missing '+','.join(missing))
    if checkpoint['draw_offset']!=checkpoint['step']*16:raise ValueError('Draw offset differs from completed steps')
    if checkpoint['cuda_rng'] and not torch.cuda.is_available():raise ValueError('CUDA recovery requires CUDA runtime')
    model.load_state_dict(checkpoint['model'],strict=True);optimizer.load_state_dict(checkpoint['optimizer'])
    random.setstate(checkpoint['python_rng']);np.random.set_state(checkpoint['numpy_rng']);torch.set_rng_state(checkpoint['torch_rng'].cpu())
    if checkpoint['cuda_rng']:torch.cuda.set_rng_state_all([x.cpu() for x in checkpoint['cuda_rng']])


def state_digest(obj):
    h=hashlib.sha256()
    def visit(x):
        if torch.is_tensor(x):
            h.update(str(x.dtype).encode());h.update(str(tuple(x.shape)).encode());h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x,dict):
            for key in sorted(x,key=str):h.update(str(key).encode());visit(x[key])
        elif isinstance(x,(list,tuple)):
            for value in x:visit(value)
        else:h.update(repr(x).encode())
    visit(obj);return h.hexdigest()
