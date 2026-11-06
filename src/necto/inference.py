"""Frozen NecTo inference; exact per-site-set scores and bounded beam search."""
import hashlib
import itertools
import json
from pathlib import Path
import time

import torch
from proteinpotts.atoms import ALPHABET, ATOM_NAMES, encode_sequence
from proteinpotts.data import collate as _collate,make_context,to_device
from .model import PreparedContextPotts
from .identity import load_checkpoint, VENDORED_MPNN
from pottsenergy.arch import PottsEnergyConfig,site_descriptors
from .canonical import component_scores

class Cancelled(Exception): pass

def collate(items):
    """Keep frozen data.py intact; retain the browser's explicit topology map."""
    batch = _collate(items)
    for row, item in enumerate(items):
        for key in ('residue_idx', 'chain_idx'):
            if key in item:
                batch[key][row, :len(item['S'])] = item[key]
    return batch

def build_item(structure,request):
    selected=request['left']+request['right']
    residues=[r for c in selected for r in structure['residues'] if r['chain']==c and set(r['atom_names']) & {'N','CA','C','O'}]
    n=len(residues);x=torch.zeros(n,14,3);observed=torch.zeros(n,14,dtype=torch.bool)
    atoms={a['serial']:a for a in structure['atoms']}; chain=[];idx=[];partner=[];last={}
    for i,r in enumerate(residues):
        names={('SD' if r['name']=='MSE' and atoms[s]['atom']=='SE' else atoms[s]['atom']):atoms[s]['xyz'] for s in r['atoms']}
        for j,name in enumerate(ATOM_NAMES[r['aa']].split()):
            if name in names: x[i,j]=torch.tensor(names[name]);observed[i,j]=True
        ci=selected.index(r['chain'])+1; chain.append(ci);p=max(r['number'],last.get(r['chain'],r['number']-1)+1);last[r['chain']]=p
        idx.append(p+10000*ci);partner.append(0 if r['chain'] in request['left'] else 1)
    valid=observed[:,:4].all(-1)
    backbone=x[:,:4].clone();backbone[~valid]=0;x[:,:4]=backbone
    item=dict(X=backbone,X14=x,S=encode_sequence(''.join(r['aa'] for r in residues)),atom_mask=observed,mask=valid,chain_id='uploaded',partner=torch.tensor(partner),chain_idx=torch.tensor(chain),residue_idx=torch.tensor(idx))
    if request['task']=='ddg':
        item['residue_idx']=torch.arange(n);item['chain_idx']=torch.ones(n,dtype=torch.long)
    return item,residues

class Engine:
    def __init__(self,device='auto',checkpoint=None):
        torch.set_num_threads(2)
        self.device=('cuda:0' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
        if self.device.startswith('cuda'):
            if not torch.cuda.is_available(): raise ValueError('CUDA is unavailable. Install a CUDA-enabled PyTorch build or use --device cpu.')
            torch.cuda.set_device(self.device);torch.cuda.set_per_process_memory_fraction(.20,self.device)
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        p,meta=load_checkpoint(checkpoint)
        cfg=dict(p['base_config']);cfg.update(source_dir=str(VENDORED_MPNN),augment_eps=0.,grad_checkpoint=False)
        self.model=PreparedContextPotts(PottsEnergyConfig.from_dict(cfg),p['mode'],p['atom_width'])
        self.model.load_state_dict(p['model'],strict=True);self.model.to(self.device).eval()
        if sum(p.numel() for p in self.model.parameters())!=8150790: raise ValueError('Unexpected model parameter count.')
        self.identity=dict(meta)
        self.identity['device']=self.device

    @torch.inference_mode()
    def score(self,item,changes,task,cancel=lambda:False):
        if task not in ('ddg','ppi','complex'): raise ValueError('Unknown scoring task.')
        # Identity substitutions must not enlarge the hidden target set.
        changes=[{p:a for p,a in change.items() if a!=int(item['S'][p])} for change in changes]
        groups={}
        for i,c in enumerate(changes): groups.setdefault(tuple(sorted(c)),[]).append((i,c))
        result=[0.]*len(changes)
        for sites,group in groups.items():
            if cancel(): raise Cancelled()
            if not sites: continue
            batch=to_device(collate([item]),self.device);targets=torch.zeros_like(batch['mask']);targets[0,list(sites)]=True
            out=self.model(make_context(batch,targets),return_full=(task=='ppi'))
            states=item['S'][None].repeat(len(group),1)
            for j,(_,change) in enumerate(group):
                for p,a in change.items(): states[j,p]=a
            if task=='ppi':
                values=component_scores(out['full'],0,states,item['S'],item['partner'])['complex'].cpu()
                for partner in (0,1):
                    ids=(item['partner']==partner).nonzero().flatten();inverse={int(v):k for k,v in enumerate(ids)}
                    local=[{inverse[p]:a for p,a in change.items() if p in inverse} for _,change in group]
                    if not any(local): continue
                    sub={k:v[ids].clone() for k,v in item.items() if isinstance(v,torch.Tensor)};sub['chain_id']='partner'
                    values-=torch.tensor(self.score(sub,local,'complex',cancel),dtype=torch.float64)
            elif task=='complex':
                # Called only for isolated-partner subtraction.
                full=self.model(make_context(batch,targets),return_full=True)['full']
                values=component_scores(full,0,states,item['S'],item['partner'])['complex'].cpu()
            else:
                # Preserve the frozen stability FP32 conditional-table readout.
                native=item['S'].to(self.device);s=states.to(self.device)
                field=out['field'][0];values=torch.zeros(len(group),device=self.device);wt=field.new_zeros(())
                for p in sites: values+=field[p,s[:,p]];wt+=field[p,native[p]]
                for p,q in itertools.combinations(sites,2):
                    slots=((out['E_idx'][0,p]==q)&out['edge_keep'][0,p]).nonzero().flatten()
                    if len(slots):
                        pair=self.model.base.gauge.full(out['K'][0,p,slots[0]])
                        values+=pair[s[:,p],s[:,q]];wt+=pair[native[p],native[q]]
                values=(values-wt).double().cpu()
            if not torch.isfinite(values).all(): raise ValueError('The model returned non-finite scores.')
            for j,(i,_) in enumerate(group): result[i]=float(values[j])
        return result

    def search(self,structure,request,progress=lambda **kw:None,cancel=lambda:False):
        start=time.monotonic();item,residues=build_item(structure,request);lookup={r['id']:i for i,r in enumerate(residues)}
        sites=[lookup[r] for r in request['selected']];alphabet=[ALPHABET.index(a) for a in request['alphabet']]
        single=[{p:a} for p in sites for a in alphabet if a!=int(item['S'][p])]
        sign=1 if request['direction']=='increase' else -1
        scored=[];count=0
        progress(phase='Scanning single substitutions',done=0,total=len(single))
        # Chunk only along full site groups, to preserve one encoding per site.
        for start_i in range(0,len(sites),8):
            if cancel(): raise Cancelled()
            part=[c for c in single if next(iter(c)) in sites[start_i:start_i+8]]
            values=self.score(item,part,request['task'],cancel);scored.extend(zip(part,values));count+=len(part)
            progress(done=count,total=len(single))
        scored.sort(key=lambda x:(-sign*x[1],tuple(sorted(x[0].items()))))
        candidates=scored
        order=request['mutation_count'];space=0
        # Dynamic programming counts distinct-site substitutions without enumerating combinations.
        dp=[1]+[0]*order
        for p in sites:
            options=sum(a!=int(item['S'][p]) for a in alphabet)
            for k in range(order,0,-1):dp[k]+=dp[k-1]*options
        space=dp[order]
        exact=order==1 or space<=12000
        if order>1 and exact:
            changes=[]
            for ps in itertools.combinations(sites,order):
                for aas in itertools.product(*[[a for a in alphabet if a!=int(item['S'][p])] for p in ps]): changes.append(dict(zip(ps,aas)))
            progress(phase='Scoring all combinations',done=0,total=len(changes))
            candidates=[]
            for i in range(0,len(changes),512):
                part=changes[i:i+512];values=self.score(item,part,request['task'],cancel);candidates.extend(zip(part,values));count+=len(part)
                progress(done=min(i+512,len(changes)),total=len(changes))
        elif order>1:
            # Strong singles propose candidates; every combined candidate gets a fresh exact native score.
            # This cannot recover combinations whose components all fall outside the proposal shortlist.
            per_site={}
            for c,s in scored: per_site.setdefault(next(iter(c)),[]).append((c,s))
            ranked_sites=sorted(per_site,key=lambda p:-sign*per_site[p][0][1])[:max(order,16)]
            proposals=[v for p in ranked_sites for v in per_site[p][:2]]
            beam_width=max(24,min(request['top_k'],128))
            beam=scored[:beam_width]
            for depth in range(2,order+1):
                unique={}
                for old,_ in beam:
                    for change,_ in proposals:
                        if set(old)&set(change):continue
                        merged={**old,**change};unique[tuple(sorted(merged.items()))]=merged
                changes=list(unique.values())
                if not changes:raise ValueError('No distinct-site combinations remain. Expand the region or amino-acid alphabet.')
                progress(phase=f'Scoring {depth}-mutation candidates',done=0,total=len(changes));candidates=[]
                for i in range(0,len(changes),128):
                    part=changes[i:i+128];values=self.score(item,part,request['task'],cancel);candidates.extend(zip(part,values));count+=len(part)
                    progress(done=min(i+128,len(changes)),total=len(changes))
                candidates.sort(key=lambda x:(-sign*x[1],tuple(sorted(x[0].items()))));beam=candidates[:beam_width]
        candidates.sort(key=lambda x:(-sign*x[1],tuple(sorted(x[0].items()))))
        rows=[]
        for rank,(change,value) in enumerate(candidates[:request['top_k']],1):
            mutations=[dict(residue_id=residues[p]['id'],chain=residues[p]['chain'],number=residues[p]['number'],insertion=residues[p]['icode'],wild_type=ALPHABET[int(item['S'][p])],mutant=ALPHABET[a]) for p,a in sorted(change.items())]
            text=' / '.join(f"{m['chain'].strip() or '_'}:{m['wild_type']}{m['number']}{m['insertion']}{m['mutant']}" for m in mutations)
            rows.append(dict(rank=rank,mutation=text,score=value,mutations=mutations))
        return dict(candidates=rows,requested_candidates=request['top_k'],returned_candidates=len(rows),candidate_shortfall=max(0,request['top_k']-len(rows)),identity=self.identity,request=request,structure_sha256=structure['sha256'],scoring_mode='ddg_conditional_fp32' if request['task']=='ddg' else 'ppi_regraph_partners_fp64',elapsed_seconds=round(time.monotonic()-start,3),evaluated=count,search_space=str(space),search_method='Exhaustive' if exact else 'Bounded beam search',global_optimum_verified=exact,score_units='NecTo statistical score (arbitrary units)',score_definition='E(WT) - E(mutant)' if request['task']=='ddg' else 'complex score - separately regraphed partner A score - separately regraphed partner B score',interpretation='Higher scores indicate greater model preference for stability or binding; not kcal/mol, measured affinity or melting temperature.',search_note='All allowed combinations at the requested mutation count were scored.' if exact else f'Single-site-guided beam: 16 proposal sites, 2 substitutions/site, beam width {beam_width}. Combinations outside this search may score better; strong epistatic combinations may be missed.')
