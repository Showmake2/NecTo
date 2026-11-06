#!/usr/bin/env python3
"""NecTo Result5: native FP32 forwards, task-specific FP64 readout, same-S cache."""
import os,sys,pathlib,json,time,itertools,hashlib,argparse,traceback,random,math,collections
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
import numpy as np
import torch
ROOT=pathlib.Path(__file__).resolve().parents[3]
OUT=pathlib.Path(os.environ.get('NECTO_BENCHMARK_RUN_DIR',str(pathlib.Path(__file__).parent/'external_run_configuration')))
WEB=ROOT/'src'
sys.path.insert(0,str(WEB))
from necto_web.engine import Engine
from necto_web.structures import parse_pdb
from necto_web.engine import build_item
import proteinpotts,pottsenergy
proteinpotts.__path__.append(str(ROOT/'src/proteinpotts'))
# PottsEnergy is supplied in the same release source tree.
from proteinpotts.data import collate,make_context,to_device
from legacy_score_api import compact_scores,score_variants
from legacy_score_api import score_changes,subunit_item
from proteinpotts.atoms import ALPHABET
from pottsenergy.cim.pottsenergy_adapter import _helmert_basis

def atomic(path,obj):
    path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str));tmp.replace(path)
def log(event,**kw):print(json.dumps(dict(time=time.time(),event=event,**kw),ensure_ascii=False),flush=True)
def sync(device):
    if str(device).startswith('cuda'):torch.cuda.synchronize(device)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def panel():
    p=pathlib.Path(os.environ['NECTO_STRUCTURE_PANEL'])
    return [r for r in json.loads(p.read_text())['records'] if r['status']=='primary_candidate']

def prepare():
    assert os.environ.get('NECTO_ALLOW_BENCHMARK')=='1', 'Explicit external-input benchmark opt-in required'
    outputs=[]
    for row in panel():
        key=row['task']+'_'+row['pdb'];p=pathlib.Path(row['remote_file']);assert sha(p)==row['sha256']
        text=p.read_text();chains=row['auth_chains']
        selected='\n'.join(l for l in text.splitlines() if l.startswith(('ATOM  ','HETATM')) and len(l)>21 and l[21] in chains)+'\nEND\n'
        parsed=parse_pdb(selected)
        request=dict(task='ppi',left=chains[:1],right=chains[1:]) if row['task']=='ppi' else dict(task='ddg',left=chains,right=[])
        item,records=build_item(parsed,request)
        eligible=(item['mask'] & (item['S']<20)).nonzero().flatten().tolist()
        if row['task']=='ppi':
            from scipy.spatial import cKDTree
            coords=item['X14'].numpy();am=item['atom_mask'].numpy();partner=item['partner'].numpy();hits=set()
            atom_pos=np.argwhere(am);xyz=coords[am];left_mask=partner[atom_pos[:,0]]==0;right_mask=~left_mask
            li=atom_pos[left_mask,0];ri=atom_pos[right_mask,0]
            neighbors=cKDTree(xyz[right_mask]).query_ball_point(xyz[left_mask],5.)
            for index,ns in enumerate(neighbors):
                if ns:hits.add(int(li[index]));hits.update(int(ri[j]) for j in ns)
            pool=sorted(hits.intersection(eligible));left=[i for i in pool if int(item['partner'][i])==0];right=[i for i in pool if int(item['partner'][i])==1]
            rng=np.random.default_rng(17);rng.shuffle(left);rng.shuffle(right)
            exact=sorted(left[:4]+right[:4])
            if len(exact)!=8:raise ValueError('Insufficient interface sites for balanced eight-site reference')
            scenarios={'PP-I':pool}
        else:
            pool=eligible.copy();rng=np.random.default_rng(17);rng.shuffle(pool)
            exact=sorted(pool[:8]);scenarios={'ST-S':sorted(pool[:16]),'ST-A':sorted(eligible)}
        dest=OUT/'inputs'/(key+'.pt');dest.parent.mkdir(exist_ok=True,parents=True)
        payload=dict(item=item,records=records,scenarios=scenarios,exact_sites=exact,source=row)
        torch.save(payload,dest)
        rec=dict(key=key,pdb=row['pdb'],task=row['task'],input=str(dest),length=len(item['S']),valid=len(eligible),sites={k:len(v) for k,v in scenarios.items()},exact_sites=exact,source_sha256=row['sha256'],input_sha256=sha(dest))
        outputs.append(rec);log('input',**rec)
    atomic(OUT/'input_manifest.json',outputs)
    log('inputs_complete',count=len(outputs))

def table_eval(table,states):
    states=np.asarray(states,dtype=np.int64);fields=table['fields'];native=table['native'];n=states.shape[0]
    values=np.zeros(n,dtype=np.float64)
    for i in range(len(native)):values+=fields[i,states[:,i]]-fields[i,native[i]]
    for i,j,pair in table['pairs']:values+=pair[states[:,i],states[:,j]]-pair[native[i],native[j]]
    return values

class Evaluator:
    def __init__(self,engine,item,task):
        self.engine=engine;self.model=engine.model;self.device=engine.device;self.item=item;self.task=task
        self.units={'complex':item};self.cache={};self.count=0
        if task=='ppi':
            for p in [0,1]:
                sub,ids=subunit_item(item,p);self.units['p'+str(p)]=sub
        self.basis=np.asarray(_helmert_basis(21),dtype=np.float64)
    def encode(self,item,sets,full=False):
        bsz=max(1,min(8,2048//len(item['S'])))
        for begin in range(0,len(sets),bsz):
            part=sets[begin:begin+bsz];batch=to_device(collate([item]*len(part)),self.device);targets=torch.zeros_like(batch['mask'])
            for r,s in enumerate(part):targets[r,list(s)]=True
            out=self.model(make_context(batch,targets),return_full=full)
            self.count+=len(part)
            for r,s in enumerate(part):yield s,out['full'] if full else out,r
    def extract(self,item,sites,out,row,full):
        sites=list(sites);native=item['S'].numpy();pos={p:i for i,p in enumerate(sites)}
        fields=out['field'][row,sites].double().cpu().numpy().copy();pairs=[]
        neighbors=out['E_idx'][row];source=torch.arange(len(native),device=neighbors.device)[:,None].expand_as(neighbors)
        if full:
            target=torch.zeros(len(native),device=neighbors.device,dtype=torch.bool);target[sites]=True
            keep=out['edge_keep'][row]&(source<neighbors)&(target[:,None]|target[neighbors])
        else:keep=out['edge_keep'][row]&(source<neighbors)
        if keep.any():
            left=source[keep];right=neighbors[keep];coupling=out['K'][row][keep].double()
            if full:
                rev=out['slot'][row][keep];coupling=.5*(coupling+out['K'][row,right,rev].double().transpose(-1,-2))
                basis=torch.as_tensor(self.basis,device=self.device)
            else:basis=self.model.base.gauge.Q.double()
            matrices=torch.einsum('ai,eij,bj->eab',basis,coupling,basis).cpu().numpy()
            for l,r,matrix in zip(left.cpu().tolist(),right.cpu().tolist(),matrices):
                if l in pos and r in pos:pairs.append((pos[l],pos[r],matrix))
                elif l in pos:fields[pos[l]]+=matrix[:,native[r]]
                elif r in pos:fields[pos[r]]+=matrix[native[l],:]
        return dict(sites=tuple(sites),native=native[sites].copy(),fields=fields,pairs=pairs)
    def ensure(self,sets):
        sets=sorted(set(tuple(sorted(s)) for s in sets if len(s)))
        needed=[s for s in sets if ('complex',s) not in self.cache]
        for s,o,r in self.encode(self.item,needed,full=self.task=='ppi'):self.cache['complex',s]=self.extract(self.item,s,o,r,self.task=='ppi')
        if self.task=='ppi':
            for p in [0,1]:
                ids=(self.item['partner']==p).nonzero().flatten().tolist();inverse={g:i for i,g in enumerate(ids)};unit='p'+str(p)
                keys=sorted(set(tuple(inverse[i] for i in s if i in inverse) for s in sets));keys=[s for s in keys if s and (unit,s) not in self.cache]
                for s,o,r in self.encode(self.units[unit],keys,full=True):self.cache[unit,s]=self.extract(self.units[unit],s,o,r,True)
    def native(self,changes):
        if self.task=='stability':
            reference=''.join(ALPHABET[int(a)] for a in self.item['S'])
            texts=[':'.join(ALPHABET[int(self.item['S'][p])]+str(p+1)+ALPHABET[a] for p,a in sorted(c.items())) for c in changes]
            scored=score_variants(self.model,self.item,texts,reference,self.device,max_tokens=2048,max_batch=8)
            return scored[0] if isinstance(scored,tuple) else scored
        result=score_changes(self.model,self.item,changes,self.device,max_tokens=2048,max_batch=8)['complex']
        for p in [0,1]:
            ids=(self.item['partner']==p).nonzero().flatten().tolist();inverse={g:i for i,g in enumerate(ids)}
            local=[{inverse[i]:a for i,a in c.items() if i in inverse} for c in changes]
            result-=score_changes(self.model,self.units['p'+str(p)],local,self.device,max_tokens=2048,max_batch=8)['complex']
        return result
    def cached(self,changes):
        groups=collections.defaultdict(list)
        for idx,c in enumerate(changes):groups[tuple(sorted(c))].append(idx)
        self.ensure(groups)
        result=np.zeros(len(changes),dtype=np.float64)
        for s,indices in groups.items():
            states=np.array([[changes[i][p] for p in s] for i in indices]);v=table_eval(self.cache['complex',s],states)
            if self.task=='ppi':
                for p in [0,1]:
                    ids=(self.item['partner']==p).nonzero().flatten().tolist();inv={g:i for i,g in enumerate(ids)};cols=[j for j,g in enumerate(s) if g in inv]
                    if cols:v-=table_eval(self.cache['p'+str(p),tuple(inv[s[j]] for j in cols)],states[:,cols])
            result[indices]=v
        return result

def candidates(item,pool,k,n,seed=17,workload='natural'):
    rng=np.random.default_rng(seed);pool=np.array(sorted(pool));native=item['S'].numpy();space=math.comb(len(pool),k)*19**k;n=min(n,space);seen=set();result=[]
    sets=None
    if workload=='reuse':
        number=min(math.comb(len(pool),k),max(1,math.ceil(n/(19**k)),32));chosen=set()
        while len(chosen)<number:chosen.add(tuple(sorted(rng.choice(pool,k,replace=False).tolist())))
        sets=sorted(chosen)
    while len(result)<n:
        s=sets[len(result)%len(sets)] if sets else tuple(sorted(rng.choice(pool,k,replace=False).tolist()))
        aas=tuple(int((int(native[p])+1+rng.integers(19))%20) for p in s);identity=(s,aas)
        if identity in seen:continue
        seen.add(identity);result.append(dict(zip(s,aas)))
    return result

def load_payload(key):return torch.load(OUT/'inputs'/(key+'.pt'),map_location='cpu',weights_only=False)

@torch.inference_mode()
def pilot(device):
    engine=Engine(device=device);receipts=[]
    for key in ['stability_1UBQ','ppi_2PTC']:
        payload=load_payload(key);item=payload['item'];task=payload['source']['task'];pool=next(iter(payload['scenarios'].values()));ev=Evaluator(engine,item,task)
        checks=[]
        for k in [1,2,3]:
            changes=candidates(item,pool,k,100,seed=17+k,workload='reuse')
            sync(device);t=time.perf_counter();native=ev.native(changes);sync(device);nt=time.perf_counter()-t
            ev.cache={};ev.count=0;sync(device);t=time.perf_counter();cached=ev.cached(changes);sync(device);ct=time.perf_counter()-t
            error=float(np.max(np.abs(native-cached)));passed=bool(np.allclose(native,cached,atol=1e-5,rtol=1e-5));check=dict(order=k,candidates=len(changes),unique_site_sets=len({tuple(sorted(c)) for c in changes}),max_abs_error=error,passed=passed,native_seconds=nt,cached_cold_seconds=ct)
            checks.append(check);log('pilot_check',key=key,**check)
            if not passed:raise RuntimeError('Native-cache equivalence failed '+str(check))
        rec=dict(key=key,device=device,length=len(item['S']),checks=checks,passed=True,identity=engine.identity)
        atomic(OUT/'pilot'/(key+'.json'),rec);receipts.append(rec)
    atomic(OUT/'pilot'/'completion.json',dict(passed=True,receipts=receipts,script_sha256=sha(__file__)))
    log('pilot_complete',passed=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','pilot']);parser.add_argument('--device',default='cuda:1');args=parser.parse_args()
    if os.environ.get('NECTO_ALLOW_BENCHMARK')!='1': raise RuntimeError('Explicit benchmark opt-in required; this reference does not run automatically.')
    OUT.mkdir(parents=True,exist_ok=True)
    if args.mode=='prepare':prepare()
    else:pilot(args.device)
if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc();sys.exit(1)
