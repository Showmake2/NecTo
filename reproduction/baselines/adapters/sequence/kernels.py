"""Recovered native baseline scoring, without historical queues or predictions."""
from pathlib import Path
import argparse
import ast
import gc
import gzip
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import tempfile

from common import AA, THREE, Unsupported, MissingAsset, checked_asset, pdb_text, require_finite, sha

ASSET_PINS=json.loads((Path(__file__).parent/'asset_pins.json').read_text())

ESM_PINS = {
 'ESM-2':['ea9d0522b335a8778dea6535a65301f10208dece28cd5865482b0b1fc446168c'],
 'ESM-1v':['9519ee60f1cddad3c101afb1f42612499e188534969c3f682e94850870f70433','5b7b095e8eafc53ccfe5994b954fb756bfe7a081f22b4caa1ed59b77b90bcf81','bc5cb2f2a1b35def284e2b2833ae58c803ca9c61b16b72c1dd54c54e76df0b67','44750a28c09f7ba9e7ccb7aeaba812cbbe90eb2a8a2c658dc5fa165f7090a15a','69ffd06be29aaaf105eda919f23e5ac4a6872e7907fbf1f087fd942abdb3adf7']}
PROTOCOLS = {'ESM-2':'ESM2_WT_single_mask_chain_focal1022_sum_v1',
 'ESM-1v':'ESM1v5_WT_single_mask_chain_focal1022_mean_v1',
 'ESM-IF1':'IF1_changed_chains_target_first_multichain_full_sumLL_v1',
 'SaProt':'SaProt650MPDB_WT3Di_joint_AAmask_marginal21_sum_v1',
 'ProSST-4096':'ProSST4096_WT_visible_chain_native_quantizer_logodds_v1',
 'MIF':'MIF4_physical_chain_WT_single_mask_additive_v2',
 'Pythia':'Pythia_c_plus_p_native_single_logratio_WT_additive_v1'}

def extract(path, names, ns):
    nodes=[n for n in ast.parse(Path(path).read_text(encoding='utf-8')).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    if {n.name for n in nodes} != set(names): raise MissingAsset('Required official definitions missing: '+str(path))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)

class Kernel:
    def __init__(self,method,config,device):
        import torch
        self.torch=torch; self.method=method; self.config=config; self.device=device; self.pins=[]; self.forward_calls=0
        torch.set_num_threads(int(config.get('threads',2))); torch.manual_seed(0)
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        self.result_cache={}
        self.compatibility=[]
        self.temp=tempfile.TemporaryDirectory(prefix='NecTo-'+method.replace('/','-')+'-',dir=config.get('scratch_dir'))
        self.root=Path(self.temp.name)
        if method in ESM_PINS: self.init_esm()
        elif method=='ESM-IF1': self.init_if1()
        elif method=='SaProt': self.init_saprot()
        elif method=='ProSST-4096': self.init_prosst()
        elif method=='MIF': self.init_mif()
        elif method=='Pythia': self.init_pythia()
        else: raise Unsupported('Unknown sequence method')

    def asset(self,value,expected=None):
        path,digest=checked_asset(value,expected); self.pins.append(dict(path=path,sha256=digest)); return path

    def gpu_check(self):
        if not self.device.startswith('cuda'): return
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        try:
            from runtime import verify_gpu_identity
            self.gpu_identity=verify_gpu_identity()
        except ImportError:
            rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader,nounits'],text=True)
            matches=[line.split(',',1)[1].strip() for line in rows.splitlines() if line.split(',',1)[0].strip()==str(os.getpid())]
            if not matches or not all(Path(p).name.startswith('NecTo') for p in matches): raise RuntimeError('Actual NVIDIA process executable must begin with NecTo')
            self.gpu_identity=[[str(os.getpid()),name] for name in matches]

    def init_esm(self):
        self.weights=self.config.get('weights',[])
        if len(self.weights)!=len(ESM_PINS[self.method]): raise MissingAsset('Expected '+str(len(ESM_PINS[self.method]))+' exact ensemble weights')
        self.weights=[self.asset(w,p) for w,p in zip(self.weights,ESM_PINS[self.method])]

    def score_esm(self,chains,events):
        import esm
        self.asset(Path(esm.__file__))
        self.asset(Path(esm.pretrained.__file__))
        torch=self.torch; members=[]; windows=[]
        torch.hub.download_url_to_file=lambda *a,**k: (_ for _ in ()).throw(MissingAsset('Local ESM assets required; downloads disabled'))
        for path in self.weights:
            with torch.serialization.safe_globals([argparse.Namespace]): model,alphabet=esm.pretrained.load_model_and_alphabet_local(path)
            model.eval().float().to(self.device);self.gpu_check(); convert=alphabet.get_batch_converter(); terms=[]
            for e in events:
                sequence=chains[e['chain']]['sequence'].replace('-','X'); pos=e['index']
                begin=max(0,min(pos-511,len(sequence)-1022)) if len(sequence)>1022 else 0
                text=sequence[begin:begin+1022]; center=pos-begin+1
                _,_,tokens=convert([('WT_chain',text)]); tokens[0,center]=alphabet.mask_idx
                with torch.inference_mode(): lp=model(tokens.to(self.device),repr_layers=[],return_contacts=False)['logits'][0,center].float().log_softmax(-1)
                self.forward_calls+=1;terms.append(float(lp[alphabet.get_idx(e['mutant'])]-lp[alphabet.get_idx(e['wt'])]));windows.append([e['chain'],pos,begin,len(text)])
            members.append(sum(terms));model.to('cpu');del model;gc.collect()
            if self.device.startswith('cuda'):torch.cuda.empty_cache()
        return sum(members)/len(members),dict(member_scores=members,windows=windows,members=len(members))

    def legacy_biotite(self):
        # Biotite 1.0 removed this deprecated name. The replacement is the
        # official N/CA/C amino-acid backbone filter, not a new parser.
        import biotite.structure as structure
        if not hasattr(structure,'filter_backbone'):
            structure.filter_backbone=structure.filter_peptide_backbone
            self.compatibility.append('biotite.filter_backbone -> official filter_peptide_backbone')

    def init_if1(self):
        self.legacy_biotite()
        import esm.pretrained
        from esm.inverse_folding.util import get_sequence_loss
        from esm.inverse_folding import multichain_util
        torch=self.torch;path=self.asset(self.config.get('weight'),'be4ba36edec22a9bfaa4946ff6b2815f1f19d8a3d7e0eada8b796d5a0eae9fd4')
        payload=torch.load(path,map_location='cpu',weights_only=False)
        model,alphabet,state=esm.pretrained._load_model_and_alphabet_core_v1(payload)
        model.load_state_dict(state,strict=True);self.model=model.eval().float().to(self.device);self.alphabet=alphabet; self.mu=multichain_util;self.loss=get_sequence_loss;self.gpu_check()
        owner=self
        class Transport:
            def forward(self,coords,padding_mask,confidence,prev_output_tokens):
                with torch.inference_mode(): logits,extra=owner.model.forward(coords.to(owner.device),padding_mask.to(owner.device),confidence.to(owner.device),prev_output_tokens.to(owner.device))
                owner.forward_calls+=1
                return logits.detach().cpu(),extra
        self.facade=Transport()

    def score_if1(self,chains,events):
        import numpy as np
        if any(set(c['sequence'])-set(AA+'X') for c in chains.values()):raise Unsupported('IF1 original protocol rejects reference gaps/non-native sequence tokens')
        coords={ch:c['coords'][:,:3].astype(np.float32) for ch,c in chains.items()}; total=0.;parts={}
        for chain in dict.fromkeys(e['chain'] for e in events):
            relevant=[e for e in events if e['chain']==chain]
            if any(not np.isfinite(coords[chain][e['index']]).all() for e in relevant): raise Unsupported('IF1 target N/CA/C missing')
            full=self.mu._concatenate_coords(coords,chain); wt=chains[chain]['sequence'];mut=list(wt)
            for e in relevant:mut[e['index']]=e['mutant']
            def likelihood(seq):
                loss,pad=self.loss(self.facade,self.alphabet,full,seq)
                if pad.any() or not np.isfinite(loss).all():raise Unsupported('IF1 target loss nonfinite/padded')
                return float(-np.sum(loss*~pad))
            w,m=likelihood(wt),likelihood(''.join(mut));parts[chain]=dict(WT_sumLL=w,MUT_sumLL=m,delta=m-w);total+=m-w
        return total,dict(chain_scores=parts)

    def init_saprot(self):
        from transformers import EsmTokenizer,EsmConfig,EsmForMaskedLM
        torch=self.torch;root=Path(self.config.get('model_dir',''))
        for name,pin in ASSET_PINS['SaProt'].items():self.asset(root/name,pin)
        self.asset(root/'pytorch_model.bin','f37c51299a3ee31ead2823b835300e5d12f60453a2f69d2b977aa2a36b99641a')
        raw=json.loads(Path(self.asset(root/'config.json')).read_text()); state=torch.load(root/'pytorch_model.bin',map_location='cpu',weights_only=True)
        model=EsmForMaskedLM(EsmConfig(**raw));missing={'esm.contact_head.regression.bias','esm.contact_head.regression.weight','esm.embeddings.position_embeddings.weight'}
        if set(model.state_dict())-set(state)!=missing or set(state)-set(model.state_dict())!={'esm.embeddings.position_ids'}:raise MissingAsset('Unexpected SaProt scoring-subgraph state keys')
        model.esm.contact_head=None;model.esm.embeddings.position_embeddings=None;model.esm.embeddings.register_buffer('position_ids',state['esm.embeddings.position_ids'],persistent=True)
        model.load_state_dict(state,strict=True);self.model=model.eval().float().to(self.device);self.tokenizer=EsmTokenizer.from_pretrained(str(root),local_files_only=True);self.vocab=self.tokenizer.get_vocab();self.SS='pynwrqhgdlvtmfsaeikc#'
        if len(self.vocab)!=446 or sum(p.numel() for p in model.parameters())!=651571646:raise MissingAsset('Unexpected SaProt model/vocabulary')
        foldseek=Path(self.asset(self.config.get('foldseek')));self.foldseek=self.root/'NecTo-Foldseek';shutil.copyfile(foldseek,self.foldseek);self.foldseek.chmod(0o755);self.gpu_check()

    def score_saprot(self,chains,events):
        total=0.;parts={};torch=self.torch
        for chain in dict.fromkeys(e['chain'] for e in events):
            c=chains[chain];p=self.root/'chain.pdb';out=self.root/'tokens.tsv';p.write_text(pdb_text(c),encoding='ascii')
            command=[str(self.foldseek),'structureto3didescriptor','-v','0','--threads','1','--chain-name-mode','1',str(p),str(out)]
            result=subprocess.run(command,capture_output=True,text=True,timeout=300)
            if result.returncode:raise Unsupported('Foldseek descriptor failed: '+result.stderr[-200:])
            emitted=[l.split('\t') for l in out.read_text().splitlines()]
            if not emitted:raise Unsupported('Foldseek emitted no chain')
            seq,ss=emitted[0][1:3];ss=ss.lower();expected=c['sequence'];starts=[i for i in range(len(expected)-len(seq)+1) if expected[i:i+len(seq)]==seq]
            if len(starts)!=1 or len(seq)!=len(ss) or not set(ss)<=set(self.SS):raise Unsupported('SaProt first native fragment mapping ambiguous')
            begin=starts[0];local=[(e['index']-begin,e) for e in events if e['chain']==chain]
            if any(not 0<=i<len(seq) for i,e in local):raise Unsupported('SaProt target outside emitted fragment')
            if len(seq)>2048:raise Unsupported('SaProt native fragment exceeds recorded 2048 limit')
            tokens=[(a if a in AA else '#')+b for a,b in zip(seq,ss)];masked=tokens.copy()
            for i,e in local:masked[i]='#'+masked[i][1]
            encoded=self.tokenizer([' '.join(masked)],return_tensors='pt')
            if encoded['input_ids'].shape[1]!=len(seq)+2:raise Unsupported('SaProt token alignment mismatch')
            with torch.inference_mode():logits=self.model(**{k:v.to(self.device) for k,v in encoded.items()}).logits[0]
            self.forward_calls+=1;terms=[]
            for i,e in local:
                lp=logits[i+1].double()
                marginal={a:torch.logsumexp(lp[[self.vocab[a+s] for s in self.SS]],dim=-1) for a in (e['wt'],e['mutant'])}
                terms.append(float(marginal[e['mutant']]-marginal[e['wt']]))
            value=sum(terms);total+=value;parts[chain]=dict(score=value,joint_mask_sites=[i for i,e in local],fragment_begin=begin,combined_tokens_sha256=__import__('hashlib').sha256(''.join(tokens).encode()).hexdigest())
        return total,dict(chain_scores=parts,full_native_class_strict_load=False,scoring_subgraph_strict_load=True)

    def init_prosst(self):
        self.legacy_biotite()
        import sys
        from transformers import AutoModelForMaskedLM,AutoTokenizer
        root=Path(self.config.get('model_dir',''));source=Path(self.config.get('source_dir',''));static=source/'prosst/structure/static'
        for name,pin in ASSET_PINS['ProSST-4096'].items():
            folder,relative=name.split('/',1)
            self.asset((root if folder=='model' else source)/relative,pin)
        self.asset(root/'model.safetensors','c31a7e74863e77d89338e5c0c61a75de8126e2f15ce7aa45c1131afd086ee6db')
        ae=self.asset(self.config.get('autoencoder',static/'AE.pt'),'57cf97ace00c8e0413e3c2a1407d299d86d99ed22982202c1bc652f7f762b3a3');cluster=self.asset(self.config.get('quantizer',static/'4096.joblib'),'391ad839ef5019058486661547e34cea6e94234e3d52526659ee43bd1460d97c')
        sys.path.insert(0,str(source));import prosst.structure.get_sst_seq as quantizer
        self.asset(Path(quantizer.__file__),'5f5f83bf4ed00ce39afa0bbe985830bd7d2749517259f58f7eb84d1ef9500ed6');self.torch.manual_seed(20261012);quantizer.iter_parallel_map=lambda func,data,workers=2:iter(map(func,data))
        self.predictor=quantizer.SSTPredictor(model_path=ae,cluster_dir=str(Path(cluster).parent),cluster_model=[Path(cluster).name],num_processes=0,num_threads=2,max_batch_nodes=5000,device=self.device,structure_vocab_size=4096);self.predictor.model.eval().float()
        self.model=AutoModelForMaskedLM.from_pretrained(str(root),trust_remote_code=True,local_files_only=True).eval().float().to(self.device);self.tokenizer=AutoTokenizer.from_pretrained(str(root),trust_remote_code=True,local_files_only=True);self.vocab=self.tokenizer.get_vocab();self.gpu_check()

    def score_prosst(self,chains,events):
        import numpy as np
        torch=self.torch;parts={};total=0.
        for ch in dict.fromkeys(e['chain'] for e in events):
            c=chains[ch];ids=[i for i,a in enumerate(c['sequence']) if a in AA and np.isfinite(c['coords'][i,:4]).all()];lookup={i:j for j,i in enumerate(ids)}
            relevant=[e for e in events if e['chain']==ch]
            if any(e['index'] not in lookup for e in relevant):raise Unsupported('ProSST target backbone unavailable')
            sequence=''.join(c['sequence'][i] for i in ids);path=self.root/'prosst.pdb';path.write_text(pdb_text(c,ids,only_backbone=True),encoding='ascii')
            result=self.predictor.predict_from_pdb(str(path),cache_subgraph_dir=None)
            if len(result)!=1 or result[0]['aa_seq']!=sequence:raise Unsupported('ProSST quantizer sequence mismatch')
            tokens=[int(t) for t in result[0]['4096_sst_seq']]
            encoded=self.tokenizer([sequence],return_tensors='pt');ss=torch.tensor([[1,*[t+3 for t in tokens],2]],device=self.device)
            if encoded['input_ids'].shape!=ss.shape:raise Unsupported('ProSST structure-token alignment mismatch')
            with torch.inference_mode():lp=self.model(input_ids=encoded['input_ids'].to(self.device),attention_mask=encoded['attention_mask'].to(self.device),ss_input_ids=ss).logits[0,1:-1].float().log_softmax(-1)
            self.forward_calls+=1;value=sum(float(lp[lookup[e['index']],self.vocab[e['mutant']]]-lp[lookup[e['index']],self.vocab[e['wt']]]) for e in relevant);total+=value;parts[ch]=dict(score=value,structure_tokens=tokens,canonical_indices=ids)
        return total,dict(chain_profiles=parts)

    def init_mif(self):
        import sys
        torch=self.torch;source=Path(self.config.get('source_dir',''));sys.path.insert(0,str(source))
        for name,blob in ASSET_PINS['MIF'].items():
            path=Path(self.asset(source/name));raw=path.read_bytes()
            if hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=blob:raise MissingAsset('MIF official source blob mismatch: '+name)
        from sequence_models import pretrained as native
        from sequence_models.constants import PROTEIN_ALPHABET,MASK
        from sequence_models.collaters import SimpleCollater,StructureCollater
        from sequence_models.pdb_utils import process_coords
        self.asset(Path(native.__file__));weight=self.asset(self.config.get('weight'),'9e9bf274e792cf4a13b7288df69e509f193a835ddbeecb3a86aa12604f80dec8')
        payload=torch.load(weight,map_location='cpu',weights_only=True)
        if payload['model']!='mif':raise MissingAsset('Only original MIF is supported')
        gnn=native.load_gnn(payload);gnn.load_state_dict(payload['model_state_dict'],strict=True);self.model=native.MIF(gnn,cnn=None).eval().float().to(self.device)
        if sum(p.numel() for p in self.model.parameters())!=3442338:raise MissingAsset('Unexpected MIF parameter count')
        self.alphabet=PROTEIN_ALPHABET;self.mask=MASK;self.process_coords=process_coords;self.collater=StructureCollater(SimpleCollater(PROTEIN_ALPHABET,pad=True),n_connections=30);self.gpu_check()

    def score_mif(self,chains,events):
        import numpy as np
        torch=self.torch;total=0.;parts={}
        for ch in dict.fromkeys(e['chain'] for e in events):
            c=chains[ch];seen=np.flatnonzero(c.get('observed_any',np.isfinite(c['coords']).any((1,2))))
            if not len(seen):raise Unsupported('MIF no observed coordinates')
            if self.input_kind=='rf14':
                lo,hi=int(seen[0]),int(seen[-1]);lookup={i:i-lo for i in range(lo,hi+1)};seq=c['sequence'][lo:hi+1].replace('-','X');coords=c['coords'][lo:hi+1,:3].copy()
            else:
                positions=[p-c['positions'][0] for p in c['positions']];seq=['X']*(positions[-1]+1);coords=np.full((len(seq),3,3),np.nan,dtype=np.float64);lookup={i:p for i,p in enumerate(positions)}
                for i,p in enumerate(positions):seq[p]=c['sequence'][i];coords[p]=c['coords'][i,:3]
                seq=''.join(seq)
            local=[(lookup.get(e['index']),e) for e in events if e['chain']==ch]
            if any(i is None or not np.isfinite(coords[i]).all() for i,e in local):raise Unsupported('MIF target N/CA/C absent from observed envelope')
            maps=self.process_coords({'N':coords[:,0],'CA':coords[:,1],'C':coords[:,2]});maps=[torch.tensor(x,dtype=torch.float32) for x in maps]
            base=self.collater([[seq,*[x.clone() for x in maps]]]);src=base[0].repeat(len(local),1)
            for j,(i,e) in enumerate(local):src[j,i]=self.alphabet.index(self.mask)
            value=0.
            for begin in range(0,len(local),2):
                group=local[begin:begin+2]
                graph=(src[begin:begin+2],*[x.expand(len(group),*x.shape[1:]).contiguous() for x in base[1:]])
                with torch.inference_mode():logits=self.model(*[x.to(self.device) for x in graph],result='logits')
                self.forward_calls+=1
                # Original worker applies the official 30-token log-softmax in FP32.
                for j,(i,e) in enumerate(group):
                    lp=torch.log_softmax(logits[j,i],dim=-1)
                    value+=float(lp[self.alphabet.index(e['mutant'])]-lp[self.alphabet.index(e['wt'])])
            total+=value;parts[ch]=dict(score=value,length=len(seq),single_mask_sites=[i for i,e in local],missing_context_retained=True)
        return total,dict(chain_scores=parts)

    def init_pythia(self):
        import numpy as np
        from Bio.PDB import PDBParser,FastMMCIFParser
        from Bio.PDB.Polypeptide import three_to_index
        torch=self.torch;root=Path(self.config.get('source_dir',''))
        model_src=self.asset(root/'pythia/model.py','130cd77b75b61c68f2d8291f8ba1c0819b3f6ad2889a83e05cb0f58046dc685f')
        pdb_src=self.asset(root/'pythia/pdb_utils.py','14224120b94b5fd535c6130dfae8a41f8034b1f0f7112cc58c3aaf2a3e2e7460')
        ns=dict(torch=torch,nn=torch.nn,np=np,F=torch.nn.functional,Tensor=torch.Tensor,gzip=gzip,PDBParser=PDBParser,FastMMCIFParser=FastMMCIFParser,three_to_index=three_to_index)
        extract(model_src,{'AMPNNLayer','AMPNN'},ns);extract(pdb_src,{'ProtBB','mk_zero_prot','read_pdb_to_protbb','get_neighbor'},ns)
        self.ns=ns;self.models=[];weights=self.config.get('weights',[])
        if len(weights)!=2:raise MissingAsset('Pythia requires c and p models')
        for w,pin in zip(weights,['3cbfbfcc449ff810e662b3ae5e1ecc0f8636a62b92d10722b00a1931147f93af','17523c65b0b8a36ec16dfa15d1e56154ead3394f907a189bc48d0bc9f7168b81']):
            model=ns['AMPNN'](embed_dim=128,edge_dim=27,node_dim=28,dropout=.2,layer_nums=3,token_num=21);model.load_state_dict(torch.load(self.asset(w,pin),map_location='cpu',weights_only=True),strict=True);self.models.append(model.eval().float().to(self.device))
        self.gpu_check()

    def score_pythia(self,chains,events):
        import numpy as np
        if self.task!='folding' or len(chains)!=1:raise Unsupported('Current Result2 Pythia protocol supports folding single-chain only')
        ch=next(iter(chains));c=chains[ch];ids=[i for i,a in enumerate(c['sequence']) if a in AA and np.isfinite(c['coords'][i,:4]).all()];lookup={i:j for j,i in enumerate(ids)}
        if any(e['index'] not in lookup for e in events):raise Unsupported('Pythia target missing NCACO backbone')
        path=self.root/'pythia.pdb';path.write_text(pdb_text(c,ids,preserve_indices=True),encoding='ascii');prot=self.ns['read_pdb_to_protbb'](str(path));node,edge,_=self.ns['get_neighbor'](prot,noise_level=0.0)
        sites=sorted({lookup[e['index']] for e in events});torch=self.torch;terms=[]
        for model in self.models:
            with torch.inference_mode():logits,_=model(node[:,sites,:].to(self.device),edge[:,sites,:].to(self.device))
            self.forward_calls+=1
            prob=torch.softmax(logits,-1).cpu().numpy();by={site:j for j,site in enumerate(sites)}
            # Preserve native softmax->numpy log route rather than changing precision/reduction.
            value=sum(float(np.log(prob[by[lookup[e['index']]],AA.index(e['mutant'])]/prob[by[lookup[e['index']]],AA.index(e['wt'])])) for e in events);terms.append(value)
        return sum(terms),dict(member_scores=terms,multisite='additive_WT_context_not_joint',canonical_indices=ids)

    def score(self,request,chains,events):
        self.task=request['task'];self.input_kind=request.get('input_kind','pdb')
        effective=[e for e in events if e['wt']!=e['mutant']]
        if not effective:return 0.,dict(noop=True,declared_mutations=events)
        fun={'ESM-2':self.score_esm,'ESM-1v':self.score_esm,'ESM-IF1':self.score_if1,'SaProt':self.score_saprot,'ProSST-4096':self.score_prosst,'MIF':self.score_mif,'Pythia':self.score_pythia}[self.method]
        key=json.dumps([request['input_sha256'],list(chains),effective],sort_keys=True)
        if key in self.result_cache:
            score,metadata=self.result_cache[key]
            return score,dict(metadata,declared_mutations=events,identical_request_reused=True)
        score,metadata=fun(chains,effective)
        score=require_finite(score)
        self.result_cache[key]=(score,metadata)
        return score,dict(metadata,declared_mutations=events,compatibility=self.compatibility)
