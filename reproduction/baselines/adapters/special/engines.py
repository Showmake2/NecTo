"""Real native scoring entrypoints for five external methods.

No prediction table is imported. Dependencies and weights remain external.
"""
from pathlib import Path
from types import SimpleNamespace
import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from common import AA, AA3, MissingAsset, Unsupported, asset, sha, file_pin, effective_changes, backbone_pdb, genuine_msa

FAM_SHA='81112a9b8d436d9baf5233a3603bac911c75b9782ced59dae5a2726316802218'
CARBON_SHA='7b3304eb2ada41935a1ca1b12be835b0eb0587286ecebac127f4b9a98e4812cb'


def torch_state(device):
    import torch
    torch.set_num_threads(2);torch.set_grad_enabled(False);torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if device.startswith('cuda'):
        if not torch.cuda.is_available():raise MissingAsset('CUDA requested but unavailable')
        torch.cuda.set_device(device)
    return torch


class FAMPNN:
    def __init__(self,cfg,device):
        self.cfg=cfg;self.device=device
        root=asset(cfg,'source_root');w=asset(cfg,'checkpoint',FAM_SHA)
        sys.path.insert(0,str(root))
        torch=torch_state(device)
        from fampnn.model.sd_model import SeqDenoiser
        from fampnn import scoring_utils,sampling_utils
        from fampnn.data.data import load_feats_from_pdb,process_single_pdb
        from fampnn.data import residue_constants as rc
        from omegaconf import OmegaConf
        payload=torch.load(w,map_location='cpu',weights_only=False)
        self.model=SeqDenoiser(payload['model_cfg']).eval()
        self.model.load_state_dict(payload['state_dict'],strict=True);self.model.to(device)
        # The author API calls model.score(), rather than Module.__call__().
        original_score=self.model.score
        def tracked_score(*args,**kwargs):
            self.forward_executed=True
            return original_score(*args,**kwargs)
        self.model.score=tracked_score
        self.torch=torch;self.fam=(scoring_utils,sampling_utils,load_feats_from_pdb,process_single_pdb,rc)
        score_config=asset({'config':cfg.get('score_config',str(root/'configs/score.yaml'))},'config')
        self.diff=OmegaConf.to_container(OmegaConf.load(score_config).scn_diffusion,resolve=True)
        if self.diff['num_steps']!=50 or self.diff['step_scale']!=1.5:
            raise Unsupported('requires frozen native50-step, scale1.5 FAMPNN procedure')
        self.times=sampling_utils.get_timesteps_from_schedule(**self.diff['timestep_schedule'])
        self.protocol=cfg.get('protocol','native_complex_v5')
        if self.protocol not in ('native_complex_v5','binding_cycle_v1'):
            raise Unsupported('unknown FAMPNN protocol')
        self.protocol_id='FAMPNN_0.3_cath_'+self.protocol+'_sidechains50'
        self.meta=dict(checkpoint=file_pin(w),source_scoring=file_pin(root/'fampnn/scoring_utils.py'),
            score_config=file_pin(score_config),torch=torch.__version__,protocol=self.protocol,
            archived_export_lineage_certified=False)

    def score(self,row,s,changes,pdb,scratch):
        import numpy as np
        scoring,sampling,load,process,rc=self.fam
        contexts={'complex':(pdb,list(range(len(s.sequence))))}
        if self.protocol=='binding_cycle_v1' and row['task']=='binding':
            for label,chains in [('left',row['left']),('right',row['right'])]:
                ids=[i for i,k in enumerate(s.residue_ids) if k[0] in chains]
                path=scratch/(label+'.pdb')
                lines=[line+'\n' for line in pdb.read_text().splitlines() if line.startswith(('ATOM  ','HETATM')) and line[21] in chains]
                path.write_text(''.join(lines)+'TER\nEND\n');contexts[label]=(path,ids)
        values={};proof={}
        for label,(path,ids) in contexts.items():
            lookup={i:j for j,i in enumerate(ids)}
            chg=[(lookup[i],AA[a]) for i,a in changes if i in lookup and AA[a]!=s.sequence[i]]
            if not chg:values[label]=0.;continue
            feats=load(str(path));batch=process(feats)
            seq=''.join(rc.idx_to_restype_with_x[int(x)] for x in batch['aatype'])
            if seq!=''.join(s.sequence[i] for i in ids):
                raise Unsupported('native FAMPNN parser sequence/order differs; no realignment or repair')
            xyz=batch['x'][:,[rc.atom_order[n] for n in ('N','CA','C','O')],:].numpy()
            expected=s.coordinates[ids];valid=s.mask[ids].astype(bool)
            if xyz.shape!=expected.shape or not np.isfinite(xyz[valid]).all() or np.max(np.abs(xyz[valid]-expected[valid]))>.00051:
                raise Unsupported('native FAMPNN observed backbone differs from canonical input')
            batches={k:batch[k][None].to(self.device) for k in ('x','aatype','seq_mask','missing_atom_mask','residue_index','chain_index')}
            mutations=':'.join(seq[i]+str(i)+aa for i,aa in chg)
            # Exact v5 seed removes legacy ppi_ prefix. Arbitrary IDs stay label-free.
            seed_key=str(row['id']);seed_key=seed_key[4:] if seed_key.startswith('ppi_') else seed_key
            seed=int(hashlib.sha256((seed_key+label).encode()).hexdigest()[:8],16)%(2**31)
            sampling.seed_everything(seed)
            scd=dict(num_steps=self.diff['num_steps'],timesteps=self.times[None].to(self.device),
                step_scale=self.diff['step_scale'],churn_cfg=copy.deepcopy(self.diff['churn_cfg']))
            mode='single' if len(chg)==1 else 'multiple'
            score=scoring.score_seq(model=self.model,**{k:v.clone() for k,v in batches.items()},
                mutations=[mutations],scd_inputs=scd,method=mode,seq_only=False)
            values[label]=float(score.cpu()[0]);proof[label]=dict(seed=seed,method=mode,packing_steps=50,
                native_mutations=mutations,atoms_not_completed=True)
        value=values['complex']-values.get('left',0.)-values.get('right',0.)
        return value,dict(native_scores=values,contexts=proof,**self.meta)


class CarbonDesign:
    def __init__(self,cfg,device):
        root=asset(cfg,'source_root');w=asset(cfg,'checkpoint',CARBON_SHA);esm=asset(cfg,'esm_checkpoint')
        sys.path.insert(0,str(root));torch=torch_state(device)
        from carbondesign.model.carbondesign import CarbonDesign as Model
        from carbondesign.testloader.dataset_test import MonomerDataset
        from carbondesign.model.features import FeatureBuilder
        from carbondesign.common import residue_constants as rc
        from run_carbondesign import mrf_score
        import ml_collections,argparse
        config_path=asset({'config':cfg.get('model_config',str(root/'config/config_model_mrf_pair_enable_esm_sc.json'))},'config')
        data_path=asset({'config':cfg.get('data_config',str(root/'config/config_data_mrf2.json'))},'config')
        config=ml_collections.ConfigDict(json.loads(config_path.read_bytes()))
        config.model.embeddings_and_seqformer.lm.model_path=str(esm)
        torch.serialization.add_safe_globals([argparse.Namespace])
        model=Model(config.model);checkpoint=torch.load(w,map_location='cpu',weights_only=False)
        model.load_state_dict({k.removeprefix('module.'):v for k,v in checkpoint['model'].items()},strict=True)
        model.register_forward_pre_hook(lambda *_:setattr(self,'forward_executed',True))
        features=json.loads(data_path.read_bytes())
        for _,kw in features:
            if 'device' in kw:kw['device']=device
        self.state=dict(model=model.to(device).eval(),builder=FeatureBuilder(features),
            collator=MonomerDataset('',[]).collate_fn,rc=rc,native_mrf=mrf_score,device=device)
        from reference import carbon_readout
        self.kernel=carbon_readout
        self.kernel.CARBON_MAXLEN=int(cfg.get('max_chain_length',600))
        self.protocol_id='CarbonDesign_native_chainwise_MRF_mut_minus_WT'
        self.meta=dict(checkpoint=file_pin(w),esm_checkpoint=file_pin(esm),model_config=file_pin(config_path),
            data_config=file_pin(data_path),readout='changed physical chains; no binding cycle',torch=torch.__version__)

    def score(self,row,s,changes,pdb,scratch):
        src=dict(structure=dict(path=str(pdb),sha256=sha(pdb)))
        rows=[dict(input_id=row['id'],genotype=changes)]
        bridge=SimpleNamespace(AA=AA,effective_changes=effective_changes)
        values,proof=self.kernel.carbon(self.state,src,s,rows,bridge,scratch)
        result=values[row['id']]
        if result['score'] is None:raise Unsupported(json.dumps(result.get('reasons')))
        return float(result['score']),dict(native_result=result,proof=proof,**self.meta)


class VenusREM:
    def __init__(self,cfg,device):
        root=asset(cfg,'source_root');model_root=asset(cfg,'model_root')
        ae=asset(cfg,'quantizer_checkpoint');cluster=asset(cfg,'cluster_root')
        asset({'cluster':str(cluster/'2048.joblib')},'cluster')
        sys.path.insert(0,str(root/'src'));torch=torch_state(device)
        import argparse
        torch.serialization.add_safe_globals([argparse.Namespace])
        import structure.get_sst_seq as quantizer
        from transformers import AutoModelForMaskedLM,AutoTokenizer
        quantizer.iter_parallel_map=lambda func,data,workers=2:iter(map(func,data))
        self.predictor=quantizer.SSTPredictor(model_path=str(ae),cluster_dir=str(cluster),cluster_model=['2048.joblib'],
            num_processes=0,num_threads=2,max_batch_nodes=5000,device=device,structure_vocab_size=2048)
        self.predictor.model.eval().float()
        self.predictor.model.register_forward_pre_hook(lambda *_:setattr(self,'forward_executed',True))
        self.model=AutoModelForMaskedLM.from_pretrained(str(model_root),trust_remote_code=True,local_files_only=True).eval().float().to(device)
        self.model.register_forward_pre_hook(lambda *_:setattr(self,'forward_executed',True))
        self.tokenizer=AutoTokenizer.from_pretrained(str(model_root),trust_remote_code=True,local_files_only=True)
        self.torch=torch;self.device=device;self.cfg=cfg
        self.protocol_id='VenusREM_ProSST2048_WTvisible_chain_additive_alpha0.8'
        self.meta=dict(quantizer=file_pin(ae),cluster=file_pin(cluster/'2048.joblib'),
            model_files=[file_pin(p) for p in sorted(model_root.iterdir()) if p.suffix in ('.json','.py','.safetensors','.bin','.txt')],
            alpha=.8,torch=torch.__version__)

    def score(self,row,s,changes,pdb,scratch):
        from reference.venus_msa_counts import stream_count_matrix
        torch=self.torch;vocab=self.tokenizer.get_vocab();value=0.;proof={}
        for chain in dict.fromkeys(s.residue_ids[i][0] for i,a in changes if AA[a]!=s.sequence[i]):
            ids=[i for i,k in enumerate(s.residue_ids) if k[0]==chain and s.mask[i] and s.sequence[i] in AA]
            lookup={i:j for j,i in enumerate(ids)};seq=''.join(s.sequence[i] for i in ids)
            key=hashlib.sha256(seq.encode()).hexdigest();entry=self.cfg.get('msas',{}).get(key)
            if not entry:raise MissingAsset('genuine chain-specific MSA missing for sequence SHA256 '+key)
            msa=asset(entry,'path',entry.get('sha256'));msa_proof=genuine_msa(msa,seq,entry.get('provenance'))
            chain_path=scratch/('venus_'+chain+'.pdb');backbone_pdb(s,ids,chain_path)
            result=self.predictor.predict_from_pdb(str(chain_path),cache_subgraph_dir=None)
            if len(result)!=1 or result[0]['aa_seq']!=seq:raise Unsupported('native ProSST token sequence mismatch')
            tokens=[int(t) for t in result[0]['2048_sst_seq']]
            ss=torch.tensor([[1,*[t+3 for t in tokens],2]],device=self.device)
            encoded=self.tokenizer([seq],return_tensors='pt')
            if encoded['input_ids'].shape!=ss.shape:raise Unsupported('native ProSST token length mismatch')
            with torch.inference_mode():
                out=self.model(input_ids=encoded['input_ids'].to(self.device),attention_mask=encoded['attention_mask'].to(self.device),ss_input_ids=ss)
                lp=out.logits[0,1:-1,:].float().log_softmax(-1)
            count,start,stop,num=stream_count_matrix(msa,self.tokenizer,len(seq))
            if (start,stop)!=(0,len(seq)) or num<3:raise Unsupported('native retrieval MSA coverage differs')
            count=count/count.sum(1,keepdim=True)
            lp=.2*lp+.8*torch.log_softmax(count.to(self.device),-1)
            for i,a in changes:
                if s.residue_ids[i][0]==chain:
                    if i not in lookup:raise Unsupported('native target absent from ProSST observed chain')
                    value+=float(lp[lookup[i],vocab[AA[a]]]-lp[lookup[i],vocab[s.sequence[i]]])
            proof[chain]=dict(sequence_sha256=key,MSA=msa_proof,structure_tokens=tokens,readout='WT_visible_chain_logodds')
        return value,dict(chains=proof,**self.meta)


class StructureDCA:
    def __init__(self,cfg,device):
        root=asset(cfg,'source_root');sys.path.insert(0,str(root))
        from structuredca import StructureDCA as Model
        self.cls=Model;self.cfg=cfg;self.fitted_here={}
        self.rsa=bool(cfg.get('reweight_by_rsa',False))
        self.protocol_id='StructureDCA_joint_genotype_negative_eval_mutation'+('_RSA' if self.rsa else '')
        self.meta=dict(source_root=str(root),source=file_pin(root/'structuredca/structuredca.py'),
            reweight_by_rsa=self.rsa,parameters=dict(distance_cutoff=8.,lambda_h=1.,
            lambda_J=1.,lambda_asymptotic=.001,min_seqid=.25,weights_seqid=.8,max_iterations=2000,num_threads=4,
            use_sparse_J=True,use_contacts_plddt_filter=False))

    def score(self,row,s,changes,pdb,scratch):
        seqs=[];groups=[];offsets=[];positions={}
        for chain in dict.fromkeys(k[0] for k in s.residue_ids):
            ids=[i for i,k in enumerate(s.residue_ids) if k[0]==chain];seq=''.join(s.sequence[i] for i in ids)
            if set(seq)-set(AA):raise Unsupported('native StructureDCA requires standard-AA chain sequence')
            if seq not in seqs:offsets.append(sum(map(len,seqs)));seqs.append(seq);groups.append([])
            k=seqs.index(seq);groups[k].append(chain)
            for j,i in enumerate(ids):positions[i]=(k,j,chain,offsets[k]+j)
        sequence=''.join(seqs);key=hashlib.sha256(json.dumps(seqs,separators=(',',':')).encode()).hexdigest()
        entry=self.cfg.get('input_assets',{}).get(row['input_sha256']) or self.cfg.get('input_assets',{}).get(key)
        if not entry:raise MissingAsset('real input-specific MSA/fitted coefficients missing; input SHA '+row['input_sha256']+' MSA key '+key)
        msa=asset(entry,'msa_path',entry.get('msa_sha256'))
        if len(seqs)>1 and not entry.get('service_native_pairing'):
            raise MissingAsset('native paired MSA required for heteromer; no concatenation substitute')
        msa_proof=genuine_msa(msa,sequence,entry.get('provenance'))
        cache=Path(entry.get('cache_dir') or scratch/'new_fit');cache.mkdir(parents=True,exist_ok=True)
        coeff=Path(entry.get('coefficients_path') or cache/'coefficients.npz')
        if not coeff.exists() and not self.cfg.get('allow_fit',False):
            raise MissingAsset('fitted h/J coefficients missing; allow_fit is false')
        fitted_in_session=self.fitted_here.get(str(coeff.resolve()))
        existing=coeff.exists()
        expected_coeff=entry.get('coefficients_sha256') or fitted_in_session
        if existing and not expected_coeff:
            raise MissingAsset('existing coefficients require SHA256 and input-specific provenance')
        if existing and sha(coeff)!=expected_coeff:
            raise MissingAsset('coefficients SHA256 mismatch')
        homo=':'.join(''.join(g) for g in groups) if any(len(g)>1 for g in groups) else None
        model=self.cls(msa_path=str(msa),pdb_path=str(pdb),chains=''.join(g[0] for g in groups),homomeric_chains=homo,
            **self.meta['parameters'],init_dca=False,dca_cache_path=str(coeff),distance_cache_path=str(cache/'distances.npy'),
            rsa_cache_path=str(cache/'rsa.txt'),weights_cache_path=str(cache/'sequence_weights.npz'),
            disable_log_colors=True,log_gd_steps=False,verbose=False)
        if model.target_sequence.sequence!=sequence:raise Unsupported('native StructureDCA target sequence differs')
        aligned=model.structure_sequence_alignment.seq_2_str_residues;native={};perchain={ch:{} for g in groups for ch in g}
        for i,a in changes:
            k,j,ch,n=positions[i];perchain[ch][j]=AA[a]
            if n in native and native[n]!=AA[a]:raise Unsupported('incompatible homomer mutant states')
            native[n]=AA[a]
            res=s.residue_ids[i]
            if aligned.get(str(n+1))!=res[0]+str(res[1])+res[2]:raise Unsupported('StructureDCA target alignment not exact')
        for g in groups:
            if any(perchain[ch]!=perchain[g[0]] for ch in g[1:]):raise Unsupported('native asymmetric homomer genotype unsupported')
        self.forward_executed=True
        model.init_dca()
        self.fitted_here[str(coeff.resolve())]=sha(coeff)
        mutation=':'.join(sequence[n]+str(n+1)+a for n,a in sorted(native.items()) if a!=sequence[n])
        value=-float(model.eval_mutation(mutation,reweight_by_rsa=self.rsa)) if mutation else 0.
        return value,dict(MSA=msa_proof,coefficients=file_pin(coeff),full_joint_genotype=True,
            native_parameter_evaluations=1,native_fit_performed=not existing,
            fitted_parameters_reused=existing,prediction_table_reused=False,**self.meta)


class FoldX:
    def __init__(self,cfg,device):
        self.cfg=cfg;self.binary=asset(cfg,'binary');self.rotabase=asset(cfg,'rotabase')
        if cfg.get('binary_sha256') and sha(self.binary)!=cfg['binary_sha256']:raise MissingAsset('FoldX binary SHA differs')
        if cfg.get('rotabase_sha256') and sha(self.rotabase)!=cfg['rotabase_sha256']:raise MissingAsset('FoldX rotabase SHA differs')
        if not cfg.get('license_confirmed',False):raise MissingAsset('licensed FoldX binary required: set license_confirmed only when licensed')
        self.protocol_id='FoldX_RepairPDB_BuildModel5_paired_negative_ddG'
        self.meta=dict(binary=file_pin(self.binary),rotabase=file_pin(self.rotabase),numberOfRuns=5,temperature=298.15,pH=7.,ionStrength=.05)

    def native(self,args,d,tag):
        """Child comm and argv0 are NecTo-prefixed before the executable starts."""
        link=d/'NecTo-FoldX'
        if not link.exists():link.symlink_to(self.binary)
        rb=d/'rotabase.txt'
        if not rb.exists():rb.symlink_to(self.rotabase)
        launch=Path(__file__).resolve().parents[1]/'runtime.py'
        # exec -a + symlink keep both argv0 and Linux comm identifiable as NecTo.
        argv=[str(link),*args]
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        started=time.time()
        with (d/(tag+'.log')).open('w') as out:
            p=subprocess.Popen(argv,cwd=d,env=env,stdout=out,stderr=subprocess.STDOUT)
            pid=p.pid;receipt=dict(pid=pid,command=argv)
            if sys.platform.startswith('linux'):
                receipt.update(start_ticks=Path('/proc',str(pid),'stat').read_text().split()[21],
                    comm=Path('/proc',str(pid),'comm').read_text().strip(),
                    argv=Path('/proc',str(pid),'cmdline').read_bytes().replace(b'\0',b' ').decode())
                if not receipt['comm'].startswith('NecTo'):
                    p.terminate();p.wait();raise RuntimeError('FoldX native process did not acquire NecTo comm')
            try:rc=p.wait(timeout=int(self.cfg.get('timeout_seconds',1800)))
            except subprocess.TimeoutExpired:p.kill();p.wait();raise RuntimeError('FoldX timeout; '+str(d/(tag+'.log')))
        receipt.update(exit_code=rc,wall_seconds=time.time()-started,log=file_pin(d/(tag+'.log')))
        (d/(tag+'.launch.json')).write_text(json.dumps(receipt,indent=2))
        if rc!=0:raise RuntimeError('FoldX failed; '+str(d/(tag+'.log')))
        return receipt

    @staticmethod
    def energy_table(path):
        import csv
        lines=Path(path).read_text().splitlines()
        at=next((i for i,l in enumerate(lines) if l.split('\t')[0]=='Pdb' and 'total energy' in l),None)
        if at is None:raise RuntimeError('FoldX total energy table unavailable: '+str(path))
        return list(csv.DictReader(lines[at:],delimiter='\t'))

    @staticmethod
    def residue_map(path):
        result={}
        rev={v:k for k,v in AA3.items()}
        for l in Path(path).read_text().splitlines():
            if l.startswith('ATOM') and l[12:16].strip()=='CA':
                k=(l[21],l[22:27].strip())
                if k in result:raise Unsupported('FoldX duplicate CA residue')
                if l[17:20].strip() not in rev:raise Unsupported('FoldX nonstandard residue')
                result[k]=rev[l[17:20].strip()]
        return result

    def score(self,row,s,changes,pdb,scratch):
        expected={(k[0],str(k[1])+k[2]):a for k,a in zip(s.residue_ids,s.sequence)}
        if self.residue_map(pdb)!=expected:raise Unsupported('FoldX CA residue mapping differs')
        shutil.copy2(pdb,scratch/'WT.pdb')
        self.forward_executed=True
        receipts=[self.native(['--command=RepairPDB','--pdb=WT.pdb','--temperature=298.15','--pH=7','--ionStrength=0.05'],scratch,'repair')]
        if self.residue_map(scratch/'WT_Repair.pdb')!=expected:raise Unsupported('FoldX repair changed sequence/mapping')
        eff=[(i,a) for i,a in changes if AA[a]!=s.sequence[i]]
        text=','.join(s.sequence[i]+s.residue_ids[i][0]+str(s.residue_ids[i][1])+s.residue_ids[i][2]+AA[a] for i,a in sorted(eff))
        (scratch/'individual_list.txt').write_text(text+';\n')
        receipts.append(self.native(['--command=BuildModel','--pdb=WT_Repair.pdb','--mutant-file=individual_list.txt',
            '--numberOfRuns=5','--temperature=298.15','--pH=7','--ionStrength=0.05','--out-pdb=true'],scratch,'build'))
        dif=self.energy_table(scratch/'Dif_WT_Repair.fxout')
        if len(dif)!=5:raise RuntimeError('FoldX expected five paired differences')
        mutant_expected=dict(expected)
        for i,a in eff:
            ch,n,ins=s.residue_ids[i];mutant_expected[ch,str(n)+ins]=AA[a]
        for rec in dif:
            if self.residue_map(scratch/rec['Pdb'])!=mutant_expected or self.residue_map(scratch/('WT_'+rec['Pdb']))!=expected:
                raise Unsupported('FoldX WT/MUT output sequence/mapping differs')
        if row['task']=='folding':
            values=[float(x['total energy']) for x in dif]
            if not all(map(math.isfinite,values)):raise RuntimeError('FoldX nonfinite differences')
            return -statistics.mean(values),dict(replicate_ddG_MUT_minus_WT=values,units='kcal/mol',receipts=receipts,**self.meta)
        scores={'WT':[],'MUT':[]}
        for rec in dif:
            for label,name in [('WT','WT_'+rec['Pdb']),('MUT',rec['Pdb'])]:
                d=scratch/('analyse_'+label+'_'+str(len(scores[label])));d.mkdir()
                shutil.copy2(scratch/name,d/'input.pdb')
                receipts.append(self.native(['--command=AnalyseComplex','--pdb=input.pdb',
                    '--analyseComplexChains='+''.join(row['left'])+','+''.join(row['right']),
                    '--temperature=298.15','--pH=7','--ionStrength=0.05'],d,'analyse'))
                files=list(d.glob('Interaction_*.fxout'))
                if len(files)!=1:raise RuntimeError('FoldX interaction file count differs')
                lines=files[0].read_text().splitlines();header=next(l.split('\t') for l in lines if 'Interaction Energy' in l)
                idx=header.index('Interaction Energy');vals=[]
                for line in lines:
                    bits=line.split('\t')
                    if len(bits)!=len(header) or bits==header:continue
                    try:vals.append(float(bits[idx]))
                    except ValueError:continue
                if len(vals)!=1 or not math.isfinite(vals[0]):raise RuntimeError('FoldX interaction energy nonunique/nonfinite')
                scores[label].append(vals[0])
        ddg=statistics.mean(scores['MUT'])-statistics.mean(scores['WT'])
        return -ddg,dict(replicate_interaction_energies=scores,ddg_binding_unfavorable=ddg,units='kcal/mol',receipts=receipts,**self.meta)


ENGINES={name:globals()[name] for name in ('StructureDCA','VenusREM','FoldX','FAMPNN','CarbonDesign')}
