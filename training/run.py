#!/usr/bin/env python3
"""Portable main-A1 training entry. Production requires frozen pack/config assets."""
import argparse,hashlib,json,os,random,signal,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from protocol import KINDS,learning_rate,stage,validate_settings

def digest_json(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def atomic_json(path,value):
    temporary=path.with_suffix(path.suffix+'.pending')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');temporary.replace(path)

def build(base_config,device,source_dir=None):
    import torch
    from pottsenergy.arch import PottsEnergyConfig
    import pottsenergy.arch as arch
    from necto.model import PreparedContextPotts
    config=dict(base_config)
    # A filesystem relocation is engineering configuration, never a model change.
    config['source_dir']=source_dir or ''
    cfg=PottsEnergyConfig.from_dict(config)
    random.seed(42);torch.manual_seed(42)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(42)
    return PreparedContextPotts(cfg,'sidechain',32,couplings_enabled=True).to(device),arch

def smoke(source_dir=None):
    """Synthetic CPU forward/backward + optimizer/RNG recovery; no scientific run."""
    import io,numpy as np,torch
    from types import SimpleNamespace
    from necto.training import normalize,ALPHABET,update,capture,restore,state_digest
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    cfg=dict(hidden_dim=32,n_layers=1,k_neighbors=8,augment_eps=0.,dropout=.1,grad_checkpoint=False,rank=12,d_aa=32)
    device=torch.device('cpu');model,arch=build(cfg,device,source_dir)
    sequence='ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQ'
    xyz=torch.arange(len(sequence)*14*3).reshape(len(sequence),14,3).float()/40
    p=normalize(dict(seq=sequence,xyz=xyz,mask=torch.ones(len(sequence),14,dtype=torch.bool)))
    item=dict(X=p['xyz'][:,:4],X14=p['xyz'],S=torch.tensor([ALPHABET.index(a) for a in sequence]),atom_mask=p['mask'],mask=p['mask'][:,:4].all(-1),
              residue_idx=p['residue_idx'],chain_idx=p['chain_idx'],chain_breaks=p['chain_breaks'],chain_id='synthetic',source_sha256='fixture',source='fixture',group_id='fixture')
    class Fixture:
        members={0:SimpleNamespace(residue_count=len(sequence))}
        def load(self,index):return item
    data=Fixture();opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01,betas=(.9,.999),eps=1e-8)
    update(model,arch,opt,data,[0]*16,'pair',0,device,learning_rate(0),amp=False)
    buffer=io.BytesIO();torch.save(capture(model,opt,1,{'fixture':True}),buffer);buffer.seek(0)
    checkpoint=torch.load(buffer,map_location='cpu',weights_only=False)
    update(model,arch,opt,data,[0]*16,'block',1,device,learning_rate(1),amp=False)
    expected=state_digest(capture(model,opt,2,{'fixture':True}))
    restore(checkpoint,model,opt)
    update(model,arch,opt,data,[0]*16,'block',1,device,learning_rate(1),amp=False)
    actual=state_digest(capture(model,opt,2,{'fixture':True}))
    if expected!=actual:raise AssertionError('CPU optimizer/RNG replay differs')
    print(json.dumps(dict(status='passed',kind='synthetic_CPU_engineering_smoke',optimizer_RNG_replay_bitwise_equal=True,main_model_training=False)))

def run(args):
    import numpy as np,torch
    import importlib
    from necto.training import PackedDataset,file_sha256,update,capture,restore
    config_path=Path(args.config).resolve();cfg=json.loads(config_path.read_text(encoding='utf-8'));validate_settings(cfg)
    if not args.device.startswith('cuda'):raise ValueError('Production historical BF16 training requires CUDA; use --smoke for CPU engineering check')
    if cfg.get('precision')!='bf16':raise ValueError('Historical main training precision is BF16')
    if not isinstance(cfg.get('base_config'),dict):raise ValueError('Supply the exact exported base_config')
    device=torch.device(args.device);torch.cuda.set_device(device);torch.set_num_threads(args.cpu_threads)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    root=Path(args.data).resolve();sealed={}
    for name in ['index.sqlite','inputs.pack','draws_A1.npy','schedule.npy']:
        expected=cfg['data_files'].get(name)
        if isinstance(expected,dict):expected=expected.get('sha256')
        if not expected:raise ValueError('Missing data SHA seal: '+name)
        actual=file_sha256(root/name)
        if actual!=expected:raise ValueError('Data SHA mismatch: '+name)
        sealed[name]=actual
    draw=np.load(root/'draws_A1.npy',mmap_mode='r');schedule=np.load(root/'schedule.npy',mmap_mode='r')
    if len(draw)!=2400000 or schedule.shape!=(2400000,3):raise ValueError('Expected complete150k x16 immutable schedule/draw prefix')
    if not np.all(schedule[:,0].reshape(-1,16)==schedule[:,0].reshape(-1,16)[:,:1]):raise ValueError('Mixed mask modes within an update')
    if not np.isin(schedule[:,0],range(4)).all():raise ValueError('Unknown mask mode')
    data=PackedDataset(root);model,arch=build(cfg['base_config'],device,args.proteinmpnn_source)
    if sum(p.numel() for p in model.parameters())!=cfg['parameter_count']:raise ValueError('Parameter count mismatch')
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01,betas=(.9,.999),eps=1e-8)
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    # Exclusive creation is portable and prevents concurrent writers; never auto-remove a stale lock.
    lock=out/'training.lock';handle=lock.open('x');handle.write(str(os.getpid()));handle.flush()
    trace=out/'training.jsonl';step=0
    dependencies={name:file_sha256(Path(importlib.import_module(name).__file__)) for name in
                  ['necto.training','necto.model','proteinpotts.data','proteinpotts.features','pottsenergy.arch','pottsenergy.graph','pottsenergy.gauge','pottsenergy.core']}
    identity=dict(schema='necto_portable_A1_training_v1',config_sha256=file_sha256(config_path),data_sha256=sealed,seed=42,
                  source_sha256=file_sha256(Path(__file__)),dependency_sha256=dependencies,torch_version=str(torch.__version__),cuda_runtime=torch.version.cuda,
                  main_graph='historical_training',stage_policy='100k cosine, endpoint LR thereafter')
    try:
        if args.resume:
            path=Path(args.resume).resolve()
            if not args.resume_sha256 or file_sha256(path)!=args.resume_sha256:raise ValueError('Recovery SHA required and must match')
            checkpoint=torch.load(path,map_location='cpu',weights_only=False)
            current_identity=checkpoint.get('identity',{})
            if all(current_identity.get(k)==v for k,v in identity.items()):
                identity=current_identity
            else:
                if digest_json(checkpoint.get('identity'))!=cfg.get('legacy_identity_sha256'):
                    raise ValueError('Recovery identity differs; exact legacy identity seal is required to import historical recovery')
                identity['legacy_parent_checkpoint_sha256']=args.resume_sha256
                identity['legacy_parent_identity']=checkpoint['identity']
            restore(checkpoint,model,optimizer);step=int(checkpoint['step'])
            if trace.exists():
                if trace.stat().st_size<checkpoint['trace_bytes']:raise ValueError('Training trace shorter than committed recovery')
                with trace.open('r+b') as f:f.truncate(checkpoint['trace_bytes'])
            elif checkpoint['trace_bytes']:
                raise ValueError('Import the exact committed training.jsonl alongside recovery; trace missing')
        else:
            if (out/'checkpoint_pointer.json').exists():raise ValueError('Existing run requires explicit --resume; checkpoints are not overwritten from scratch')
            if trace.exists() and trace.stat().st_size:raise ValueError('Existing trace requires explicit recovery')
            initial=cfg.get('initial_checkpoint');expected=cfg.get('initial_checkpoint_sha256')
            if not initial or not expected:raise ValueError('Original initialization checkpoint and SHA required')
            initial=(config_path.parent/initial).resolve()
            if file_sha256(initial)!=expected:raise ValueError('Initialization SHA mismatch')
            initial_payload=torch.load(initial,map_location='cpu',weights_only=False)
            saved_base=initial_payload.get('base_config')
            if saved_base is not None:
                clean=lambda x:{k:v for k,v in x.items() if k!='source_dir'}
                if clean(saved_base)!=clean(cfg['base_config']):raise ValueError('Initial checkpoint architecture config differs')
            model.load_state_dict(initial_payload['model'],strict=True)
        identity_path=out/'identity.json'
        if identity_path.exists() and json.loads(identity_path.read_text())!=identity:raise ValueError('Output identity differs')
        atomic_json(identity_path,identity);stopped=[False]
        signal.signal(signal.SIGTERM,lambda *_:stopped.__setitem__(0,True));signal.signal(signal.SIGINT,lambda *_:stopped.__setitem__(0,True))
        stop_step=args.stop_step or 150000
        if not step<=stop_step<=150000:raise ValueError('Invalid stop step')
        pointer=out/'checkpoint_pointer.json'
        generations=json.loads(pointer.read_text()).get('generations',[]) if pointer.exists() else []
        def save():
            nonlocal generations
            path=out/f'recovery_{step:06d}.pt';tmp=path.with_suffix('.pending')
            torch.save(capture(model,optimizer,step,identity,trace.stat().st_size if trace.exists() else 0),tmp);tmp.replace(path)
            old=[g for g in generations if g['file']!=path.name]
            generations=(old+[dict(file=path.name,step=step,sha256=file_sha256(path),bytes=path.stat().st_size)])[-2:]
            atomic_json(pointer,dict(generations=generations))
            for g in old:
                if g not in generations:
                    # Pointer-generated simple names only; never remove an imported checkpoint.
                    name=g['file']
                    if Path(name).name==name and name.startswith('recovery_') and name.endswith('.pt'):
                        (out/name).unlink(missing_ok=True)
            return path
        last=time.monotonic()
        while step<stop_step:
            ids=draw[step*16:(step+1)*16].tolist();kind=KINDS[int(schedule[step*16,0])]
            metrics=update(model,arch,optimizer,data,ids,kind,step,device,learning_rate(step))
            record=dict(step=step+1,stage=stage(step),input_ids=ids,kind=kind,draw_offset=(step+1)*16,**metrics)
            with trace.open('a',encoding='utf-8') as f:f.write(json.dumps(record,allow_nan=False)+'\n');f.flush()
            step+=1
            if step%5000==0:
                path=out/f'step{step:06d}.pt'
                if path.exists():raise FileExistsError(path)
                torch.save(dict(model=model.state_dict(),identity=identity,base_config=cfg['base_config'],step=step,mode='sidechain',atom_width=32),path)
            if step%500==0 or time.monotonic()-last>=300 or stopped[0]:save();last=time.monotonic()
            if step%25==0:print(json.dumps(dict(step=step,nll=metrics['nll'],lr=metrics['lr'])),flush=True)
            if stopped[0]:break
        final=save();atomic_json(out/'completion.json',dict(step=step,target_step=150000,completed=step==150000,recovery=final.name))
    finally:
        data.close();handle.close();lock.unlink()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config');parser.add_argument('--data');parser.add_argument('--output');parser.add_argument('--resume');parser.add_argument('--resume-sha256')
    parser.add_argument('--device',default='cuda:0');parser.add_argument('--cpu-threads',type=int,default=2);parser.add_argument('--proteinmpnn-source')
    parser.add_argument('--stop-step',type=int);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    if args.smoke:smoke(args.proteinmpnn_source)
    elif not all([args.config,args.data,args.output]):parser.error('--config, --data and --output required')
    else:run(args)
