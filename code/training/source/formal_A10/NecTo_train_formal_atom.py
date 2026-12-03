#!/usr/bin/env python3
"""Authorized fresh direct-atom100k training; async formal PPI every10k."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
from contextlib import contextmanager
sys.dont_write_bytecode=True
import factory as formal


def conditional_optimizer_check(model,optimizer,step):
    """Do not impose R1 all-active/global Adam counter assumptions on R2."""
    import torch
    for p,state in optimizer.state.items():
        formal.need('step' in state and 'exp_avg' in state and 'exp_avg_sq' in state,'Incomplete initialized AdamW state')
        counter=float(state['step']);formal.need(counter.is_integer() and 0<counter<=step,'Conditional AdamW counter outside observed update count')
        for key in ('exp_avg','exp_avg_sq'):
            formal.need(state[key].shape==p.shape and state[key].dtype==p.dtype and bool(torch.isfinite(state[key]).all()),'AdamW moment shape/dtype/finite mismatch')
    # Parameters without state are legitimate when the direct atom path was unused.


@contextmanager
def capture_full_K(model):
    """Return original tables unchanged; retain full K only for declared loss."""
    head=model.base.coupling_head;original=head.tables;sentinel=object();prior=head.__dict__.get('tables',sentinel);captured={}
    def tables(edge,index,slot,keep):
        value=original(edge,index,slot,keep)
        captured['numerator']=(value.square()*keep[...,None,None]).sum()
        captured['denominator']=int(keep.sum())*19**2
        return value
    head.tables=tables
    try:yield captured
    finally:
        if prior is sentinel:delattr(head,'tables')
        else:head.tables=prior


def update(model,opt,data,ids,kind,seed,step,contract,device,owning,native,scope):
    import torch
    import torch.nn.functional as F
    torch.cuda.synchronize(device);started=time.monotonic();torch.cuda.reset_peak_memory_stats(device)
    prepared,HH_denominator,mh,nh,groups=native.prepare(model,data,ids,kind,seed,step,contract,device,owning)
    all_counts=[]
    if scope=='all_generated_K':
        from pottsenergy.graph import reciprocal_slot,edge_mask
        from proteinpotts.upstream import load_upstream
        with torch.no_grad():
            for context,_,_,index,_ in prepared:
                keep=edge_mask(index,reciprocal_slot(index),context['valid'].float())
                keep=load_upstream().coupling_support(context['backbone'],index,keep,model.base.config.coupling_cutoff)
                all_counts.append(int(keep.sum())*19**2)
    denominator=sum(all_counts) if scope=='all_generated_K' else HH_denominator
    model.train();opt.zero_grad(set_to_none=True);torch.manual_seed(seed*1000000+step)
    lr=owning.learning_rate(step,contract)
    for group in opt.param_groups:group['lr']=lr
    nll_sum=reg_sum=0.;targets=correct=atoms=0
    for micro,(context,labels,n,index,count) in enumerate(prepared):
        if scope=='all_generated_K':
            with capture_full_K(model) as captured:output=model(context)
            numerator=captured['numerator'];formal.need(captured['denominator']==all_counts[micro],'Full generated-K denominator differs')
        else:output=model(context);numerator=output['reg_numerator']
        formal.need(torch.equal(output['E_idx'],index) and int(output['reg_denominator'])==count,'Prepared common graph/HH denominator changed')
        formal.need(all(bool(torch.isfinite(output[k]).all()) for k in ('self_energy','atom_energy','K_energy','reg_numerator')),'Nonfinite forward')
        logits=model.logits(output,labels);mask=output['targets']
        per_site=F.cross_entropy(logits.transpose(1,2),labels.clamp(0,19),reduction='none')
        nll=((per_site*mask).sum(-1)/mask.sum(-1)).mean()
        loss=native.whole_micro_loss(nll,numerator,n,denominator)
        formal.need(bool(torch.isfinite(loss)),'Nonfinite objective');loss.backward()
        nll_sum+=float(nll.detach())*n/16.;reg_sum+=float(numerator.detach())/denominator if denominator else 0.
        targets+=int(mask.sum());correct+=int(((logits.argmax(-1)==labels)&mask).sum());atoms+=len(output['atom_energy'])
    active=sum(p.grad is not None for p in model.parameters())
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),contract['optimizer']['gradient_clip_norm'],error_if_nonfinite=True)
    opt.step();torch.cuda.synchronize(device)
    return dict(step=step+1,input_ids=list(map(int,ids)),kind=kind,nll=nll_sum,reg=reg_sum,loss=nll_sum+1e-4*reg_sum,grad_norm=float(norm),lr=lr,
        targets=targets,correct=correct,atom_records=atoms,effective_structures=16,microbatches=len(prepared),regularizer_denominator=denominator,
        regularizer_scope=scope,actual_HH_denominator=HH_denominator,zero_HH_wholebatch=HH_denominator==0,zero_regularizer_denominator=denominator==0,target_sha256=mh,noise_sha256=nh,
        parameters_with_grad=active,parameters_grad_None=sum(1 for _ in model.parameters())-active,
        microbatch_records=[{k:g[k] for k in ('microbatch','input_ids','structures','draw_seed','noise_seed','target_counts','HH_denominator')} for g in groups],
        seconds_including_prepare_IO=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(device),peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        ranking_eligible=True)


def run(args):
    formal.need(formal.sha(args.config)==args.config_sha256,'Formal config SHA changed');cfg=formal.read(args.config)
    configured=formal.configure(cfg);source,owning,native,_,_=configured
    directory=Path(__file__).resolve().parent
    for name,pin in cfg['formal_source_sha256'].items():formal.need(formal.sha(directory/name)==pin,'Formal worker/factory source changed')
    import numpy as np
    import torch
    from validation.runtime import data_arguments,current_gpu_memory
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    runtime=owning.setup_runtime(args);resources=current_gpu_memory(cfg['minimum_free_mib'])
    out=Path(cfg['run_dir']).resolve();owner=Path(cfg['owner_code_root']).resolve()
    formal.need(out.is_absolute() and not out.is_relative_to(owner) and not out.is_relative_to(Path(cfg['model_directory']).resolve()),'Independent new run directory required')
    existed=out.exists();formal.need(not existed or args.resume,'Existing run requires explicit --resume');out.mkdir(parents=True,exist_ok=args.resume)
    lock=(out/'worker.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for name in ('recovery','checkpoints','evaluation_queue','history'): (out/name).mkdir(exist_ok=True)
    identity=formal.make_identity(cfg,args.config_sha256,source)
    if existed:formal.need(formal.read(out/'identity.json')==identity,'Existing run identity differs')
    else:owning.atomic_json(out/'identity.json',identity)
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    data=owning.Data(data_arguments(source));trace=None
    try:
        contract=formal.read(source['scientific_contract'])
        model,base,model_spec,initialization,_,_,_,import_proof=formal.build_fresh(cfg,args.device,atoms=data.atoms,configured=configured)
        opt_cfg=contract['optimizer'];optimizer=torch.optim.AdamW(model.parameters(),lr=owning.learning_rate(0,contract),betas=tuple(opt_cfg['betas']),eps=opt_cfg['eps'],weight_decay=opt_cfg['weight_decay'])
        names=[n for n,_ in model.named_parameters()];draws=np.load(source['draws'],mmap_mode='r');schedule=np.load(source['schedule'],mmap_mode='r')
        formal.need(draws.dtype==np.int64 and draws.shape==(2400000,) and schedule.dtype==np.int64 and schedule.shape==(2400000,3),'Shared original150k draw/schedule arrays required')
        stop=[False];signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True));signal.signal(signal.SIGINT,lambda *_:stop.__setitem__(0,True))
        step=0;generation=-1;latest=None;last_saved=-1;pointer=out/'recovery_pointer.json';trace_path=out/'training.jsonl'
        if args.resume:
            pointers=formal.read(pointer);latest=pointers['latest'];formal.need(formal.sha(latest['path'])==latest['sha256'],'Committed recovery SHA differs')
            value=torch.load(latest['path'],map_location='cpu',weights_only=False)
            formal.need(value['schema']==formal.RECOVERY_SCHEMA and value['identity']==identity and value['parameter_names']==names,'Conditional recovery identity/parameter order differs')
            step=value['step'];formal.need(value['draw_offset']==step*16 and 0<=step<=100000,'Recovery draw/step differs')
            model.load_state_dict(value['model'],strict=True);optimizer.load_state_dict(value['optimizer']);conditional_optimizer_check(model,optimizer,step)
            raw=trace_path.read_bytes();size=value['trace_bytes'];formal.need(len(raw)>=size and (size==0 or raw[size-1:size]==b'\n'),'Committed trace prefix missing/partial')
            if len(raw)>size:
                archive=out/'history'/('uncommitted_trace_'+str(time.time_ns())+'.jsonl');archive.write_bytes(raw[size:])
                with trace_path.open('r+b') as f:f.truncate(size);f.flush();os.fsync(f.fileno())
            for name,module in model.named_modules():module.training=value['training_modes'][name]
            owning.restore_rng(value['rng']);generation=value['generation'];last_saved=step
        else:
            owning.atomic_json(out/'initialization.json',initialization)
            owning.atomic_json(out/'launch.json',dict(runtime=runtime,GPU_before=resources,training_config=dict(path=str(args.config.resolve()),sha256=args.config_sha256),
                source_configuration=cfg['source_config'],model_spec=model_spec,base_config=base,model_import=import_proof,identity=identity))
        trace=trace_path.open('ab');last_save=time.monotonic()
        def save(permanent=False):
            nonlocal generation,latest,last_saved,last_save
            if last_saved==step and latest is not None:return latest
            trace.flush();os.fsync(trace.fileno());conditional_optimizer_check(model,optimizer,step);generation+=1
            path=out/'recovery'/(f'step{step:06d}.pt' if permanent else f'rolling{generation%2}.pt')
            value=dict(schema=formal.RECOVERY_SCHEMA,identity=identity,step=step,draw_offset=step*16,generation=generation,model=model.state_dict(),optimizer=optimizer.state_dict(),
                rng=owning.capture_rng(),trace_bytes=trace.tell(),parameter_names=names,training_modes={n:m.training for n,m in model.named_modules()},
                conditional_optimizer_policy='grad_None parameters may have no state; individual Adam counters are not global step')
            owning.atomic_torch(path,value);prior=latest;latest=dict(path=str(path),sha256=formal.sha(path),step=step,generation=generation)
            owning.atomic_json(pointer,dict(schema='NecTo_formal_atom_recovery_pointer_v1',latest=latest,generations=[x for x in (prior,latest) if x is not None]))
            last_saved=step;last_save=time.monotonic();return latest
        def checkpoint_and_queue(enqueue=True):
            save(permanent=True);path=out/'checkpoints'/f'step{step:06d}.pt'
            payload=dict(schema=formal.CHECKPOINT_SCHEMA,step=step,variant=cfg['variant'],seed=cfg['seed'],model=model.state_dict(),base_config=base,identity=identity,model_spec=model_spec,
                training_config=dict(path=str(args.config.resolve()),sha256=args.config_sha256))
            if path.exists():
                old=torch.load(path,map_location='cpu',weights_only=False)
                formal.need(old['identity']==identity and old['step']==step and owning.state_digest(old['model'])==owning.state_digest(model.state_dict()),'Existing formal checkpoint differs')
            else:owning.atomic_torch(path,payload)
            if not enqueue:return
            request=dict(schema='NecTo_R2_formal_atom_evaluation_request_v1',protocol='NecTo_R2_formal_atom_PPI_v1',step=step,variant=cfg['variant'],seed=cfg['seed'],identity=identity,
                checkpoint=str(path),checkpoint_sha256=formal.sha(path),ranking_eligible=True,mode='formal',backend='r2',run_dir=str(out),
                training_config=payload['training_config'],required_evaluation='PPI_SPCC_NDCG_full_quantitative',wait_for_metrics=False)
            qp=out/'evaluation_queue'/f'step{step:06d}.json'
            if qp.exists():formal.need(formal.read(qp)==request,'Existing evaluation request differs')
            else:owning.atomic_json(qp,request)
        if not args.resume:save(permanent=True)
        if step%10000==0:checkpoint_and_queue(enqueue=step>0)
        first_step=step
        while step<100000 and not stop[0] and (args.stop_after_updates is None or step-first_step<args.stop_after_updates):
            task=int(schedule[step*16,0]);formal.need(0<=task<len(owning.KINDS),'Invalid shared task schedule')
            ids=draws[step*16:(step+1)*16].tolist()
            result=update(model,optimizer,data,ids,owning.KINDS[task],cfg['seed'],step,contract,args.device,owning,native,cfg['regularizer']['scope'])
            step+=1;trace.write((json.dumps(result,separators=(',',':'),allow_nan=False)+'\n').encode())
            print(json.dumps({k:result[k] for k in ('step','kind','nll','reg','loss','grad_norm','lr','seconds_including_prepare_IO')}),flush=True)
            if step%10==0:trace.flush()
            if step%10000==0:checkpoint_and_queue()
            elif time.monotonic()-last_save>=1800 or stop[0]:save()
            if step%10==0 or step==1:owning.atomic_json(out/'state.json',dict(step=step,draw_offset=step*16,stage='training_async_PPI',ranking_eligible=True,eval_pending=True))
        save(permanent=step%10000==0)
        done=step==100000
        owning.atomic_json(out/'completion.json',dict(schema='NecTo_formal_atom_training_completion_v1',state='train_done_eval_pending' if done else 'stopped_recoverable',
            step=step,training_complete=done,eval_pending=True,all_scientific_evaluation_complete=False,identity=identity,latest_recovery=latest))
        owning.atomic_json(out/'state.json',dict(step=step,draw_offset=step*16,stage='train_done_eval_pending' if done else 'stopped_recoverable',ranking_eligible=True,eval_pending=True))
        return 0
    finally:
        if trace is not None:trace.close()
        data.close();lock.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ('config','identity-receipt'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--config-sha256',required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--resume',action='store_true')
    p.add_argument('--stop-after-updates',type=int)
    args=p.parse_args();formal.need(args.stop_after_updates is None or args.stop_after_updates>0,'Positive finite startup smoke limit required')
    raise SystemExit(run(args))
