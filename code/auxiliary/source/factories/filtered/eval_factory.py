"""Strict factory for new excluded-data BB checkpoints, same scientific model."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bb_excluded_factory as f


def load_checkpoint(checkpoint_path,*,device,config):
    reference=config['formal_training_config'];cfg,original=f.load_config(f.pin(reference),reference['sha256'])
    configured=f.configure(cfg,original)
    import torch
    value=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    step=value['step']
    f.need(value['schema']=='NecTo_R2_formal_atom_checkpoint_v1' and value['variant']==f.VARIANT
           and value['seed']==42 and type(step) is int and 0<=step<=f.END and step%f.INTERVAL==0,
           'Not a real excluded-data BB10k checkpoint')
    f.need(Path(checkpoint_path).resolve()==Path(cfg['run_dir'])/'checkpoints'/f'step{step:06d}.pt'
           and value['training_config']==reference,'Checkpoint new-run/config path differs')
    f.need(value['identity']==f.identity(cfg,reference['sha256'],original,configured,2),'New training data/identity differs')
    model,base,spec,_=f.build_model(cfg,configured,device)
    f.need(value['base_config']==base,'Numerical base model configuration changed')
    f.compare_model_spec(cfg,value['model_spec'],spec,configured[1])
    model.load_state_dict(value['model'],strict=True);model.eval()
    f.need(all(not t.is_floating_point() or bool(torch.isfinite(t).all()) for t in model.state_dict().values()),'Nonfinite checkpoint')
    return model,value
