"""Separately registered own-model checkpoints; main Engine defaults stay frozen."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
INVENTORY_SHA256="75e97cdbf7f1e0ec9895a1f330d32e05bd114f42cc9cf13733b406f1018a31bc"

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def inventory():
    path=HERE/"checkpoint_inventory.json"
    if sha(path)!=INVENTORY_SHA256:raise ValueError("Own-model checkpoint inventory differs")
    return json.loads(path.read_text())

def load_engine(model,step=150000,device="cpu",data_root=None):
    """Load a frozen auxiliary model as an Engine-compatible inference object.

    Shared encoder/model code and monomer graph initialization come from the
    main release. Every trained tensor is then replaced strictly from this
    arm's authenticated checkpoint; no main-model trained tensor is retained.
    """
    sys.path.insert(0,str(ROOT/"code/src"))
    import torch
    from necto.api import Engine
    from proteinpotts import atoms
    registered=inventory()["models"]
    if model not in registered:raise ValueError("Choose filtered, node, or none")
    entry=registered[model]
    rows=[c for c in entry["checkpoints"] if c["step"]==step]
    if len(rows)!=1:raise ValueError("Checkpoint step is not registered")
    info=rows[0];data=Path(data_root or ROOT/"data").resolve();path=data/info["path"]
    if not path.is_file():raise FileNotFoundError("Auxiliary checkpoint absent. Extract NecTo-own-auxiliary-models.tar: "+str(path))
    if sha(path)!=info["sha256"]:raise ValueError("Auxiliary checkpoint hash differs")
    cfg_path=HERE/"configs"/(model+".json")
    if sha(cfg_path)!=entry["config"]["sha256"]:raise ValueError("Frozen auxiliary configuration differs")
    cfg=json.loads(cfg_path.read_text())
    payload=torch.load(path,map_location="cpu",weights_only=False)
    if (payload["step"],payload["seed"],payload["variant"])!=(step,42,entry["variant"]):
        raise ValueError("Auxiliary checkpoint identity differs")
    if payload["training_config"]["sha256"]!=entry["config"]["sha256"]:
        raise ValueError("Auxiliary training configuration binding differs")
    engine=Engine(device="cpu")
    if model in ("node","none"):
        directory=HERE/"source/site_ablation"
        for name,expected in cfg["model_source_pins"].items():
            if sha(directory/name)!=expected:raise ValueError("Frozen site-ablation architecture differs: "+name)
        package="NecToAuxiliarySiteEnergy"
        if package not in sys.modules:
            spec=importlib.util.spec_from_file_location(package,directory/"__init__.py",submodule_search_locations=[str(directory)])
            module=importlib.util.module_from_spec(spec);sys.modules[package]=module;spec.loader.exec_module(module)
        name=package+".model"
        if name not in sys.modules:
            spec=importlib.util.spec_from_file_location(name,directory/"model.py")
            module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
        original=engine.model
        parent=SimpleNamespace(variant="H20",base=original.base,context_features=original.context_features,
                               self_net=original.self_net,mode=original.mode)
        architecture=sys.modules[name].H30AtomBBModel
        converted=architecture(parent,atoms.element_table()[:,4:],
            frozen_directions=original._frozen_directions,seed=42)
        converted.necto_site_energy_kind=model
        del converted.self_net
        if model=="node":converted.node_site_energy_head=torch.nn.Linear(320,20)
        engine.model=converted
    engine.model.load_state_dict(payload["model"],strict=True)
    if not all(not x.is_floating_point() or bool(x.isfinite().all()) for x in engine.model.state_dict().values()):
        raise ValueError("Auxiliary checkpoint has nonfinite parameters")
    engine.model=engine.model.float().eval().to(device);engine.device=device;engine._table_cache=None
    if str(device).startswith("cuda"):
        from necto.process import verify_gpu_process_name
        gpu_rows=verify_gpu_process_name()
    else:gpu_rows=None
    engine.identity.update(model_id=f"NecTo_{model}_seed42_step{step:06d}",variant=entry["variant"],
        checkpoint=str(path),checkpoint_sha256=info["sha256"],inference_checkpoint_sha256=info["sha256"],
        step=step,device=device,parameters=sum(p.numel() for p in engine.model.parameters()),
        auxiliary_model=model,training_config_sha256=entry["config"]["sha256"])
    if gpu_rows:engine.identity["gpu_process_rows"]=gpu_rows
    return engine
