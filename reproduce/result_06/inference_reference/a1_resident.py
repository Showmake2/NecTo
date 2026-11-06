"""Pinned merged A1-150k loader. No real-input preparation before timing."""
from request_helpers import *
import os,inspect,importlib
from types import SimpleNamespace
P=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
CP=Path(os.environ.get('NECTO_CHECKPOINT',str(P/'weights/necto.pt')))
DIGEST='459726958d73ef27e472ae8046c1d94c9e03d4095d21376b1eac9d23fb282434'

def load_resident(args):
    start=time.perf_counter()
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
    sys.dont_write_bytecode=True
    os.environ['PROTEINPOTTS_POTTSENERGY_ROOT']=str(P)
    sys.path[:0]=[str(HERE),str(P/'src')]
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_device(args.device);torch.cuda.set_per_process_memory_fraction(.20,args.device)
    assert sha(CP)==DIGEST
    ck=torch.load(CP,map_location='cpu',weights_only=False)
    assert ck['step']==150000 and ck['identity']['version']=='A1_seed42'
    from proteinpotts import data,features
    from proteinpotts.upstream import load_upstream
    arch=load_upstream()
    for module_,expected in [(data,'367770c8fd07d20f90c081f812e7deeda7880024e6cd74277a6eaf852f5107cf'),(features,'37deb37fb1517ee850a33d9a231e70b66b5a434d62eb02baf9957bcdc26dfe3c'),(arch,'ca5896a573c8f55dbefe92503aaea37548c2d0952d6735fa8668493df2802ee6')]:
        assert sha(module_.__file__)==expected,(module_.__file__,sha(module_.__file__))
    from a1_native_model import PreparedContextPotts
    from necto.identity import VENDORED_MPNN
    cfg=dict(ck['base_config'],grad_checkpoint=False,augment_eps=0.,source_dir=str(VENDORED_MPNN))
    model=PreparedContextPotts(arch.PottsEnergyConfig(**cfg),ck['mode'],ck['atom_width'],couplings_enabled=True)
    model.load_state_dict(ck['model'],strict=True);model.to(args.device).eval()
    assert sum(p.numel() for p in model.parameters())==8150790
    state=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        tensor=tensor.detach().cpu().contiguous()
        state.update(encode(dict(name=name,dtype=str(tensor.dtype),shape=list(tensor.shape))))
        state.update(tensor.numpy().tobytes())
    identity=dict(inference_checkpoint_sha256=DIGEST,source_checkpoint_sha256=DIGEST,checkpoint=str(CP),version='A1_seed42',step=150000,parameters=8150790,base_config=cfg)
    engine=SimpleNamespace(model=model,device=args.device,identity=identity)
    b=module('necto_a1_benchmark',HERE/'benchmark.py')
    dependencies={str(HERE/'a1_native_model.py'):source_ref(HERE/'a1_native_model.py')}
    for name in ['proteinpotts.data','proteinpotts.features','proteinpotts.atoms','proteinpotts.upstream','legacy_score_api','pottsenergy.arch','pottsenergy.gauge','pottsenergy.graph','protein_mpnn_utils']:
        m=importlib.import_module(name);ref=source_ref(m.__file__);dependencies[ref['path']]=ref
    for f in [b.build_item,b.parse_pdb,b.Evaluator]:
        path=inspect.getsourcefile(f);dependencies[path]=source_ref(path)
    torch.cuda.synchronize(args.device)
    receipt=dict(model_load_hash_seconds_excluded=time.perf_counter()-start,model_identity=identity,
       loaded_model_state_tensor_sha256=state.hexdigest(),model_parameter_count=8150790,
       model_ready=True,model_dtype='float32',readout_dtype='float64',tf32=False,device=args.device,
       CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),torch=str(torch.__version__),
       cuda_runtime=torch.version.cuda,python=sys.executable,runtime_dependency_sources=list(dependencies.values()),
       request_forward_calls_before_clock=0,request_table_cache_before_clock='empty',request_warmup_performed=False)
    return b,None,engine,arch.site_descriptors,receipt
