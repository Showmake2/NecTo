"""Private metadata facade around unchanged original BB two-rank run/update."""
import argparse
import ast
import json
import os
from pathlib import Path
import sys
from types import FunctionType
import bb_excluded_factory as f


def write_new(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())


def copy_function(fn,namespace):
    result=FunctionType(fn.__code__,namespace,fn.__name__,fn.__defaults__,fn.__closure__)
    result.__kwdefaults__=fn.__kwdefaults__;return result


def install_proxy(cfg,args):
    source=f.pin(cfg['runtime_sources']['installer'])
    function=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='install_proxy']
    f.need(len(function)==1,'Original proxy installer function absent')
    namespace=dict(Path=Path,sys=sys,need=f.need,imported=f.imported,ref=f.ref,write_new=write_new)
    exec(compile(ast.Module(body=function,type_ignores=[]),str(source),'exec'),namespace)
    namespace['install_proxy'](f,cfg['runtime_sources']['proxy'],
        (Path(cfg['model_directory'])/'proxy_bmm.py').resolve(),args.output_dir,args.rank,
        dict(path=str(args.config.resolve()),sha256=args.config_sha256))


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ('config','identity-receipt','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('config-sha256','rendezvous'):p.add_argument('--'+name,required=True)
    p.add_argument('--rank',type=int,required=True);p.add_argument('--world',type=int,choices=[2],required=True)
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    a.device='cuda:0';a.stop_after_updates=None;a.benchmark_steps=None
    cfg,_=f.load_config(a.config,a.config_sha256)
    path=f.pin(cfg['runtime_sources']['original_rank']);sys.path.insert(0,str(path.parent))
    original=f.imported(cfg['runtime_sources']['original_rank'],'NecToExcludedOriginalRank')
    install_proxy(cfg,a)
    namespace=original.run.__globals__ | {'f':f}
    namespace['build_follower']=copy_function(original.build_follower,original.build_follower.__globals__|{'f':f})
    # Same code objects, loop, mask/noise, gradient reductions and save logic.
    return copy_function(original.run,namespace)(a)


if __name__=='__main__':main()
