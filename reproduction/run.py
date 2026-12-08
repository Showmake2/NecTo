"""NecTo manuscript Results 2–5: verify inputs and run numerical reanalysis."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import importlib
import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def process_identity():
    if sys.platform.startswith('linux'):
        import ctypes
        ctypes.CDLL(None).prctl(15,b'NecToReproduce',0,0,0)
    value={'pid':os.getpid(),'argv':sys.argv,'host':platform.node()}
    if Path('/proc/self/stat').is_file():
        value.update(start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
                     comm=Path('/proc/self/comm').read_text().strip(),
                     argv=[a.decode() for a in Path('/proc/self/cmdline').read_bytes().split(b'\0') if a])
    return value


def integrity():
    spec=importlib.util.spec_from_file_location('NecToDataIntegrity',ROOT/'data/manage.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    if not (ROOT/'release_manifest.json').is_file():
        return {'status':'unsealed','reason':'release_manifest.json has not been generated'}
    return module.verify(ROOT,groups=['software','paper-data','tmol-data'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--result',choices=['all','2','3','4','5'],default='all')
    ap.add_argument('--output',type=Path)
    ap.add_argument('--verify-only',action='store_true')
    ap.add_argument('--require-complete',action='store_true',help='Return nonzero if any requested paper panel remains unsupported')
    ap.add_argument('--fresh-contacts',type=Path,help='Result 4: new complete 16-step atom-forward arrays')
    ap.add_argument('--self-scores',type=Path,help='Result 3: new self-energy site output')
    ap.add_argument('--rsa',type=Path,help='Result 3: optional freshly computed RSA table')
    ap.add_argument('--allow-unsealed',action='store_true',help='Maintainer only: permit an unsealed working tree, recording unverified integrity. Never bypasses a failed seal.')
    args=ap.parse_args()
    seal=integrity()
    if args.verify_only:
        print(json.dumps(seal,indent=2));return 0 if seal['status']=='passed' else 2
    if seal['status']=='failed' or (seal['status']=='unsealed' and not args.allow_unsealed):
        if seal['status']=='unsealed':
            seal['action']='Use the supplied release manifest. Maintainer development runs may explicitly use --allow-unsealed.'
        print(json.dumps(seal,indent=2),file=sys.stderr);return 2
    output=(args.output or ROOT/'reproduction/output'/datetime.now(timezone.utc).strftime('NecTo-%Y%m%dT%H%M%S%fZ')).resolve()
    if output.exists() and any(output.iterdir()):raise FileExistsError('Choose a new output directory: '+str(output))
    if output.is_relative_to((ROOT/'data').resolve()) or output.is_relative_to((ROOT/'code').resolve()):raise ValueError('Outputs must be separate from frozen inputs and code')
    output.mkdir(parents=True,exist_ok=True)
    report={'schema':'NecTo-main-reanalysis-v1','execution':'frozen_output_reanalysis','model_forward':0,
            'python':sys.version,'process':process_identity(),'integrity':seal,'results':[],
            'allow_unsealed_requested':args.allow_unsealed,
            'started_utc':datetime.now(timezone.utc).isoformat()}
    report['dependencies']={}
    for name in ['numpy','pandas','matplotlib']:
        try:report['dependencies'][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:report['dependencies'][name]=None
    failed=False;incomplete=False
    for result in ([2,3,4,5] if args.result=='all' else [int(args.result)]):
        try:
            module=importlib.import_module(f'reproduction.results.result_{result:02d}')
            options={}
            if result==4 and args.fresh_contacts:options['fresh_raw']=args.fresh_contacts
            if result==3:
                if args.self_scores:options['self_scores']=args.self_scores
                if args.rsa:options['rsa_path']=args.rsa
            value=module.run(ROOT/'data',output/f'result_{result:02d}',**options)
            if result in (2,4):
                addon=importlib.import_module(f'reproduction.results.tmol_result_{result:02d}')
                tmol=addon.run(ROOT/'data',output/f'result_{result:02d}'/'tmol')
                value['tmol']=tmol
                value.setdefault('numerical_panel_coverage',[]).extend(
                    tmol.get('numerical_panel_coverage',tmol.get('numerical_panels',[])))
            incomplete|=not value.get('all_paper_panels_reproduced',False)
            report['results'].append({'result':result,'status':'calculations_passed','receipt':value})
        except Exception as exc:
            failed=True
            report['results'].append({'result':result,'status':'failed','error':repr(exc),'traceback':traceback.format_exc()})
        print(json.dumps({'result':result,'status':report['results'][-1]['status']}),flush=True)
        (output/'reproduction_receipt.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    report['status']='failed' if failed else 'incomplete' if incomplete and args.require_complete else 'calculations_passed'
    report['completed_utc']=datetime.now(timezone.utc).isoformat()
    (output/'reproduction_receipt.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    lines=['# NecTo reproduction receipt','',f"Status: {report['status']}",'',
           'Execution: numerical reanalysis of supplied predictions.','',
           '| Result | Execution | Coverage |','|---|---|---|']
    for r in report['results']:
        v=r.get('receipt',{});coverage=', '.join(v.get('numerical_panel_coverage',[])) or r.get('error',v.get('execution','see result receipt'))
        lines.append(f"| {r['result']} | {r['status']} | {coverage} |")
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'status':report['status'],'output':str(output)},ensure_ascii=False))
    return 1 if failed else 2 if incomplete and args.require_complete else 0


if __name__=='__main__':
    sys.exit(main())
