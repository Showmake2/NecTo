"""One CSV -> isolated real model runners -> prediction columns joined by immutable row ID."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import uuid

from common_input import canonical, digest, prepare_row, read_csv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FOLDING = ['PottsMPNN','VenusREM','ESM-IF1','Pythia','ProSST-4096','StructureDCA','ProteinMPNN','FoldX','MIF','COORDinator','SaProt','ESM-2','ESM-1v']
BINDING = ['FoldX','PottsMPNN','FAMPNN','ProteinMPNN','ESM-IF1','COORDinator','Caliby','ESM-2','ESM-1v','SaProt','CarbonDesign','ProSST-4096','MIF']
METHODS = ['NecTo'] + list(dict.fromkeys(FOLDING+BINDING))
FAMILIES = {'necto':['NecTo'], 'structural':['ProteinMPNN','PottsMPNN','COORDinator','Caliby'],
    'sequence':['ESM-2','ESM-1v','ESM-IF1','SaProt','ProSST-4096','MIF','Pythia'],
    'special':['VenusREM','StructureDCA','FoldX','FAMPNN','CarbonDesign']}
SUCCESS = {'scored','noop'}
STATUSES = SUCCESS | {'unsupported','missing_asset','error','invalid_input','not_applicable'}


def runner_path(method):
    return HERE/'adapters'/next(k for k,v in FAMILIES.items() if method in v)/'run.py'


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name+'.pending')
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(pending, path)


def write_jsonl(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name+'.pending')
    with pending.open('w', encoding='utf-8') as stream:
        for row in rows: stream.write(canonical(row)+'\n')
    os.replace(pending, path)


def failure(request, method, status, reason):
    return dict(id=request['id'],method=method,status=status,score=None,reason=reason,
        input_sha256=request.get('input_sha256'),model_forward=False,protocol_id=None)


def compact_prediction(value):
    """CSV/receipt index only; full provenance remains in the per-method JSONL."""
    return dict(score=value['score'],status=sys.intern(value['status']),
        reason=value.get('reason') or '',model_forward=value['model_forward'])


def validate_predictions(path, requests, method, *, compact=False, copy_to=None):
    """Validate one record at a time, optionally retaining only a compact index.

    copy_to atomically preserves the complete original records after validation,
    appending explicit errors for omitted IDs. Repeated weight/source metadata
    never needs to reside in the parent process's cross-method score index.
    """
    expected = {v['id']:v for v in requests}; result = {}
    pending = writer = None
    if copy_to is not None:
        target = Path(copy_to)
        if target.resolve() == Path(path).resolve(): raise ValueError('Validation copy must differ from source')
        target.parent.mkdir(parents=True,exist_ok=True)
        pending = target.with_name(target.name+'.'+uuid.uuid4().hex+'.pending')
        writer = pending.open('w',encoding='utf-8',newline='')
    try:
        with Path(path).open(encoding='utf-8',newline='') as stream:
            for line in stream:
                value = json.loads(line)
                if not isinstance(value,dict): raise ValueError('Runner records must be JSON objects')
                identity = value.get('id')
                if not isinstance(identity,str) or identity not in expected or identity in result:
                    raise ValueError('Runner returned unknown or duplicate id: '+str(identity))
                if value.get('method') != method: raise ValueError('Runner method identity differs')
                if value.get('input_sha256') != expected[identity]['input_sha256']:
                    raise ValueError('Runner input SHA256 differs: '+identity)
                status = value.get('status')
                if not isinstance(status,str) or status not in STATUSES: raise ValueError('Unknown prediction status: '+str(status))
                if status == 'not_applicable': raise ValueError('Only the parent roster may assign not_applicable')
                if not isinstance(value.get('model_forward'), bool): raise ValueError('model_forward must be explicit boolean')
                reason = value.get('reason')
                if reason is not None and not isinstance(reason,str): raise ValueError('Prediction reason must be a string or null')
                score = value.get('score')
                if status in SUCCESS:
                    if isinstance(score,bool) or not isinstance(score,(int,float)) or not math.isfinite(score):
                        raise ValueError('Successful prediction requires finite numeric score')
                    if not value.get('protocol_id'): raise ValueError('Successful prediction requires protocol_id')
                    if status == 'noop' and score != 0.: raise ValueError('A no-op effect must be exactly zero')
                    if status == 'scored' and not value['model_forward']:
                        meta = value.get('metadata',{})
                        calls = meta.get('native_forward_calls_in_session',0) if isinstance(meta,dict) else 0
                        if not (isinstance(meta,dict) and meta.get('frozen_table_reused') is True
                                and not isinstance(calls,bool) and isinstance(calls,(int,float)) and math.isfinite(calls) and calls>0):
                            raise ValueError('scored without new forward requires provenance of an in-session learned table')
                elif score is not None: raise ValueError('Unsuccessful prediction must have null score')
                if status not in SUCCESS and not reason: raise ValueError('Failure requires reason')
                # Reuse the canonical input ID string across method indexes.
                identity = expected[identity]['id']
                result[identity] = compact_prediction(value) if compact else value
                if writer is not None:
                    writer.write(line)
                    if not line.endswith('\n'): writer.write('\n')
        for identity, request in expected.items():
            if identity not in result:
                value = failure(request,method,'error','Runner omitted this id')
                result[identity] = compact_prediction(value) if compact else value
                if writer is not None: writer.write(canonical(value)+'\n')
        if writer is not None:
            writer.close()
            os.replace(pending,target)
        return result
    finally:
        if writer is not None: writer.close()
        if pending is not None and pending.exists(): pending.unlink()


def merge_csv(path, fields, rows, methods, predictions):
    added = [column for m in methods for column in (m,m+'__status',m+'__reason')]
    if set(fields) & set(added): raise ValueError('Prediction columns already exist in input CSV; use a fresh input')
    pending = Path(path).with_name(Path(path).name+'.pending')
    with pending.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields+added)
        writer.writeheader()
        for row in rows:
            value = dict(row)
            for method in methods:
                pred = predictions[method][row['id']]
                value[method] = pred['score'] if pred['status'] in SUCCESS else ''
                value[method+'__status'] = pred['status']
                value[method+'__reason'] = pred.get('reason','')
            writer.writerow(value)
    os.replace(pending,path)


def prepare(source):
    fields, rows = read_csv(source)
    requests = []; invalid = {}; cache = {}
    for row in rows:
        try: requests.append(prepare_row(row,source.parent,cache))
        except (ValueError, KeyError, OSError) as exc: invalid[row['id']] = str(exc)
    return fields,rows,requests,invalid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['plan','run'])
    parser.add_argument('--input',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path,help='New run directory; predictions.csv is written inside')
    parser.add_argument('--methods',default='all',help='Comma-separated canonical names, or all')
    parser.add_argument('--config',type=Path,help='Methods with independent python executables and asset paths')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--resume',action='store_true',help='Require the exact same CSV, inputs, config and runner code')
    args = parser.parse_args(argv)
    sys.path.insert(0,str(HERE/'adapters'))
    from runtime import establish_identity
    establish_identity('NecTo-Pipeline',__file__)
    source = args.input.resolve(); output = args.output.resolve()
    if output == source or output.is_relative_to(ROOT/'data'): raise ValueError('Output must be outside frozen data and input')
    methods = METHODS if args.methods == 'all' else args.methods.split(',')
    if not methods or len(methods) != len(set(methods)) or set(methods)-set(METHODS): raise ValueError('Unknown/duplicate methods; allowed: '+','.join(METHODS))
    config = json.loads(args.config.read_text(encoding='utf-8-sig')) if args.config else {'methods':{}}
    if not isinstance(config,dict) or not isinstance(config.get('methods'),dict): raise ValueError('Config must contain methods object')
    if any(not isinstance(v,dict) for v in config['methods'].values()): raise ValueError('Each method configuration must be an object')
    fields,rows,requests,invalid = prepare(source)
    if any(c in fields for m in methods for c in (m,m+'__status',m+'__reason')): raise ValueError('Input already contains selected prediction columns')
    code_files = [Path(__file__),HERE/'common_input.py']+list((HERE/'adapters').rglob('*.py'))+list((ROOT/'code/src').rglob('*.py'))
    pins = {str(p.relative_to(ROOT)):digest(p) for p in sorted(code_files)}
    contract = dict(schema='NecTo-unified-inference-v1',input_csv_sha256=digest(source),
        normalized_requests_sha256=hashlib.sha256(canonical(requests).encode()).hexdigest(),
        invalid=invalid,methods=methods,config=config,device=args.device,code=pins)
    fingerprint = hashlib.sha256(canonical(contract).encode()).hexdigest()
    prior = output/'contract.json'
    if output.exists():
        if not args.resume or not prior.is_file(): raise ValueError('Output directory exists; choose a new directory or exact --resume')
        if json.loads(prior.read_text(encoding='utf-8'))['fingerprint'] != fingerprint: raise ValueError('Resume refused: CSV/input/config/code changed')
    else: output.mkdir(parents=True)
    write_json(prior,dict(fingerprint=fingerprint,**contract))
    write_jsonl(output/'requests.jsonl',requests)
    plan = []
    for method in methods:
        cfg = config['methods'].get(method,{})
        python = cfg.get('python',sys.executable if method == 'NecTo' else None)
        plan.append(dict(method=method,python=python,runner=str(runner_path(method)),
            configured=bool(python and Path(python).is_file()),
            eligible_rows=sum(method=='NecTo' or method in (FOLDING if r['task']=='folding' else BINDING) for r in requests),
            validation='configuration inspection only; no forward or paper parity established'))
    write_json(output/'plan.json',dict(methods=plan,rows=len(rows),valid=len(requests),invalid=invalid,model_forward=False))
    if args.command == 'plan':
        print(json.dumps(dict(output=str(output),rows=len(rows),invalid=len(invalid),model_forward=False)));return 0
    all_predictions = {}
    for entry in plan:
        method = entry['method']; cfg = config['methods'].get(method,{})
        result = {identity:compact_prediction(failure({'id':identity},method,'invalid_input',reason)) for identity,reason in invalid.items()}
        eligible = []
        for request in requests:
            if method != 'NecTo' and method not in (FOLDING if request['task']=='folding' else BINDING):
                result[request['id']] = compact_prediction(failure(request,method,'not_applicable','Method is outside the current main roster for this task'))
            else: eligible.append(request)
        directory = output/'methods'/method; directory.mkdir(parents=True,exist_ok=True)
        prediction_file = directory/'predictions.jsonl'
        receipt_file = directory/'receipt.json'
        execution = dict(python=entry['python'],device=cfg.get('device',args.device),invoked=False)
        if args.resume and prediction_file.is_file() and receipt_file.is_file():
            receipt = json.loads(receipt_file.read_text())
            if receipt.get('method') != method or receipt.get('contract_fingerprint') != fingerprint:
                raise ValueError('Resume method receipt contract differs: '+method)
            if receipt.get('sha256') != digest(prediction_file): raise ValueError('Resume prediction file hash differs: '+method)
            result.update(validate_predictions(prediction_file,eligible,method,compact=True))
        elif eligible:
            parsed = None
            if not entry['configured']:
                values = (failure(r,method,'missing_asset','Configure an existing isolated python environment and method assets') for r in eligible)
            else:
                write_jsonl(directory/'requests.jsonl',eligible)
                write_json(directory/'config.json',{k:v for k,v in cfg.items() if k != 'python'})
                # A prior crashed invocation's uncommitted raw file cannot be
                # accepted as the output of this new runner invocation.
                raw = directory/('raw-'+uuid.uuid4().hex+'.jsonl')
                command = [entry['python'],str(runner_path(method)),'--method',method,'--input',str(directory/'requests.jsonl'),
                    '--output',str(raw),'--config',str(directory/'config.json'),'--device',cfg.get('device',args.device)]
                execution.update(command=command,invoked=True)
                env = dict(os.environ); env.setdefault('OMP_NUM_THREADS','2'); env.setdefault('MKL_NUM_THREADS','2');env.setdefault('OPENBLAS_NUM_THREADS','2')
                env['PYTHONUTF8']='1'
                env['NECTO_RUNTIME_DIR'] = str(output/'.NecTo-runtime')
                reason = None
                try:
                    with (directory/'runner.log').open('w',encoding='utf-8') as log:
                        completed = subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env,
                            timeout=cfg.get('timeout_seconds'),check=False)
                    if completed.returncode: reason = f'Runner exited {completed.returncode}; inspect methods/{method}/runner.log'
                    execution['exit_code']=completed.returncode
                    if raw.is_file():
                        parsed = validate_predictions(raw,eligible,method,compact=True,copy_to=prediction_file)
                        # Keep complete valid records even when the runner reports partial failures.
                    else: values = (failure(r,method,'error',reason or 'Runner produced no output') for r in eligible)
                except (OSError,ValueError,subprocess.TimeoutExpired) as exc:
                    error_reason=f'{type(exc).__name__}: {exc}'
                    execution['error']=error_reason
                    values = (failure(r,method,'error',error_reason) for r in eligible)
            if parsed is None:
                write_jsonl(prediction_file,values)
                parsed = validate_predictions(prediction_file,eligible,method,compact=True)
            result.update(parsed)
            write_json(receipt_file,dict(method=method,sha256=digest(prediction_file),
                contract_fingerprint=fingerprint,counts=dict(Counter(v['status'] for v in parsed.values())),
                model_forwards=sum(v['model_forward'] for v in parsed.values()),execution=execution))
        all_predictions[method] = result
        merge_csv(output/'predictions.csv',fields,rows,list(all_predictions),all_predictions)
        print(json.dumps(dict(method=method,counts=dict(Counter(v['status'] for v in result.values())))),flush=True)
    counts = {m:dict(Counter(v['status'] for v in p.values())) for m,p in all_predictions.items()}
    gaps = sum(v['status'] not in SUCCESS|{'not_applicable'} for p in all_predictions.values() for v in p.values())
    write_json(output/'receipt.json',dict(schema='NecTo-unified-inference-v1',input=str(source),fingerprint=fingerprint,
        rows=len(rows),methods=methods,counts=counts,gaps=gaps,complete=gaps==0,
        output_csv_sha256=digest(output/'predictions.csv'),
        scientific_boundary='Real model inference statuses are separate from historical paper prediction parity; see per-method protocol metadata.'))
    return 2 if gaps else 0


if __name__ == '__main__':
    raise SystemExit(main())
