"""Loopback-only, single-worker local application. No cloud calls or telemetry."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import mimetypes
from pathlib import Path
import secrets
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit
import webbrowser

from .structures import parse_pdb,validate_request
ROOT=Path(__file__).resolve().parent

class Application:
    def __init__(self,device,checkpoint):
        from .engine import Engine
        self.engine=Engine(device,checkpoint);self.token=secrets.token_urlsafe(32)
        self.structures={};self.jobs={};self.lock=threading.Lock();self.pool=ThreadPoolExecutor(max_workers=1)

    def upload(self,text,name):
        obj=parse_pdb(text);sid=secrets.token_hex(12);obj['id']=sid;obj['name']=str(name)[:120]
        with self.lock:
            if len(self.structures)>=8:self.structures.pop(next(iter(self.structures)))
            self.structures[sid]=obj
        return obj

    def start(self,payload):
        with self.lock:
            if any(j['status'] in ('queued','running') or any(e['status'] in ('queued','running') for e in j.get('_explanations',{}).values()) for j in self.jobs.values()):raise ValueError('A screen is already running. Wait for it to finish or cancel it.')
            structure=self.structures.get(payload.get('structure_id'))
            if not structure:raise ValueError('Upload the structure again; this session has expired.')
            request=validate_request(structure,payload);jid=secrets.token_hex(12);event=threading.Event()
            job=dict(id=jid,status='queued',phase='Preparing model',done=0,total=1,created=time.time(),cancel=event,_structure=structure,_request=request,_explanations={})
            if len(self.jobs)>=30:self.jobs.pop(next(iter(self.jobs)))
            self.jobs[jid]=job
        self.pool.submit(self.run,job,structure,request)
        return self.public(job)

    def public(self,job):
        return {k:v for k,v in job.items() if k!='cancel' and not k.startswith('_')}

    def explanation(self,jid,rank):
        with self.lock:
            job=self.jobs.get(jid)
            if not job or job['status']!='completed':raise ValueError('Complete a screen before explaining a candidate.')
            if not isinstance(rank,int) or isinstance(rank,bool) or not 1<=rank<=len(job['result']['candidates']):
                raise ValueError('Choose a valid candidate rank.')
            cache=job['_explanations']
            if rank in cache and cache[rank]['status']!='failed':return cache[rank]
            if any(j['status'] in ('queued','running') or any(e['status'] in ('queued','running') for e in j.get('_explanations',{}).values()) for j in self.jobs.values()):
                raise ValueError('The model is busy. Wait for the current screen or explanation to finish.')
            if len(cache)>=32:cache.pop(next(iter(cache)))
            entry=dict(status='queued',candidate_rank=rank)
            cache[rank]=entry
        self.pool.submit(self.run_explanation,job,entry,rank)
        return entry

    def run_explanation(self,job,entry,rank):
        from .explanation import explain
        with self.lock:entry['status']='running'
        try:
            result=explain(self.engine,job['_structure'],job['_request'],job['result']['candidates'][rank-1])
            with self.lock:entry.update(status='completed',result=result)
        except Exception as e:
            traceback.print_exc()
            with self.lock:entry.update(status='failed',error=str(e))

    def run(self,job,structure,request):
        from .engine import Cancelled
        def progress(**kwargs):
            with self.lock:job.update(kwargs)
        progress(status='running')
        try:
            result=self.engine.search(structure,request,progress,job['cancel'].is_set)
            if job['cancel'].is_set():raise Cancelled()
            progress(status='completed',phase='Screen complete',result=result,done=job['total'])
        except Cancelled:progress(status='cancelled',phase='Screen cancelled')
        except Exception as e:
            traceback.print_exc();progress(status='failed',phase='Screen failed',error=str(e))

class Handler(BaseHTTPRequestHandler):
    server_version='NecTo/0.2'
    def log_message(self,fmt,*args):pass
    @property
    def app(self):return self.server.app
    def send(self,data,status=200,kind='application/json',filename=None):
        if kind=='application/json':data=json.dumps(data,allow_nan=False).encode()
        elif isinstance(data,str):data=data.encode()
        self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)))
        self.send_header('X-Content-Type-Options','nosniff');self.send_header('Cache-Control','no-store')
        self.send_header('Referrer-Policy','no-referrer');self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'")
        if filename:self.send_header('Content-Disposition',f'attachment; filename="{filename}"')
        self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):pass
    def allowed(self):
        host=self.headers.get('Host','').split(':')[0]
        return host in ('localhost','127.0.0.1')
    def do_GET(self):
        if not self.allowed():return self.send({'error':'Localhost access only.'},403)
        path=urlsplit(self.path).path
        try:
            if path=='/api/status':return self.send(dict(ready=True,token=self.app.token,model=self.app.engine.identity))
            if path.startswith('/api/jobs/'):
                parts=path.strip('/').split('/');job=self.app.jobs.get(parts[2])
                if not job:return self.send({'error':'Job not found.'},404)
                if len(parts)>=5 and parts[3]=='explanations':
                    entry=job.get('_explanations',{}).get(int(parts[4]))
                    if not entry:return self.send({'error':'Explanation not found. Select Explain first.'},404)
                    if len(parts)==5:return self.send(entry)
                    if entry['status']!='completed':return self.send({'error':'Explanation is not ready.'},409)
                    if parts[5]=='json':return self.send(entry['result'],filename='necto-explanation.json')
                    if parts[5]=='csv':
                        stream=io.StringIO()
                        names=['residue_id','chain','number','insertion','residue','mutated','mutant','field','pair','complex','partner_a','partner_b','total','objective_contribution']
                        writer=csv.DictWriter(stream,fieldnames=names,extrasaction='ignore');writer.writeheader()
                        writer.writerows(entry['result']['residues'])
                        return self.send(stream.getvalue(),kind='text/csv; charset=utf-8',filename='necto-residue-contributions.csv')
                    return self.send({'error':'Not found.'},404)
                if len(parts)==3:return self.send(self.app.public(job))
                if job['status']!='completed':return self.send({'error':'Results are not ready.'},409)
                result=job['result']
                if parts[3]=='json':return self.send(dict(result,explanations={str(k):v['result'] for k,v in job.get('_explanations',{}).items() if v['status']=='completed'}),filename='necto-results.json')
                if parts[3]=='csv':
                    stream=io.StringIO();writer=csv.writer(stream);writer.writerow(['rank','mutation','score','task','units','search_method','global_optimum_verified','scoring_mode','checkpoint_sha256'])
                    for r in result['candidates']:writer.writerow([r['rank'],r['mutation'],r['score'],result['request']['task'],'arbitrary units',result['search_method'],result['global_optimum_verified'],result['scoring_mode'],result['identity']['inference_checkpoint_sha256']])
                    return self.send(stream.getvalue(),kind='text/csv; charset=utf-8',filename='necto-candidates.csv')
            if path.startswith('/examples/'):
                name=path.split('/')[-1]
                if name not in ('1UBQ.pdb','2PTC.pdb'):return self.send({'error':'Example not found.'},404)
                return self.send((ROOT/'examples'/name).read_bytes(),kind='text/plain')
            rel='index.html' if path=='/' else path.removeprefix('/static/')
            target=(ROOT/'static'/rel).resolve()
            if not target.is_relative_to((ROOT/'static').resolve()) or not target.is_file():return self.send({'error':'Not found.'},404)
            return self.send(target.read_bytes(),kind=mimetypes.guess_type(target.name)[0] or 'application/octet-stream')
        except Exception as e:self.send({'error':str(e)},400)
    def do_POST(self):
        if not self.allowed() or not secrets.compare_digest(self.headers.get('X-NecTo-Token',''),self.app.token):return self.send({'error':'Refresh this page to start a local session.'},403)
        origin=self.headers.get('Origin')
        if origin and urlsplit(origin).netloc!=self.headers.get('Host'):return self.send({'error':'Cross-origin requests are not allowed.'},403)
        try:
            length=int(self.headers.get('Content-Length','0'))
            if length<=0 or length>12_000_000:raise ValueError('Request exceeds the upload limit.')
            data=json.loads(self.rfile.read(length));path=urlsplit(self.path).path
            if not isinstance(data,dict):raise ValueError('Expected a JSON object.')
            if path=='/api/structures':return self.send(self.app.upload(data.get('pdb'),data.get('name','Uploaded structure')))
            if path=='/api/jobs':return self.send(self.app.start(data),202)
            if path.startswith('/api/jobs/') and path.endswith('/explanations'):
                jid=path.split('/')[3]
                return self.send(self.app.explanation(jid,data.get('rank')),202)
            if path.startswith('/api/jobs/') and path.endswith('/cancel'):
                jid=path.split('/')[3];job=self.app.jobs.get(jid)
                if not job:return self.send({'error':'Job not found.'},404)
                job['cancel'].set();return self.send({'ok':True})
            return self.send({'error':'Not found.'},404)
        except (ValueError,TypeError,KeyError) as e:self.send({'error':str(e)},400)
        except Exception:traceback.print_exc();self.send({'error':'Internal error. Check the terminal log.'},500)

def main():
    parser=argparse.ArgumentParser(description='NecTo local mutation screening studio')
    parser.add_argument('--port',type=int,default=8765);parser.add_argument('--device',default='auto',help='auto, cpu or cuda:N')
    parser.add_argument('--checkpoint');parser.add_argument('--no-browser',action='store_true');args=parser.parse_args()
    print('Loading NecTo merged A1 seed42 step150000...',flush=True)
    app=Application(args.device,args.checkpoint)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler);server.app=app
    url=f'http://127.0.0.1:{args.port}'
    print(f'NecTo is ready: {url} | device: {app.engine.device}',flush=True)
    if not args.no_browser:threading.Timer(.5,lambda:webbrowser.open(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        for job in app.jobs.values():job['cancel'].set()
        server.server_close();app.pool.shutdown(wait=True,cancel_futures=True)

if __name__=='__main__':main()
