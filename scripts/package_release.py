"""Build three self-contained local distribution archives (no network/publication)."""
from pathlib import Path
import argparse,hashlib,json,zipfile

ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(8388608),b''):h.update(part)
    return h.hexdigest()

def group(relative):
    s=relative.as_posix()
    if s.startswith(('data/training/',)) or s=='weights/initial.pt':return 'training-metadata'
    if s.startswith(('data/results/','data/benchmarks/','reproduce/original_figures/','reproduce/manuscript_figures/')):return 'paper-data'
    return 'code-model'

def selected_files():
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file():continue
        rel=p.relative_to(ROOT)
        if any(x in {'__pycache__','.git','.venv','node_modules','build','dist','outputs','output','figure_output'} or x.endswith('.egg-info') for x in rel.parts):continue
        if p.suffix in {'.pyc','.pyo'}:continue
        if not rel.as_posix().isascii():raise ValueError('Release paths must use ASCII names: '+str(rel))
        yield p,rel

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT.parent/'packages')
    args=parser.parse_args();out=args.output.resolve()
    if out==ROOT or ROOT in out.parents:raise ValueError('Archive output must be outside the repository to avoid recursive packaging')
    out.mkdir(parents=True,exist_ok=True)
    files=list(selected_files());manifest={'schema':'necto_local_release_v1','archives':{},'published':False}
    for name in ['code-model','paper-data','training-metadata']:
        path=out/f'NecTo-{name}.zip';entries=[]
        with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for p,rel in files:
                if group(rel)!=name:continue
                before=sha(p);arc='NecTo/'+rel.as_posix();z.write(p,arc)
                if sha(p)!=before:raise RuntimeError('Source changed during packaging: '+str(rel))
                entries.append({'path':rel.as_posix(),'bytes':p.stat().st_size,'sha256':before})
        with zipfile.ZipFile(path) as z:
            bad=z.testzip()
            if bad:raise ValueError('Archive CRC failed: '+bad)
            for item in entries:
                h=hashlib.sha256()
                with z.open('NecTo/'+item['path']) as stream:
                    for block in iter(lambda:stream.read(8388608),b''):h.update(block)
                if h.hexdigest()!=item['sha256']:raise ValueError('Archive member SHA mismatch: '+item['path'])
        manifest['archives'][name]={'file':path.name,'bytes':path.stat().st_size,'sha256':sha(path),'files':entries}
        print(name,len(entries),path.stat().st_size,flush=True)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    print('Local archives verified. No upload or public release performed.')

if __name__=='__main__':main()
