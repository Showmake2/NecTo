"""Restore the exact official StructureDCA source/backend into a private target."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime import establish_identity
IDENTITY=establish_identity('NecTo-SDCA-Set',__file__)

COMMIT='95f70b5c9eb70e0c28b8bd76725129bce4909a72'
URL='https://codeload.github.com/3BioCompBio/StructureDCA/tar.gz/'+COMMIT
ARCHIVE_SHA='cd92b28da117253398c8d510c3aac4c59403825398215fdd4a710392cbfbfa16'


def pin(path):
    p=Path(path)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--target',type=Path,required=True,help='New private directory; never the shared upstream environment')
    a=ap.parse_args();target=a.target.resolve()
    if target.exists() and any(target.iterdir()):
        raise ValueError('Target must be a new or empty directory; existing installations are not modified')
    target.mkdir(parents=True,exist_ok=True)
    archive=target/'source.tar.gz'
    with urllib.request.urlopen(URL,timeout=60) as inp,archive.open('wb') as out:
        shutil.copyfileobj(inp,out)
    if pin(archive)['sha256']!=ARCHIVE_SHA:
        raise RuntimeError('Official commit archive SHA256 differs; inspect instead of bypassing the pin')
    with tarfile.open(archive) as z:
        for member in z.getmembers():
            if not (target/member.name).resolve().is_relative_to(target):
                raise ValueError('Archive member escapes the private target')
        z.extractall(target,filter='data')
    source=target/('StructureDCA-'+COMMIT)
    dependencies=target/'dependencies';dependencies.mkdir()
    # Pin and isolate this missing lightweight dependency. Other scientific
    # dependencies belong to the chosen upstream-compatible environment.
    subprocess.check_call([sys.executable,'-m','pip','install','--disable-pip-version-check',
        '--no-deps','--target',str(dependencies),'littlecsv==1.0.6'])
    shutil.copytree(source/'structuredca',dependencies/'structuredca')
    subprocess.check_call([sys.executable,'setup.py','build_ext','--build-lib',str(dependencies),
        '--build-temp',str(target/'build')],cwd=source)
    sys.path.insert(0,str(dependencies))
    from structuredca import StructureDCA
    import littlecsv
    receipt=dict(commit=COMMIT,url=URL,archive=pin(archive),source_root=str(dependencies),
        littlecsv_version='1.0.6',python=sys.version,process=IDENTITY,
        source_files=[pin(p) for p in sorted(source.rglob('*')) if p.is_file() and p.suffix in ('.py','.cpp','.h','.hpp','.toml')],
        compiled_backend=[pin(p) for p in dependencies.rglob('*.so')],
        shared_environment_modified=False,model_fit_performed=False)
    if not receipt['compiled_backend']:raise RuntimeError('Original compiled PLM backend not produced')
    (target/'setup_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
    print(json.dumps(dict(source_root=str(dependencies),receipt=str(target/'setup_receipt.json'))))


if __name__=='__main__':main()
