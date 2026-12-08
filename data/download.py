"""Download and install checksum-pinned NecTo reproduction assets."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ('paper-data', 'trajectory-models', 'auxiliary-models')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme != 'https':
            raise ValueError('Download redirected to a non-HTTPS URL')
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected and urllib.parse.urlsplit(req.full_url).netloc != urllib.parse.urlsplit(newurl).netloc:
            redirected.remove_header('Authorization')
        return redirected


def download(item, index, cache, token=None):
    name = item['file']
    if not isinstance(name, str) or name in {'', '.', '..'} or any(c in name for c in '/\\:'):
        raise ValueError('Archive filename must be a single safe basename')
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / item['file']
    if dest.exists():
        if dest.is_file() and dest.stat().st_size == item['bytes'] and sha256(dest) == item['sha256']:
            return dest
        raise ValueError('Cached archive differs from the pinned asset: ' + str(dest))
    headers = {'User-Agent': 'NecTo-reproduction', 'Accept': 'application/octet-stream'}
    url = item['url']
    opener = urllib.request.build_opener(SafeRedirect())
    if token:
        api = 'https://api.github.com/repos/Showmake2/NecTo/releases/tags/' + urllib.parse.quote(index['tag'], safe='')
        req = urllib.request.Request(api, headers={
            'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json',
            'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'NecTo-reproduction'})
        with opener.open(req, timeout=60) as response:
            release = json.load(response)
        asset = next(a for a in release['assets'] if a['name'] == item['file'])
        if asset['size'] != item['bytes'] or asset.get('digest') != 'sha256:' + item['sha256']:
            raise ValueError('GitHub asset metadata differs from the pinned archive')
        url = asset['url']
        if urllib.parse.urlsplit(url).netloc != 'api.github.com':
            raise ValueError('Unexpected GitHub asset API host')
        headers['Authorization'] = 'Bearer ' + token
    if urllib.parse.urlsplit(url).scheme != 'https':
        raise ValueError('An HTTPS asset URL is required')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=cache, prefix='NecTo-', delete=False) as f:
            temporary = Path(f.name)
            with opener.open(urllib.request.Request(url, headers=headers), timeout=60) as response:
                shutil.copyfileobj(response, f)
        if temporary.stat().st_size != item['bytes'] or sha256(temporary) != item['sha256']:
            raise ValueError('Downloaded archive failed size/SHA256 verification')
        temporary.replace(dest)
        return dest
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def install(archive, item, root=ROOT):
    if item['group'] not in GROUPS:
        raise ValueError('Unknown asset group')
    root = Path(root).resolve()
    archive = Path(archive)
    if archive.stat().st_size != item['bytes'] or sha256(archive) != item['sha256']:
        raise ValueError('Archive failed size/SHA256 verification')
    entries = json.loads((root / 'release_manifest.json').read_text('utf-8'))['files']
    expected = {e['path']: e for e in entries if (
        (item['group'] == 'paper-data' and e['path'].startswith('data/paper/')
         and not e['path'].startswith(('data/paper/result_02/tmol/', 'data/paper/result_04/tmol/'))) or
        (item['group'] == 'trajectory-models' and e['path'].startswith('data/model/trajectory/')) or
        (item['group'] == 'auxiliary-models' and e['path'].startswith('data/model/auxiliary/')))}
    if not expected:
        raise ValueError('No sealed files for the requested asset group')
    chosen = []
    seen = set()
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            parts = entry.filename.split('/')
            if len(parts) < 2 or parts[0] != 'NecTo-main' or any(p in {'', '.', '..'} for p in parts):
                raise ValueError('Unsafe archive member: ' + entry.filename)
            rel = '/'.join(parts[1:])
            if '\\' in rel or ':' in rel or PurePosixPath(rel).is_absolute() or stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError('Unsafe archive member: ' + entry.filename)
            if rel not in expected or rel.casefold() in seen:
                raise ValueError('Unexpected or duplicate archive member: ' + rel)
            seen.add(rel.casefold())
            target = root / rel
            if not target.resolve().is_relative_to(root) or target.is_symlink():
                raise ValueError('Unsafe destination: ' + rel)
            e = expected[rel]
            if entry.file_size != e['bytes']:
                raise ValueError('Archive member size mismatch: ' + rel)
            if target.exists() and (not target.is_file() or target.stat().st_size != e['bytes'] or sha256(target) != e['sha256']):
                raise FileExistsError('Local file differs from frozen input: ' + rel)
            chosen.append((entry, target, e))
        if {e['path'] for _, _, e in chosen} != set(expected):
            raise ValueError('Archive does not contain the complete requested group')
        installed = 0
        for entry, target, e in chosen:
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent, prefix='NecTo-', delete=False) as f:
                    temporary = Path(f.name)
                    with z.open(entry) as source:
                        shutil.copyfileobj(source, f)
                if sha256(temporary) != e['sha256']:
                    raise ValueError('Archive member SHA256 mismatch: ' + e['path'])
                temporary.replace(target)
                installed += 1
            finally:
                if temporary and temporary.exists():
                    temporary.unlink()
    return {'group': item['group'], 'verified_files': len(chosen), 'installed_files': installed}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--group', action='append', choices=GROUPS, help='Repeat to install multiple groups; default: paper-data')
    p.add_argument('--cache', type=Path, default=ROOT / '.runtime/downloads')
    args = p.parse_args()
    index = json.loads((ROOT / 'data/archives.json').read_text('utf-8'))
    token = os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN')
    for group in dict.fromkeys(args.group or ['paper-data']):
        item = next(a for a in index['archives'] if a['group'] == group)
        archive = download(item, index, args.cache, token)
        print(json.dumps(install(archive, item)), flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except urllib.error.HTTPError as exc:
        raise SystemExit(f'GitHub download failed (HTTP {exc.code}). For a private repository, set GH_TOKEN to a token with repository read access.')
    except (ValueError, FileExistsError, OSError, KeyError, StopIteration) as exc:
        raise SystemExit('NecTo asset error: ' + str(exc))
