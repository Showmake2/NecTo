#!/usr/bin/env python3
"""Repack already frozen inputs by unchanged IDs. Does not select or resample data."""
import argparse,hashlib,json,os,shutil,sqlite3
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def main(args):
    import numpy as np
    source=Path(args.index).resolve()
    if sha(source)!=args.index_sha256:raise ValueError('Source index SHA mismatch')
    schedule=Path(args.schedule).resolve();draws=Path(args.draws).resolve()
    if sha(schedule)!=args.schedule_sha256 or sha(draws)!=args.draws_sha256:raise ValueError('Schedule/draw SHA mismatch')
    draw=np.load(draws,mmap_mode='r');schedule_array=np.load(schedule,mmap_mode='r')
    if len(draw)!=len(schedule_array):raise ValueError('Schedule/draw length mismatch')
    wanted={int(i) for i in draw}
    panels=[]
    for p in args.panel or []:
        p=Path(p).resolve();panel=[json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        wanted.update(int(r['input_id']) for r in panel);panels.append(p)
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    src=sqlite3.connect(source.as_uri()+'?mode=ro',uri=True);src.row_factory=sqlite3.Row
    target=sqlite3.connect(out/'index.sqlite')
    target.executescript('CREATE TABLE samples(id INTEGER PRIMARY KEY,sample_id TEXT,source TEXT,length INTEGER,valid_residues INTEGER,chain_count INTEGER,nbytes INTEGER,blob_sha TEXT,content_sha TEXT,split TEXT,cell INTEGER,offset INTEGER); CREATE TABLE monitor_clusters(input_id INTEGER,cluster_id INTEGER,PRIMARY KEY(input_id,cluster_id));')
    have=set();source_handle=None;last=None
    try:
        with (out/'inputs.pack').open('xb') as packed:
            for row in src.execute('SELECT * FROM samples ORDER BY id'):
                if row['id'] not in wanted:continue
                if args.source_pack:
                    path=Path(args.source_pack).resolve()
                elif 'pack_path' in row.keys() and row['pack_path']:
                    path=Path(row['pack_path'])
                elif 'path' in row.keys():
                    path=Path(row['path'])
                else:
                    raise ValueError('Index has neither pack_path nor path; a single-pack index needs --source-pack')
                if path!=last:
                    if source_handle:source_handle.close()
                    source_handle=path.open('rb');last=path
                source_handle.seek(row['offset']);raw=source_handle.read(row['nbytes'])
                if len(raw)!=row['nbytes'] or hashlib.sha256(raw).hexdigest()!=row['blob_sha']:raise ValueError(f'Blob mismatch: {row["id"]}')
                offset=packed.tell();packed.write(raw)
                fields=['id','sample_id','source','length','valid_residues','chain_count','nbytes','blob_sha','content_sha','split','cell']
                target.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',tuple(row[k] for k in fields)+(offset,));have.add(row['id'])
                if len(have)%10000==0:target.commit()
            packed.flush();os.fsync(packed.fileno())
        if have!=wanted:raise ValueError(f'{len(wanted-have)} selected IDs absent from source index')
        tables={r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if 'monitor_clusters' in tables:
            for r in src.execute('SELECT input_id,cluster_id FROM monitor_clusters'):
                if r[0] in wanted:target.execute('INSERT INTO monitor_clusters VALUES(?,?)',tuple(r))
        elif 'chains' in tables:
            for r in src.execute('SELECT DISTINCT input_id,c70 FROM chains'):
                if r[0] in wanted:target.execute('INSERT INTO monitor_clusters VALUES(?,?)',tuple(r))
        target.commit()
    finally:
        if source_handle:source_handle.close()
        src.close();target.close()
    shutil.copy2(draws,out/'draws_A1.npy');shutil.copy2(schedule,out/'schedule.npy')
    for p in panels:
        # These metadata/mask files may include historical paths; publish sanitized copies separately.
        shutil.copy2(p,out/p.name)
    manifest={'schema':'necto_portable_training_pack_v1','status':'complete','sample_count':len(have),'input_ids_renumbered':False,'raw_tensor_blobs_modified':False,
              'source_index_sha256':args.index_sha256,'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in out.iterdir() if p.is_file()}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({'status':'complete','samples':len(have),'output_bytes':sum(v['bytes'] for v in manifest['files'].values())}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['index','index-sha256','schedule','schedule-sha256','draws','draws-sha256','output']:p.add_argument('--'+key,required=True)
    p.add_argument('--source-pack',help='For an already compact index: use its inputs.pack rather than merged.samples.path')
    p.add_argument('--panel',action='append',help='Optional frozen monitor/probe/mask JSONL; includes listed input IDs')
    main(p.parse_args())
