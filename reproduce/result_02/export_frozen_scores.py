"""Read-only source export of frozen Result 2 score ledgers (CPU/pandas only).

Run: python results_export_r2_remote.py --output /vdc/.../new_export_directory
Writes only the explicitly selected new export directory. No model/structure calls.
"""
from pathlib import Path
import argparse, hashlib, json, os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
import pandas as pd

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-root',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();V=args.source_root
OLD=V/'figure2_all_stability_20261021_v1';FOLD=V/'figure2_foldx_refresh_20261022_v1'
HAND=V/'figure_handoff_A1_150k_20261025';CUR=V/'figure2_A1_150k_20261025_v1'
assert not args.output.exists(),'Choose a new export directory; no overwrite.'
args.output.mkdir(parents=True)
reads={};files={}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def read(p,expected=None,round_trip=False,usecols=None):
    h=sha(p);assert expected is None or h==expected,(p,h)
    reads[p.relative_to(V).as_posix()]=dict(bytes=p.stat().st_size,sha256=h)
    return pd.read_csv(p,float_precision='round_trip' if round_trip else None,usecols=usecols)

def write(name,frame):
    p=args.output/name
    frame.to_csv(p,index=False,compression=dict(method='gzip',compresslevel=6,mtime=0))
    files[name]=dict(rows=len(frame),columns=list(frame),bytes=p.stat().st_size,sha256=sha(p))

oldrec=json.loads((OLD/'completion.json').read_text());foldrec=json.loads((FOLD/'completion.json').read_text())
def old(name,**kwargs):return read(OLD/name,oldrec['files'][name]['sha256'],**kwargs)

# Preserve original parse contracts: labels/current NecTo used pandas' ordinary
# float parser; baseline score ledgers used round-trip parsing to preserve ties.
units=old('genotype_endpoint_units.csv.gz',usecols=['unit_id','scope','group','y','order'])
units=units[units.scope=='main'].drop(columns='scope').copy()
assert len(units)==369093 and units.unit_id.is_unique and np.isfinite(units.y).all()
backgrounds=old('background_definitions.csv',usecols=['scope','group','family','endpoint','reference_sequence_sha256'])
backgrounds=backgrounds[backgrounds.scope=='main'].drop(columns='scope').copy()
assert len(backgrounds)==1452 and backgrounds.group.is_unique
assert set(backgrounds.group)==set(units.group)
exposure=read(V/'figure2_generalization_20261028_v1/protein_exposure_homology.csv')
needed=['context','block']
backgrounds=backgrounds.merge(exposure[needed],left_on='reference_sequence_sha256',right_on='context',validate='many_to_one')
assert backgrounds.block.notna().all() and backgrounds.context.notna().all()
write('raw_backgrounds.csv.gz',backgrounds)

membership=old('source_record_manifest.csv.gz',usecols=['scope','unit_id','dataset'])
membership=membership[membership.scope=='main'].drop(columns='scope').drop_duplicates().copy()
assert set(membership.unit_id)==set(units.unit_id)
assert set(membership.dataset)=={'megascale_single','megascale_double','fireprot_single','fireprotdb_ge3','m1261','ptmul','s669','s571','thermomutdb_ge3','cianferoni_sh3'}
write('raw_source_membership.csv.gz',membership)

reference=read(CUR/'per_background.csv')
methods=['NecTo']+sorted(set(reference.method)-{'NecTo'})
assert len(methods)==14
pred=read(HAND/'stability_units_with_labels.csv.gz',
          '371090ba57f798c789656daf937851a304bdef1945c939fd11c19a5a6930bf71',
          usecols=['unit_id','prediction'])
assert len(pred)==369093 and pred.unit_id.is_unique
wide=units.set_index('unit_id');coverage=[]
for method in methods:
    if method=='NecTo':s=pred.rename(columns={'prediction':'score'})
    elif method=='FoldX':
        s=read(FOLD/'FoldX_genotype_scores.csv.gz',foldrec['files']['FoldX_genotype_scores.csv.gz']['sha256'],
               round_trip=True,usecols=['unit_id','score'])
    else:s=old(method+'_genotype_scores.csv.gz',round_trip=True,usecols=['unit_id','score'])
    assert s.unit_id.is_unique and np.isfinite(s.score).all(),method
    wide[method]=s.set_index('unit_id').score
    n=int(wide[method].notna().sum())
    coverage.append(dict(method=method,original_score_rows=len(s),main_finite_units=n,main_missing_units=len(wide)-n))
    print(method,n,'of',len(wide),flush=True)
write('raw_units_scores.csv.gz',wide.reset_index())
manifest=dict(schema_version=1,status='frozen_score_export',main_units=369093,main_backgrounds=1452,
    checkpoint_sha256='459726958d73ef27e472ae8046c1d94c9e03d4095d21376b1eac9d23fb282434',
    model='NecTo A1 seed42 150k',methods=methods,coverage=coverage,files=files,source_files=reads,
    parsing='Original labels/current NecTo use ordinary pandas parsing; baseline *_genotype_scores use round_trip. Exported values use round-trip CSV reads.',
    transformation='main-scope filtering only; unit/label/group/order and source membership unchanged; scores pivoted into 14 columns, absent predictions remain NA; source record membership deduplicated to set semantics.',
    no_new_inference=True)
(args.output/'raw_export_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
print(json.dumps(dict(output=str(args.output),files=files,total_bytes=sum(x['bytes'] for x in files.values())),indent=2))
