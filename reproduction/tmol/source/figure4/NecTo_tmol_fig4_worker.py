"""Complete per-structure physical-contact reference; execute inside Slurm."""
from pathlib import Path
from dataclasses import asdict
from collections import defaultdict
import argparse,csv,ctypes,gzip,hashlib,json,math,os,sys,time,traceback

def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,default=lambda x:x.item() if hasattr(x,'item') else x.tolist()),encoding='utf-8')
    os.replace(temp,path)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--pdb',required=True)
    args=ap.parse_args();root=Path(args.root);pdb=args.pdb
    ctypes.CDLL(None).prctl(15,b'NecToF4Score',0,0,0)
    start=time.time();status=root/'receipts/structures'/f'{pdb}.json'
    sys.path.insert(0,str(root/'code/atom_export'))
    import torch,tmol
    from atom_accounting import Atom,validate_atom_topology,check_blockpair_closure,signed_partner_contributions,contact_statistics
    from official_reference import CANONICAL_PAIR_TERMS,build_official_reference
    from pose_adapter import export_pose_events
    from NecTo_tmol_fig4_gpu_reference import load_reference
    torch.set_num_threads(1)
    try:
        cache=torch.load(root/'cache/poses.pt',map_location='cpu',weights_only=False)
        pose=cache['poses'][pdb]
        metadata=json.loads((root/'cache/metadata'/f'{pdb}.json').read_text())
        contacts=metadata['contacts']
        failed=[c for c in contacts if c['status']!='ready']
        if failed:raise RuntimeError('Input contact mapping failed: '+json.dumps(failed[:5]))
        if not contacts:
            dump(status,{'pdb':pdb,'status':'input_only_no_final_contacts','contact_count':0});return
        atom_records=metadata['atoms']
        atoms={int(a['index']):Atom(index=int(a['index']),block=int(a['block']),name=a['name'],element=a['element'],
                                   heavy_owner=int(a['heavy_owner']),is_sidechain=bool(a['is_sidechain']))
               for a in atom_records if not a.get('is_virtual',False)}
        if 'bonds' in metadata:
            validate_atom_topology(atoms,[(int(i),int(j)) for i,j in metadata['bonds'] if int(i) in atoms and int(j) in atoms])
        pairs=sorted({(int(c.get('pose',0)),min(int(c['target_block']),int(c['partner_block'])),max(int(c['target_block']),int(c['partner_block']))) for c in contacts})
        module,build_receipt=build_official_reference(Path(os.environ.get('NECTO_TMOL_ATOM_CACHE_DIR',str(root/'cache/atom_extension'))))
        sfxn=tmol.beta2016_score_function(torch.device('cpu'))
        reference_path=root/'cache/gpu_references'/f'{pdb}.json'
        reference=load_reference(reference_path) if reference_path.exists() else None
        exported=export_pose_events(pose,sfxn,pairs,module,official_reference=reference)
        refs=exported['pair_unweighted'];events=exported['events'];weights=exported['weights']
        terms=list(CANONICAL_PAIR_TERMS)
        dump(root/'outputs/official_pair_references'/f'{pdb}.json',{
            'pdb':pdb,'pairset':pairs,'weights':weights,
            'reference_precision':exported['reference_precision'],
            'coordinate_sha256':exported['coordinate_sha256'],
            'input_coords_dtype':str(pose.coords.dtype),
            'input_coords_sha256':hashlib.sha256(pose.coords.detach().contiguous().numpy().tobytes()).hexdigest(),
            'rows':[{'pose':p,'term':t,'block_i':i,'block_j':j,'energy':float(e)}
                    for (p,t,i,j),e in sorted(refs.items())]})
        required=sorted({(p,t) for p,_,_ in pairs for t in terms})
        bypose={p:sorted({(a,b) for q,a,b in pairs if p==q}) for p,_,_ in pairs}
        closure=check_blockpair_closure(events,refs,required_pose_terms=required,required_blockpairs=bypose,atol=1e-5,rtol=2e-5)
        dump(root/'outputs/closure'/f'{pdb}.json',closure)
        if not closure['passed']:raise RuntimeError('Official per-term block-pair closure failed')
        event_by_pair=defaultdict(list)
        for event in events:
            if event.atom_i not in atoms or event.atom_j not in atoms:
                raise RuntimeError('Physical event assigned to absent/virtual atom')
            a,b=sorted(event.scoring_blocks);event_by_pair[event.pose,a,b].append(event)
        output=root/'outputs';(output/'events').mkdir(parents=True,exist_ok=True)
        nonzero=0
        with gzip.open(output/'events'/f'{pdb}.jsonl.gz','wt',encoding='utf-8') as f:
            for event in events:
                if event.energy==0:continue
                nonzero+=1
                f.write(json.dumps(asdict(event),default=lambda x:x.item() if hasattr(x,'item') else x.tolist())+'\n')
        rows=[];projected_cache={}
        (output/'atoms').mkdir(parents=True,exist_ok=True)
        with gzip.open(output/'atoms'/f'{pdb}.jsonl.gz','wt',encoding='utf-8') as f:
            for contact in contacts:
                ti,pj=int(contact['target_block']),int(contact['partner_block']);pi=int(contact.get('pose',0))
                selected=event_by_pair[pi,min(ti,pj),max(ti,pj)]
                visible=[int(x) for x in contact['visible_partner_atoms']]
                keyatoms=[int(x) for x in contact['key_atoms']]
                for scope in ('sidechain_only','full_residue'):
                    cachekey=(pi,ti,pj,tuple(visible),scope)
                    if cachekey not in projected_cache:
                        val=signed_partner_contributions(selected,atoms,pose=pi,target_block=ti,partner_block=pj,
                                visible_partner_atoms=visible,weights=weights,selected_terms=terms,target_scope=scope)
                        err=abs(val['visible_signed_sum']+val['excluded_signed_sum']-val['selected_scope_signed_sum'])
                        if err>1e-9+1e-10*abs(val['selected_scope_signed_sum']):raise RuntimeError('Visible/excluded accounting failed')
                        projected_cache[cachekey]=val
                    val=projected_cache[cachekey]
                    stats=contact_statistics(val,keyatoms,aromatic_ring=contact['class_id'] in ('t_pi_pi','cation_pi'))
                    if stats['share'] is None or not math.isfinite(stats['share']):
                        raise RuntimeError('Zero/nonfinite complete-cohort denominator')
                    perterm={t:math.fsum(val['atoms'][j]['by_term'][t] for j in keyatoms) for t in terms}
                    record={**contact,'pdb':pdb,'scope':scope,**stats,'share_percent':100*stats['share'],
                            'key_by_term_signed':perterm,'visible_signed_sum':val['visible_signed_sum'],
                            'excluded_signed_sum':val['excluded_signed_sum'],
                            'selected_scope_signed_sum':val['selected_scope_signed_sum']}
                    rows.append(record)
                    f.write(json.dumps({'pdb':pdb,'native_query':contact['native_query'],'scope':scope,
                                        'contact_id':contact['contact_id'],'contributions':val})+'\n')
        (output/'contacts').mkdir(parents=True,exist_ok=True)
        with gzip.open(output/'contacts'/f'{pdb}.jsonl.gz','wt',encoding='utf-8') as f:
            for row in rows:f.write(json.dumps(row)+'\n')
        dump(status,{'pdb':pdb,'status':'complete','contact_count':len(contacts),'rows':len(rows),
                     'unique_blockpairs':len(pairs),'event_count':len(events),'nonzero_event_count':nonzero,
                     'zero_events_omitted_from_archive':len(events)-nonzero,'elapsed_seconds':time.time()-start,
                     'closure_max_absolute_error':closure['max_absolute_error'],
                     'build_receipt':build_receipt,'weights':weights,
                     'terms':terms,'term_inventory':exported.get('term_inventory',{})})
    except Exception:
        dump(status,{'pdb':pdb,'status':'failed','elapsed_seconds':time.time()-start,'traceback':traceback.format_exc()})
        raise

if __name__=='__main__':main()
